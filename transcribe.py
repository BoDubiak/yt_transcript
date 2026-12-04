"""Transcribe media audio locally and search timestamped transcripts."""

import argparse
import json
import os
import re
import sys
import time
import unicodedata
from contextlib import contextmanager
from difflib import SequenceMatcher
from pathlib import Path
from threading import Event, Thread
from urllib.parse import urlparse

from tqdm import tqdm

from audio_processing import SAMPLE_RATE, audio_chunks, audio_duration
from transcript_cache import (atomic_json, cache_directory, file_signature, find_cached,
                              read_transcript, recognition_settings, source_identity,
                              youtube_id as extract_youtube_id)


_dll_directories = []


@contextmanager
def stage_status(description):
    """Show elapsed time even while a blocking library call is preparing audio."""
    stopped = Event()
    with tqdm(desc=description, total=None, bar_format="{desc} [{elapsed}]",
              dynamic_ncols=True) as status:
        def refresh():
            while not stopped.wait(0.25):
                status.refresh()

        worker = Thread(target=refresh, daemon=True)
        worker.start()
        try:
            yield
        finally:
            stopped.set()
            worker.join()


def progress_segments(segments, duration):
    """Track original audio time, including gaps removed by VAD."""
    total = max(0, duration)
    with tqdm(total=total, desc="Розпізнавання", unit="с аудіо", ascii=True,
              dynamic_ncols=True, bar_format="{desc}: {percentage:3.0f}%|{bar}| "
              "{n:.0f}/{total:.0f} с аудіо [{elapsed} < {remaining}]") as progress:
        for segment in segments:
            progress.update(max(0, min(total, segment.end) - progress.n))
            yield segment
        progress.update(total - progress.n)


def prepare_cuda():
    """Expose NVIDIA pip runtime DLLs without changing system settings."""
    if sys.platform == "win32":
        import site

        for root in site.getsitepackages():
            for folder in (Path(root) / "nvidia").glob("*/bin"):
                _dll_directories.append(os.add_dll_directory(str(folder)))
                os.environ["PATH"] = str(folder) + os.pathsep + os.environ.get("PATH", "")


def timestamp(seconds, srt=False):
    milliseconds = round(seconds * 1000)
    hours, milliseconds = divmod(milliseconds, 3600000)
    minutes, milliseconds = divmod(milliseconds, 60000)
    seconds, milliseconds = divmod(milliseconds, 1000)
    separator = "," if srt else "."
    return f"{hours:02}:{minutes:02}:{seconds:02}{separator}{milliseconds:03}"


def tokens(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub("[’ʼ`‘]", "'", text)
    return re.findall(r"\w+(?:'\w+)*", text)


def search(data, query, fuzzy=False):
    """Match token sequences, including phrases spanning segment boundaries."""
    needle = tokens(query)
    if not needle:
        raise ValueError("Вкажіть слово або фразу для пошуку.")
    stream = []
    for index, segment in enumerate(data["segments"]):
        units = segment.get("words") or [segment]
        for unit in units:
            for token in tokens(unit.get("word", unit.get("text", ""))):
                stream.append((token, unit["start"], unit["end"], index))
    matches = []
    for i in range(len(stream) - len(needle) + 1):
        window = stream[i:i + len(needle)]
        actual = [item[0] for item in window]
        exact = actual == needle
        score = 1.0
        if not exact and fuzzy:
            scores = [1.0 if a == b else (SequenceMatcher(None, a, b).ratio()
                      if min(len(a), len(b)) >= 4 else 0.0) for a, b in zip(actual, needle)]
            score = sum(scores) / len(scores)
            similar = min(scores) >= 0.65 and score >= 0.82
        else:
            similar = False
        if exact or similar:
            first, last = window[0], window[-1]
            matches.append({
                "start": first[1], "end": last[2],
                "text": " ".join(s["text"].strip() for s in
                                 data["segments"][first[3]:last[3] + 1]),
            })
            if not exact:
                matches[-1]["approximate"] = True
                matches[-1]["similarity"] = score
    return matches


def print_matches(data, matches):
    for match in matches:
        label = (f"Приблизний збіг ({match['similarity']:.0%} схожості тексту) "
                 if match.get("approximate") else "")
        if match.get("refined"):
            label += "Таймкод слів: "
        print(f"{label}[{timestamp(match['start'])} – {timestamp(match['end'])}] {match['text']}")
        if data.get("youtube_id"):
            print(f"https://www.youtube.com/watch?v={data['youtube_id']}&t={int(match['start'])}s")
    print(f"Знайдено збігів: {len(matches)}")


def show_matches(data, query, fuzzy=False):
    matches = search(data, query, fuzzy=fuzzy)
    print_matches(data, matches)
    return matches


def download(url, directory):
    from yt_dlp import YoutubeDL

    options = {
        "format": "bestaudio/best", "noplaylist": True,
        "outtmpl": str(directory / "%(id)s.%(ext)s"),
        "writesubtitles": False, "writeautomaticsub": False,
    }
    with YoutubeDL(options) as downloader:
        info = downloader.extract_info(url, download=True)
        if info.get("entries") is not None:
            raise ValueError("Вкажіть окреме відео, а не плейлист.")
        audio = Path(downloader.prepare_filename(info))
    youtube_id = info["id"] if info.get("extractor_key", "").lower() == "youtube" else None
    return audio, info.get("title", audio.stem), youtube_id


def save(data, directory):
    destination = directory / "transcript.json"
    atomic_json(destination, data)
    subtitles = []
    for index, segment in enumerate(data["segments"], 1):
        subtitles.append(f"{index}\n{timestamp(segment['start'], True)} --> "
                         f"{timestamp(segment['end'], True)}\n{segment['text'].strip()}\n")
    (directory / "transcript.srt").write_text("\n".join(subtitles), encoding="utf-8")
    (directory / "transcript.txt").write_text("\n".join(
        f"[{timestamp(s['start'])}] {s['text'].strip()}" for s in data["segments"]
    ), encoding="utf-8")
    print(f"Збережено: {destination}")


def load_model(args):
    if getattr(args, "_model", None) is not None:
        return args._model
    if args.device in ("cuda", "auto"):
        prepare_cuda()
    import ctranslate2
    from faster_whisper import WhisperModel

    device = args.device
    if device == "auto":
        device = "cuda" if ctranslate2.get_cuda_device_count() else "cpu"
    compute_type = args.compute_type or ("int8_float16" if device == "cuda" else "int8")
    print(f"Модель {args.model}: {device}, {compute_type}. Перший запуск завантажує її з інтернету.", flush=True)
    with stage_status("Читання моделі та підготовка до роботи"):
        args._model = WhisperModel(args.model, device=device, compute_type=compute_type)
    return args._model


def segment_data(segment, offset):
    return {"start": segment.start + offset, "end": segment.end + offset,
            "text": segment.text.strip(),
            "words": [{"start": w.start + offset, "end": w.end + offset, "word": w.word}
                      for w in (segment.words or [])]}


def transcribe(args):
    settings = recognition_settings(args)
    started = time.perf_counter()

    directory = Path(args.output).resolve()
    args._result_directory = directory
    if (directory / "transcript.json").exists() and not args.overwrite:
        cached = read_transcript(directory / "transcript.json")
        if (cached is not None and cached.get("complete", True)
                and cached.get("source_identity") == source_identity(args.source)
                and cached.get("settings") == settings):
            print("Використовую готову розшифровку без завантаження аудіо та моделі.")
            return cached
        raise ValueError("У папці вже є інша розшифровка. Оберіть інший --output або додайте --overwrite.")
    directory.mkdir(parents=True, exist_ok=True)
    source = args.source
    youtube_id = extract_youtube_id(source)
    checkpoint_path = directory / "checkpoint.json"
    checkpoint = read_transcript(checkpoint_path) if not args.overwrite else None
    identity = source_identity(source)
    if checkpoint is not None:
        if checkpoint.get("settings") != settings or checkpoint.get("source_identity") != identity:
            raise ValueError("Контрольна точка має інше джерело або налаштування. Оберіть інший --output.")
        audio = Path(checkpoint["audio_path"])
        if checkpoint.get("audio_signature") != file_signature(audio):
            raise ValueError("Аудіофайл змінився після збереження. Для нового запуску додайте --overwrite.")
        title = checkpoint["title"]
        youtube_id = checkpoint.get("youtube_id")
    elif urlparse(source).scheme in ("http", "https"):
        audio, title, youtube_id = download(source, directory)
    else:
        audio = Path(source).resolve()
        if not audio.is_file():
            raise ValueError(f"Файл не знайдено: {audio}")
        title = audio.stem
    duration = audio_duration(audio)
    data = checkpoint or {"source": source, "source_identity": identity, "title": title,
            "youtube_id": youtube_id, "language": None, "model": args.model,
            "settings": settings, "audio_path": str(audio.resolve()),
            "audio_signature": file_signature(audio), "duration": duration,
            "processed_until": 0, "complete": False, "segments": []}
    resumed_at = data["processed_until"]
    if resumed_at:
        print(f"Продовжую з {timestamp(resumed_at)}. Попередні частини вже збережені.", flush=True)
    # Write metadata before expensive work, so a restart can reuse the download.
    atomic_json(checkpoint_path, data)
    model = load_model(args)
    from faster_whisper import BatchedInferencePipeline

    pipeline = BatchedInferencePipeline(model=model) if args.fast else model
    options = {"batch_size": args.batch_size} if args.fast else {}
    inference_started = time.perf_counter()
    chunks = iter(audio_chunks(audio, start=resumed_at))
    with tqdm(total=duration, initial=resumed_at, desc="Розпізнавання", unit="с аудіо",
              ascii=True, dynamic_ncols=True) as progress:
        while True:
            progress.set_description("Підготовка наступних 5 хв аудіо")
            try:
                offset, samples = next(chunks)
            except StopIteration:
                break
            progress.set_description("VAD та розпізнавання")
            language = args.language if args.language != "auto" else data["language"]
            segments, info = pipeline.transcribe(
                samples, language=language, task="transcribe", beam_size=1 if args.fast else 5,
                vad_filter=True, word_timestamps=settings["word_timestamps"], **options)
            part = []
            for segment in segments:
                converted = segment_data(segment, offset)
                part.append(converted)
                progress.update(max(0, min(duration, converted["end"]) - progress.n))
                if args.verbose:
                    tqdm.write(f"[{timestamp(converted['start'])}] {converted['text']}")
            data["segments"].extend(part)
            data["language"] = info.language
            data["processed_until"] = offset + len(samples) / SAMPLE_RATE
            atomic_json(checkpoint_path, data)
            progress.update(max(0, min(duration, data["processed_until"]) - progress.n))
        progress.update(max(0, duration - progress.n))
    data["complete"] = True
    with stage_status("Збереження JSON, SRT і TXT"):
        save(data, directory)
    atomic_json(checkpoint_path, data)
    inference_seconds = time.perf_counter() - inference_started
    print(f"Розпізнавання: {inference_seconds:.1f} с; "
          f"швидкість: {(duration - resumed_at) / max(inference_seconds, 0.001):.1f}×; "
          f"загалом: {time.perf_counter() - started:.1f} с.", flush=True)
    return data


def refinement_audio(data, directory):
    for candidate in (data.get("audio_path"), data.get("source")):
        if candidate and urlparse(candidate).scheme not in ("http", "https"):
            path = Path(candidate).resolve()
            if path.is_file():
                return path
    identifier = data.get("youtube_id")
    if identifier:
        for root in (directory, Path("output")):
            for extension in ("webm", "m4a", "mp3", "wav", "opus", "mp4"):
                path = root / f"{identifier}.{extension}"
                if path.is_file():
                    return path.resolve()
        audio, _, _ = download(f"https://www.youtube.com/watch?v={identifier}", directory)
        return audio.resolve()
    raise ValueError("Для уточнення потрібен початковий аудіофайл; його не знайдено.")


def refine_matches(data, query, matches, args):
    """Re-recognize only matching windows with word timestamps, caching each window."""
    directory = args._result_directory
    audio = refinement_audio(data, directory)
    signature = file_signature(audio)
    cache_path = directory / "refinements.json"
    try:
        stored = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        stored = {}
    if not isinstance(stored, dict) or stored.get("audio_signature") != signature or stored.get("model") != args.model:
        stored = {"audio_signature": signature, "model": args.model, "windows": {}}
    result = []
    processed_windows = set()
    language = data.get("language") or (None if args.language == "auto" else args.language)
    for match in matches:
        if match.get("refined"):
            result.append(match)
            continue
        key = f"{language}:{match['start']:.3f}:{match['end']:.3f}"
        if key in processed_windows:
            continue
        processed_windows.add(key)
        window = stored["windows"].get(key)
        if window is None:
            model = load_model(args)
            left, right = max(0, match["start"] - 2), match["end"] + 2
            window = {"segments": []}
            with stage_status(f"Уточнення фрагмента {timestamp(left)}"):
                for offset, samples in audio_chunks(audio, start=left, stop=right):
                    segments, _ = model.transcribe(samples, language=language,
                        beam_size=5, vad_filter=True, word_timestamps=True)
                    window["segments"].extend(segment_data(s, offset) for s in segments)
            stored["windows"][key] = window
            atomic_json(cache_path, stored)
        aligned = {"segments": [s for s in window["segments"] if s.get("words")]}
        refined = search(aligned, query, fuzzy=args.fuzzy)
        # A second recognition may produce different words. Never invent a precise match.
        refined = [m for m in refined if m["end"] >= match["start"] and m["start"] <= match["end"]]
        if refined:
            for item in refined:
                item["refined"] = True
            result.extend(refined)
        else:
            print("Фразу не підтверджено при уточненні; залишаю початкові межі фрагмента.")
            result.append(match)
    unique = {}
    for item in result:
        unique[(item["start"], item["end"], item["text"])] = item
    return sorted(unique.values(), key=lambda item: item["start"])


def run_search(data, query, args):
    matches = show_matches(data, query, fuzzy=args.fuzzy)
    if matches and args.refine:
        print_matches(data, refine_matches(data, query, matches, args))
    return matches


def interactive_search(args):
    settings = recognition_settings(args)
    cached = find_cached(args.source, settings)
    if cached:
        path, data = cached
        args._result_directory = path.parent
        print(f"Готова розшифровка: {path.resolve()}. Повторне розпізнавання не потрібне.")
    else:
        args.output = str(cache_directory(args.source, settings))
        print(f"Результати: {Path(args.output).resolve()}", flush=True)
        data = transcribe(args)
    query = args.query
    while True:
        matches = run_search(data, query, args)
        if matches and not args.refine:
            answer = input("Уточнити таймкоди слів у знайдених фрагментах? [т/Н]: ").strip().casefold()
            if answer in ("т", "так", "y", "yes"):
                print_matches(data, refine_matches(data, query, matches, args))
        while True:
            query = input("Наступна фраза (Enter — вийти): ").strip()
            if not query:
                return
            if tokens(query):
                break
            print("Введіть хоча б одне слово.")


def interactive_arguments(defaults=None):
    defaults = defaults or {}
    default_language = defaults.get("language", "uk")
    print("Пошук фраз у відео. Готові розшифровки використовуються повторно.")
    while True:
        source = input("URL відео: ").strip().strip('"')
        parsed = urlparse(source)
        if parsed.scheme in ("http", "https") and parsed.netloc:
            break
        print("Введіть повне посилання на відео, починаючи з https://")
    while True:
        language = input(f"Мова: uk — українська, ru — російська, auto — автоматично [{default_language}]: ").strip().lower() or default_language
        if language in ("uk", "ru", "auto"):
            break
        print("Виберіть uk, ru або auto.")
    while True:
        query = input("Слово або фраза для пошуку: ").strip()
        if tokens(query):
            break
        print("Введіть хоча б одне слово.")
    return ["transcribe", source, "--query", query, "--language", language]


def build_parser(defaults=None):
    parser = argparse.ArgumentParser(description="Розпізнавання аудіо Whisper і пошук із таймкодами")
    parser.add_argument("--config", help="JSON із типовими налаштуваннями; типово config.json поруч зі скриптом")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("transcribe", help="Розпізнати YouTube або локальний аудіо/відеофайл")
    run.add_argument("source")
    run.add_argument("--output", default="output")
    run.add_argument("--model", default="small")
    run.add_argument("--language", choices=["auto", "uk", "ru"], default="auto")
    run.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    run.add_argument("--compute-type", default=None)
    run.add_argument("--fast", action=argparse.BooleanOptionalAction, help="Пакетна обробка, beam=1, таймкоди сегментів")
    run.add_argument("--batch-size", type=int, choices=range(1, 33), default=8)
    run.add_argument("--word-timestamps", action=argparse.BooleanOptionalAction, help="Таймкоди слів також у --fast (повільніше)")
    run.add_argument("--query")
    run.add_argument("--fuzzy", action=argparse.BooleanOptionalAction, help="Також шукати схожі варіанти слів")
    run.add_argument("--refine", action=argparse.BooleanOptionalAction, help="Уточнювати таймкоди лише знайдених фрагментів")
    run.add_argument("--verbose", action=argparse.BooleanOptionalAction, help="Друкувати розпізнані фрази під час роботи")
    run.add_argument("--overwrite", action="store_true")
    find = commands.add_parser("search", help="Шукати у збереженій розшифровці")
    find.add_argument("transcript", type=Path)
    find.add_argument("query")
    find.add_argument("--fuzzy", action=argparse.BooleanOptionalAction, help="Також шукати схожі варіанти слів")
    if defaults:
        run.set_defaults(**defaults)
        find.set_defaults(**{k: defaults[k] for k in ("fuzzy",) if k in defaults})
    return parser


def load_config(path, required=False):
    """Validate defaults before argparse applies explicit CLI overrides."""
    if not path.exists() and not required:
        return {}
    try:
        values = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Не вдалося прочитати конфігурацію {path}: {error}") from error
    if not isinstance(values, dict):
        raise ValueError("Конфігурація має бути JSON-об'єктом.")
    types = {"model": str, "language": str, "device": str, "compute_type": str,
             "fast": bool, "batch_size": int, "word_timestamps": bool,
             "fuzzy": bool, "refine": bool, "verbose": bool}
    choices = {"language": ("auto", "uk", "ru"), "device": ("auto", "cpu", "cuda"),
               "batch_size": range(1, 33)}
    for key, value in values.items():
        if key not in types:
            raise ValueError(f"Невідомий параметр конфігурації: {key}")
        if key == "compute_type" and value is None:
            continue
        if type(value) is not types[key] or (isinstance(value, str) and not value.strip()):
            raise ValueError(f"Некоректний тип або порожнє значення параметра: {key}")
        if key in choices and value not in choices[key]:
            raise ValueError(f"Некоректне значення параметра {key}: {value}")
    return values


def parse_arguments(argv):
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config")
    config_args, remaining = config_parser.parse_known_args(argv)
    path = Path(config_args.config) if config_args.config else Path(__file__).with_name("config.json")
    defaults = load_config(path, required=config_args.config is not None)
    parser = build_parser(defaults)
    interactive = not remaining
    arguments = interactive_arguments(defaults) if interactive else remaining
    return parser.parse_args(arguments), interactive


def main():
    parser = build_parser()
    try:
        args, interactive = parse_arguments(sys.argv[1:])
        if interactive:
            interactive_search(args)
        elif args.command == "transcribe":
            data = transcribe(args)
            if args.query:
                run_search(data, args.query, args)
        else:
            data = json.loads(args.transcript.read_text(encoding="utf-8"))
            show_matches(data, args.query, fuzzy=args.fuzzy)
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as error:
        parser.exit(1, f"Помилка: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "\nПерервано.\n")
    except EOFError:
        parser.exit(1, "\nВведення завершено. Запустіть скрипт у консолі або передайте аргументи.\n")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()

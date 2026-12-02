import json
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import transcribe
from audio_processing import SAMPLE_RATE, audio_chunks
from transcript_cache import (atomic_json, cache_directory, file_signature, find_cached,
                              recognition_settings, source_identity)


def arguments(source, output):
    return SimpleNamespace(source=str(source), output=str(output), model="small", language="uk",
        device="cpu", compute_type=None, fast=True, batch_size=2, word_timestamps=False,
        overwrite=False, verbose=False, query=None, fuzzy=False, refine=False)


def segment(text="кодове слово", start=0.1, end=0.8, words=None):
    return SimpleNamespace(start=start, end=end, text=text, words=words or [])


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.audio = self.root / "recording.wav"
        with wave.open(str(self.audio), "wb") as output:
            output.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "NONE"))
            self.samples = (np.sin(np.arange(3 * SAMPLE_RATE) * 0.015) * 30000).astype(np.int16)
            output.writeframes(self.samples.tobytes())

    def test_seek_and_range_match_original_audio_without_timestamp_shift(self):
        chunks = list(audio_chunks(self.audio, start=1.25, stop=2.75, chunk_seconds=1))
        self.assertEqual([offset for offset, _ in chunks], [1.25, 2.25])
        actual = np.concatenate([samples for _, samples in chunks])
        np.testing.assert_array_equal(actual, self.samples[20000:44000].astype(np.float32) / 32768)

    def test_cache_normalizes_youtube_links_but_separates_languages(self):
        options = recognition_settings(arguments(self.audio, self.root))
        first = cache_directory("https://youtube.com/watch?v=TESTVIDEO01&t=30", options, self.root)
        self.assertEqual(first, cache_directory("https://youtu.be/TESTVIDEO01", options, self.root))
        self.assertNotEqual(first, cache_directory("https://youtu.be/TESTVIDEO01", {**options, "language": "ru"}, self.root))
        self.assertNotEqual(first, cache_directory("https://youtu.be/aaaaaaaaaaa", options, self.root))

    def test_cache_skips_invalid_and_partial_results(self):
        options = recognition_settings(arguments(self.audio, self.root))
        source = "https://youtu.be/TESTVIDEO01"
        path = cache_directory(source, options, self.root) / "transcript.json"
        data = {"source_identity": source_identity(source), "settings": options,
                "segments": [], "complete": False}
        atomic_json(path, data)
        self.assertIsNone(find_cached(source, options, self.root))
        path.write_text("{broken", encoding="utf-8")
        self.assertIsNone(find_cached(source, options, self.root))
        data["complete"] = True
        atomic_json(path, data)
        self.assertEqual(find_cached(source, options, self.root)[0], path)

    def test_resume_repeats_only_uncommitted_chunk_and_cache_needs_no_model(self):
        args = arguments(self.audio, self.root / "result")
        calls = []

        class Pipeline:
            def transcribe(inner, samples, **kwargs):
                calls.append(len(samples))
                if len(calls) == 2:
                    raise RuntimeError("simulated interruption")
                return iter([segment()]), SimpleNamespace(language="uk")

        def chunks(path, start=0):
            for offset in (0, 1, 2):
                if offset >= start:
                    yield offset, np.zeros(SAMPLE_RATE, dtype=np.float32)

        with patch("transcribe.load_model", return_value=object()) as model, \
                patch("faster_whisper.BatchedInferencePipeline", side_effect=lambda **kw: Pipeline()), \
                patch("transcribe.audio_chunks", side_effect=chunks), redirect_stdout(StringIO()):
            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                transcribe.transcribe(args)
            checkpoint = json.loads((Path(args.output) / "checkpoint.json").read_text(encoding="utf-8"))
            self.assertEqual(checkpoint["processed_until"], 1)
            self.assertEqual(len(checkpoint["segments"]), 1)
            result = transcribe.transcribe(args)
            self.assertEqual([round(s["start"], 1) for s in result["segments"]], [0.1, 1.1, 2.1])
            self.assertTrue(result["complete"])
            self.assertEqual(model.call_count, 2)
            transcribe.transcribe(args)
            self.assertEqual(model.call_count, 2)  # completed cache bypasses GPU/model initialization

    def test_resume_rejects_changed_audio(self):
        args = arguments(self.audio, self.root / "result")
        checkpoint = {"segments": [], "source_identity": source_identity(args.source),
            "settings": recognition_settings(args), "audio_path": str(self.audio),
            "audio_signature": {**file_signature(self.audio), "size": 1}}
        atomic_json(Path(args.output) / "checkpoint.json", checkpoint)
        with self.assertRaisesRegex(ValueError, "змінився"):
            transcribe.transcribe(args)

    def test_repeated_interactive_queries_use_one_cached_transcript(self):
        args = arguments("https://youtu.be/TESTVIDEO01", self.root)
        args.query = "кодове слово"
        data = {"segments": [{"start": 0, "end": 10, "text": "кодове слово балабончики"}]}
        with patch("transcribe.find_cached", return_value=(self.root / "transcript.json", data)), \
                patch("transcribe.transcribe") as recognize, \
                patch("builtins.input", side_effect=["н", "балабончики", "н", ""]), \
                redirect_stdout(StringIO()) as output:
            transcribe.interactive_search(args)
        recognize.assert_not_called()
        self.assertEqual(output.getvalue().count("Знайдено збігів: 1"), 2)

    def test_fuzzy_results_are_labelled_and_short_words_must_match(self):
        data = {"segments": [{"start": 0, "end": 10, "text": "кодове слово балабончики"}]}
        self.assertEqual(transcribe.search(data, "балабонщики"), [])
        result = transcribe.search(data, "балабонщики", fuzzy=True)
        self.assertEqual(len(result), 1)
        self.assertTrue(result[0]["approximate"])
        self.assertLess(result[0]["similarity"], 1)
        self.assertEqual(transcribe.search({"segments": [{"start": 0, "end": 1, "text": "кіт"}]}, "кит", fuzzy=True), [])

    def test_refinement_uses_word_times_and_reuses_window_for_other_queries(self):
        args = arguments(self.audio, self.root)
        args._result_directory = self.root
        data = {"source": str(self.audio), "language": "uk", "segments": [
            {"start": 0, "end": 2.5, "text": "кодове слово"}]}
        words = [SimpleNamespace(start=0.5, end=0.9, word="кодове"),
                 SimpleNamespace(start=1.2, end=1.5, word="слово")]
        model = SimpleNamespace(transcribe=lambda *a, **kw: (iter([segment(words=words)]), None))
        with patch("transcribe.load_model", return_value=model) as load, redirect_stdout(StringIO()):
            found = transcribe.refine_matches(data, "кодове слово", transcribe.search(data, "кодове слово"), args)
            self.assertEqual((found[0]["start"], found[0]["end"]), (0.5, 1.5))
            self.assertTrue(found[0]["refined"])
            transcribe.refine_matches(data, "слово", transcribe.search(data, "слово"), args)
            self.assertEqual(load.call_count, 1)

    def test_refinement_without_aligned_words_keeps_original_bounds(self):
        args = arguments(self.audio, self.root)
        args._result_directory = self.root
        data = {"source": str(self.audio), "language": "uk", "segments": [
            {"start": 0, "end": 2.5, "text": "кодове слово"}]}
        original = transcribe.search(data, "кодове слово")
        model = SimpleNamespace(transcribe=lambda *a, **kw: (iter([segment()]), None))
        with patch("transcribe.load_model", return_value=model), redirect_stdout(StringIO()):
            refined = transcribe.refine_matches(data, "кодове слово", original, args)
        self.assertEqual(refined, original)


if __name__ == "__main__":
    unittest.main()

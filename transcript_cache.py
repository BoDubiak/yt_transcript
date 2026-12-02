"""Stable source identities and atomic transcript/checkpoint storage."""

import hashlib
import json
import re
from pathlib import Path
from urllib.parse import parse_qs, urlparse


def youtube_id(source):
    parsed = urlparse(source)
    host = (parsed.hostname or "").lower()
    if host in ("youtu.be", "www.youtu.be"):
        value = parsed.path.strip("/").split("/")[0]
    elif host in ("youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"):
        parts = parsed.path.strip("/").split("/")
        value = (parts[1] if len(parts) > 1 and parts[0] in ("live", "shorts", "embed")
                 else parse_qs(parsed.query).get("v", [""])[0])
    else:
        return None
    return value if re.fullmatch(r"[A-Za-z0-9_-]{11}", value) else None


def file_signature(path):
    path = Path(path).resolve()
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def source_identity(source):
    identifier = youtube_id(source)
    if identifier:
        return "youtube:" + identifier
    if urlparse(source).scheme in ("http", "https"):
        return source.split("#", 1)[0]
    return json.dumps(file_signature(source), sort_keys=True)


def recognition_settings(args):
    return {"model": args.model, "language": args.language, "fast": args.fast,
            "word_timestamps": not args.fast or args.word_timestamps, "chunk_seconds": 300}


def cache_directory(source, settings, root=Path("output")):
    identity = source_identity(source)
    digest = hashlib.sha256(json.dumps([identity, settings], sort_keys=True).encode()).hexdigest()[:16]
    return root / (youtube_id(source) or "video") / digest


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def read_transcript(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
            return None
        if not all(isinstance(s, dict) and isinstance(s.get("text"), str)
                   and isinstance(s.get("start"), (int, float))
                   and isinstance(s.get("end"), (int, float)) for s in data["segments"]):
            return None
        return data
    except (OSError, ValueError):
        return None


def find_cached(source, settings, root=Path("output")):
    """Also discover completed results created before the cache was introduced."""
    expected_id = youtube_id(source)
    identity = source_identity(source)
    preferred = cache_directory(source, settings, root) / "transcript.json"
    candidates = [preferred] + sorted(root.rglob("transcript.json")) if root.exists() else []
    for path in candidates:
        data = read_transcript(path)
        if data is None or data.get("complete") is False:
            continue
        if data.get("settings") is not None:
            if data["settings"] != settings or data.get("source_identity") != identity:
                continue
        else:
            old_source = data.get("source", "")
            old_id = data.get("youtube_id") or youtube_id(old_source)
            # Earlier runs used a downloaded file named after the YouTube ID.
            if not old_id and expected_id and Path(old_source).stem == expected_id:
                old_path = Path(old_source).resolve()
                if old_path.is_relative_to(root.resolve()) and old_path.is_file():
                    old_id = expected_id
            same_source = old_id == expected_id if expected_id else old_source == source
            has_words = any(s.get("words") for s in data["segments"])
            if (not same_source or data.get("model") != settings["model"]
                    or settings["language"] == "auto"
                    or data.get("language") != settings["language"]
                    or (settings["word_timestamps"] and not has_words)):
                continue
        if expected_id:
            data["youtube_id"] = expected_id
        return path, data
    return None

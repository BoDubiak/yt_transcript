import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from transcribe import load_config, parse_arguments


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "settings.json"
        self.path.write_text(json.dumps({"model": "large-v3", "language": "uk",
            "fast": True, "word_timestamps": True, "fuzzy": True}), encoding="utf-8")

    def test_config_defaults_and_cli_overrides(self):
        args, interactive = parse_arguments(["transcribe", "recording.wav", "--config", str(self.path),
            "--model", "medium", "--no-fast", "--no-word-timestamps", "--no-fuzzy"])
        self.assertFalse(interactive)
        self.assertEqual((args.model, args.language), ("medium", "uk"))
        self.assertFalse(args.fast)
        self.assertFalse(args.word_timestamps)
        self.assertFalse(args.fuzzy)

    def test_interactive_uses_config_without_forcing_fast(self):
        self.path.write_text('{"model":"large-v3","language":"ru","fast":false}', encoding="utf-8")
        with patch("builtins.input", side_effect=["https://youtu.be/dWpvKAtatp4", "", "кодове слово"]):
            args, interactive = parse_arguments(["--config", str(self.path)])
        self.assertTrue(interactive)
        self.assertEqual((args.model, args.language, args.query), ("large-v3", "ru", "кодове слово"))
        self.assertFalse(args.fast)

    def test_search_inherits_only_relevant_defaults(self):
        args, _ = parse_arguments(["--config", str(self.path), "search", "transcript.json", "слово"])
        self.assertTrue(args.fuzzy)
        self.assertFalse(hasattr(args, "model"))

    def test_missing_optional_config_and_missing_explicit_config(self):
        missing = self.path.with_name("missing.json")
        self.assertEqual(load_config(missing), {})
        with self.assertRaisesRegex(ValueError, "конфігурацію"):
            parse_arguments(["--config", str(missing), "transcribe", "recording.wav"])

    def test_invalid_config_is_rejected(self):
        for content in ('{broken', '[]', '{"overwrite":true}', '{"fast":"false"}',
                        '{"batch_size":true}', '{"batch_size":0}', '{"language":"ua"}'):
            with self.subTest(content=content):
                self.path.write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_config(self.path)


if __name__ == "__main__":
    unittest.main()

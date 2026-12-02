import unittest
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from tqdm import tqdm

from transcribe import progress_segments, search, timestamp


class ProgressTests(unittest.TestCase):
    def capture_progress(self, **kwargs):
        self.bar = tqdm(**kwargs, file=StringIO(), mininterval=0)
        self.updates = []
        original_update = self.bar.update

        def update(amount):
            self.updates.append(amount)
            return original_update(amount)

        self.bar.update = update
        return self.bar

    def test_progress_handles_gaps_overlaps_and_trailing_silence(self):
        segments = [SimpleNamespace(end=end) for end in (20, 15, 60)]
        with patch("transcribe.tqdm", side_effect=self.capture_progress):
            self.assertEqual(list(progress_segments(segments, 100)), segments)
        self.assertEqual(self.updates, [20, 0, 40, 40])
        self.assertEqual(self.bar.n, 100)

    def test_failure_does_not_report_completion(self):
        def broken_segments():
            yield SimpleNamespace(end=20)
            raise RuntimeError("inference failed")

        with patch("transcribe.tqdm", side_effect=self.capture_progress):
            with self.assertRaisesRegex(RuntimeError, "inference failed"):
                list(progress_segments(broken_segments(), 100))
        self.assertEqual(self.bar.n, 20)


class SearchTests(unittest.TestCase):
    def test_phrase_across_segments_uses_word_timestamps(self):
        data = {"segments": [
            {"start": 0, "end": 4, "text": "Це дуже", "words": [
                {"start": 1, "end": 2, "word": "Це"},
                {"start": 3, "end": 4, "word": "дуже"}]},
            {"start": 4, "end": 6, "text": "важливо!", "words": [
                {"start": 4.5, "end": 5, "word": "важливо!"}]},
        ]}
        result = search(data, "ДУЖЕ важливо")
        self.assertEqual(len(result), 1)
        self.assertEqual((result[0]["start"], result[0]["end"]), (3, 5))
        self.assertEqual(search(data, "дужеважливо"), [])

    def test_apostrophes_and_segment_fallback(self):
        data = {"segments": [{"start": 2, "end": 4, "text": "Пам’ять, пам'ять."}]}
        self.assertEqual(len(search(data, "памʼять")), 2)
        with self.assertRaises(ValueError):
            search(data, "!!!")

    def test_timestamp_rounding(self):
        self.assertEqual(timestamp(3599.9999, True), "01:00:00,000")


if __name__ == "__main__":
    unittest.main()

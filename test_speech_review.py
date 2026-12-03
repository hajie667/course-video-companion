import json
from unittest import TestCase
from unittest.mock import patch

from speech_review import review_speech


class SpeechReviewTests(TestCase):
    def test_preserves_timing_original_tracks_and_formula_tokens(self):
        raw = {"start_ms": 0, "end_ms": 2400, "text": "對正交機韓數乘以2",
               "source": "faster_whisper", "language": "zh", "words": [{"text": "正交機"}]}
        formula = dict(raw, start_ms=2400, end_ms=4300, text="a=2")
        original = dict(raw, source="embedded_subtitle", text="课件说明")
        shortened = dict(raw, start_ms=1200, text="正交機韓數乘以2")
        english = dict(original, text="An example", language="en")

        def respond(prompt):
            payload = json.loads(prompt.splitlines()[-1])
            self.assertEqual(payload["original_caption_reference"], [[0, 2400, "课件说明"]])
            return json.dumps({"edits": [[0, "對正交基函數乘以2"], [1, "正交基函數乘以2"],
                                         [2, "a=3"], [99, "invented"]],
                               "review": [1]})

        speech, primary, stats = review_speech([raw, formula], [original, shortened, formula],
                                                {"captions": [original, english]}, "例课",
                                                runner=respond, progress=lambda _: None)
        self.assertIs(primary[0], original)
        self.assertEqual(primary[1]["start_ms"], 1200)
        self.assertTrue(primary[1]["needs_review"])
        self.assertEqual(speech[0]["raw_words"], raw["words"])
        self.assertNotIn("words", speech[0])
        self.assertEqual(speech[0]["raw_text"], raw["text"])
        self.assertEqual(speech[1]["text"], "a=2")
        self.assertTrue(speech[1]["needs_review"])
        self.assertEqual(stats["changed"], 2)

    def test_failed_batch_retains_original_and_keeps_other_batches(self):
        first = {"start_ms": 0, "end_ms": 1000, "text": "公司", "source": "faster_whisper"}
        second = dict(first, start_ms=3000, end_ms=4000)

        def respond(prompt):
            batch = json.loads(prompt.splitlines()[-1])["targets"]
            return '{"edits":[[0,"公式"]],"review":[]}' if batch[0][0] == 0 else "invalid"

        with patch("speech_review.BATCH_SIZE", 1):
            speech, _, stats = review_speech([first, second], [], {}, "例课",
                                             runner=respond, progress=lambda _: None)
        self.assertEqual([row["text"] for row in speech], ["公式", "公司"])
        self.assertEqual(stats["failed_ranges_ms"], [[3000, 4000]])

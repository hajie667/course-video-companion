from unittest import TestCase

from subtitle_text import simplify_subtitle_output


class SubtitleTextTests(TestCase):
    def test_preserves_recognition_evidence_and_timestamps(self):
        cue = {"text": "正交基函數 x[2]", "raw_text": "正交機韓數 x[2]",
               "language": "zh", "start_ms": 100, "end_ms": 1000,
               "words": [{"text": "正交基函數", "start_ms": 100}]}
        japanese = {"text": "學問と國語", "language": "ja"}
        bilingual = {"text": "總結\n學問と國語", "language": "zh",
                     "language_lines": [{"text": "總結", "language": "zh"}, japanese]}
        tracks = {"embedded_subtitle": [cue]}
        result = {"speech_transcript": [cue], "subtitles": [bilingual, japanese],
                  "subtitle_tracks": tracks, "ocr": {"roi_examples": [{"text": "繁體"}]}}

        simplify_subtitle_output(result)
        speech, = result["speech_transcript"]
        self.assertEqual(speech["text"], "正交基函数 x[2]")
        self.assertEqual(speech["raw_text"], cue["raw_text"])
        self.assertEqual(speech["raw_words"], cue["words"])
        self.assertEqual((speech["start_ms"], speech["end_ms"]), (100, 1000))
        self.assertEqual(result["subtitles"][0]["text"], "总结\n學問と國語")
        self.assertEqual(result["subtitles"][0]["language_lines"][0]["text"], "总结")
        self.assertIs(result["subtitles"][1], japanese)
        self.assertEqual(result["ocr"]["roi_examples"][0]["text"], "繁体")
        self.assertEqual(tracks["embedded_subtitle"][0]["text"], "正交基函數 x[2]")

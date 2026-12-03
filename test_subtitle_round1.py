"""Regressions for independent speech, subtitle priority, and playback identity."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from capture_analysis import CaptureAnalysis
from subtitle_pipeline import (ASR_SOURCE, BILIBILI_SOURCE, EMBEDDED_SOURCE, OCR_SOURCE,
                               SubtitlePipeline, _cue, fetch_bilibili_subtitles)


class CaptionTimelineTests(TestCase):
    def test_priority_fills_each_gap_and_preserves_full_speech(self):
        pipe = SubtitlePipeline({"bilibili_enabled": False}, ".models")
        original = [_cue(1000, 2000, "画面文字\nCaption text", OCR_SOURCE)]
        embedded = [_cue(1500, 3000, "本地字幕", EMBEDDED_SOURCE, language="zho")]
        platform = [{"start_ms": 2500, "end_ms": 4000, "text": "平台字幕", "language": "zh-Hans"},
                    {"start_ms": 6300, "end_ms": 6700, "text": "跳过这一句", "language": "zh"}]
        words = [{"start_ms": a, "end_ms": b, "text": text} for a, b, text in
                 [(600, 900, " before"), (2200, 2500, " covered"), (4100, 4400, " after"),
                  (4900, 5200, " skipped"), (7200, 7500, " next")]]
        speech = _cue(600, 7500, "before covered after skipped next", ASR_SOURCE, language="en", words=words)
        with patch.object(pipe, "snapshot", return_value=original), \
                patch("subtitle_pipeline._embedded_subtitles", return_value=embedded), \
                patch("subtitle_pipeline.transcribe_audio", return_value=[speech]):
            primary, metadata = pipe.finish(platform_cues=platform, audio_sources=[("audio", 0, 5000, 0)],
                                            asr_cues=[speech], asr_intervals=[(0, 5000)],
                                            intervals=[(0, 4600), (7100, 8000)])
        self.assertEqual([(row["start_ms"], row["end_ms"], row["source"]) for row in primary],
                         [(600, 900, ASR_SOURCE), (1000, 2000, OCR_SOURCE), (2000, 3000, EMBEDDED_SOURCE),
                          (3000, 4000, BILIBILI_SOURCE), (4100, 4400, ASR_SOURCE), (7200, 7500, ASR_SOURCE)])
        self.assertEqual(primary[1]["language_lines"], [{"text": "画面文字", "language": "zh"},
                                                          {"text": "Caption text", "language": "en"}])
        self.assertEqual([row["text"] for row in metadata["speech_transcript"]], ["before covered after", "next"])
        self.assertEqual(metadata["subtitle_tracks"][BILIBILI_SOURCE][0]["language"], "zh")

    def test_speech_drafts_skip_already_processed_and_replay_ranges(self):
        pipe = SubtitlePipeline({"bilibili_enabled": False}, ".models")
        spans = [(0, 3000), (7000, 8000)]
        audio = [("full.wav", 0, 8000, 0), ("replay.wav", 1000, 8000, 1000)]
        with patch("subtitle_pipeline._embedded_subtitles", return_value=[]), \
                patch("subtitle_pipeline.transcribe_audio", return_value=[]) as recognize:
            _, details = pipe.finish(audio_sources=audio, asr_intervals=[(0, 1200)], intervals=spans)
        self.assertEqual([call.args for call in recognize.call_args_list],
                         [("full.wav", 1200, 3000, 0), ("full.wav", 7000, 8000, 0)])
        self.assertEqual(details["asr_processed_intervals_ms"], [list(item) for item in spans])

    def test_replayed_speech_keeps_best_copy_without_removing_later_repetition(self):
        pipe = SubtitlePipeline({"bilibili_enabled": False}, ".models")
        first = _cue(200, 1000, "看看这一项", ASR_SOURCE, 0.5, language="zh",
                     words=[{"start_ms": 200, "end_ms": 1000, "text": "看看这一项"}])
        second = _cue(250, 1100, "看看这一项。", ASR_SOURCE, 0.8, language="zh",
                      words=[{"start_ms": 250, "end_ms": 1100, "text": "看看这一项。"}])
        repeated_later = _cue(2000, 3000, "看看这一项。", ASR_SOURCE, 0.7, language="zh")
        primary, details = pipe.finish(asr_cues=[first, second, repeated_later], intervals=[(0, 4000)])
        self.assertEqual(primary, [second, repeated_later])
        self.assertEqual(details["speech_transcript"], [second, repeated_later])

    def test_report_retains_bilingual_comparison_and_upload_loss(self):
        config = {"keyframes": {"sample_hz": 2}, "subtitles": {"bilibili_enabled": False}}
        platform = [{"start_ms": 0, "end_ms": 2000, "text": "中文字幕", "language": "zh"},
                    {"start_ms": 2000, "end_ms": 4000, "text": "English captions", "language": "en"}]
        speech = [_cue(200, 2200, "Compare speech", ASR_SOURCE, language="en"),
                  _cue(4000, 5000, "补齐字幕", ASR_SOURCE, language="zh")]
        delivery = {"expected": {"audio": 2}, "received": {"audio": 1},
                    "missing": [{"kind": "audio", "start_ms": 5000, "end_ms": 6000, "reason": "等待超时"}]}
        with TemporaryDirectory() as directory:
            output = Path(directory)
            analysis = CaptureAnalysis({"mode": "ppt", "title": "测试视频"}, config, output, output)
            result = analysis.finish(intervals=[(0, 6000)], platform_cues=platform, asr_cues=speech,
                                     capture_delivery=delivery)
            html = (output / "report.html").read_text(encoding="utf-8")
            self.assertIn("同语言语音对照", html)
            self.assertIn("语言不同或未识别", html)
            self.assertIn("00:05.000–00:06.000", html)
            self.assertIn("等待超时", html)
            for name in ("speech_transcript.json", "speech_transcript.srt", "subtitle_tracks.json"):
                self.assertTrue((output / name).is_file())
        self.assertEqual(result["capture_delivery"], delivery)
        self.assertEqual([row["source"] for row in result["subtitles"]],
                         [BILIBILI_SOURCE, BILIBILI_SOURCE, ASR_SOURCE])


class PlatformIdentityTests(TestCase):
    bvid = "BV1g94y1Q76G"

    def response(self, url, timeout):
        parsed = urlsplit(url)
        if parsed.path.endswith("/view"):
            return {"code": 0, "data": {"aid": 7, "cid": 10, "pages": [{"page": 1, "cid": 10},
                                                                       {"page": 2, "cid": 20}]}}
        if parsed.path.endswith("/v2"):
            self.assertEqual(parse_qs(parsed.query)["cid"], ["20"])
            return {"code": 0, "data": {"subtitle": {"subtitles": [
                {"lan": "en", "subtitle_url": "//i0.hdslb.com/english"},
                {"lan": "zh-CN", "subtitle_url": "//i0.hdslb.com/chinese"}]}}}
        self.assertEqual(parsed.path, "/chinese")
        return {"body": [{"from": 1.5, "to": 3, "content": "第二集字幕"}]}

    def test_requested_part_is_verified_before_reading_its_track(self):
        with patch("subtitle_pipeline._read_bilibili_json", side_effect=self.response) as request:
            result = fetch_bilibili_subtitles(f"https://www.bilibili.com/video/{self.bvid}/?p=2", cid=20)
            self.assertEqual([(row["start_ms"], row["end_ms"], row["text"]) for row in result],
                             [(1500, 3000, "第二集字幕")])
            request.reset_mock()
            with self.assertRaisesRegex(ValueError, "P2"):
                fetch_bilibili_subtitles(bvid=self.bvid, cid=10, part=2)
            self.assertEqual(request.call_count, 1)

    def test_url_without_part_allows_known_cid(self):
        with patch("subtitle_pipeline._read_bilibili_json", side_effect=self.response) as request:
            result = fetch_bilibili_subtitles(f"https://www.bilibili.com/video/{self.bvid}/", cid=20)
            self.assertEqual(result[0]["text"], "第二集字幕")
            self.assertFalse(any("/view" in call.args[0] for call in request.call_args_list))

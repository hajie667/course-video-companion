"""Regression tests for outlined light-background hard subtitles and persistent caption band dedup."""
import tempfile
import json
import unittest
from pathlib import Path

import cv2
import numpy as np

from capture_analysis import CaptureAnalysis
from subtitle_pipeline import SubtitlePipeline, _outlined_band, _restore_outlined_captions, subtitle_regions


def _make_slide_with_outlined_subtitle(body_variant=0, subtitle_text="SAMPLE"):
    """Synthesize a 1280x720 light-cream PPT slide with optional black-outlined white-core bottom subtitle."""
    img = np.full((720, 1280, 3), (242, 248, 250), dtype=np.uint8)
    # Draw distinct slide body in upper area
    cv2.rectangle(img, (60, 80), (1220, 560), (255, 255, 255), -1)
    cv2.rectangle(img, (60, 80), (1220, 560), (45, 50, 55), 3)
    if body_variant == 0:
        cv2.circle(img, (340, 320), 110, (190, 95, 40), 6)
        cv2.rectangle(img, (640, 210), (1080, 420), (60, 140, 80), -1)
    else:
        cv2.line(img, (180, 460), (1100, 180), (40, 60, 210), 10)
        cv2.circle(img, (920, 320), 130, (30, 120, 210), -1)

    if subtitle_text:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 1.45
        (tw, _th), _ = cv2.getTextSize(subtitle_text, font, scale, 4)
        x = (1280 - tw) // 2
        y = 678
        # Render realistic thick black outline + bright white interior (like CapCut/Bilibili hard subtitles)
        glyph_mask = np.zeros((720, 1280), dtype=np.uint8)
        cv2.putText(glyph_mask, subtitle_text, (x, y), font, scale, 255, 4, cv2.LINE_8)
        outline_mask = cv2.dilate(glyph_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        img[outline_mask > 0] = (18, 18, 18)
        img[glyph_mask > 0] = (254, 254, 254)
    return img


class OutlinedSubtitleTests(unittest.TestCase):
    def _analysis(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        config = json.loads(Path(__file__).with_name('configs').joinpath('templates.json').read_text(encoding='utf-8'))['ppt']
        config['subtitles']['enabled'] = False
        return CaptureAnalysis({'mode': 'ppt', 'title': '受控测试'}, config, directory, directory)

    def test_static_outlined_footer_never_promoted(self):
        analysis = self._analysis()
        static = _make_slide_with_outlined_subtitle(0, 'E = MC2')
        for timestamp in range(0, 2500, 500):
            analysis.observe(timestamp, static)
        self.assertGreaterEqual(analysis._band_hits, 3)
        self.assertIsNone(analysis.persistent_band)

    def test_subtitle_run_does_not_hide_next_runs_bottom_formula(self):
        for segment, offset in ((1, 1500), (0, 20000)):
            with self.subTest(segment=segment):
                analysis = self._analysis()
                for index, caption in enumerate(('FIRST LINE', 'SECOND LINE', 'THIRD LINE')):
                    analysis.observe(index*500, _make_slide_with_outlined_subtitle(0, caption))
                self.assertIsNotNone(analysis.persistent_band)
                for index in range(10):
                    slide = _make_slide_with_outlined_subtitle(0, None)
                    cv2.putText(slide, 'P = I * V' if index < 5 else 'Q = C / V', (495, 678),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (20, 20, 20), 4)
                    analysis.observe(offset + index*500, slide, segment=segment)
                self.assertIsNone(analysis.persistent_band)
                events = analysis.finish()['events']
                self.assertGreaterEqual(len([event for event in events if event['trigger_ms'] >= offset]), 2)

    def test_outlined_band_detects_and_restores_while_rejecting_plain_footer(self):
        img = _make_slide_with_outlined_subtitle(0, "SIGNAL POWER")
        band_res = _outlined_band(img)
        self.assertIsNotNone(band_res)
        restored, norm_box = band_res
        self.assertGreaterEqual(norm_box[1], 0.85)
        self.assertLessEqual(norm_box[3], 0.99)
        self.assertTrue(0.38 <= (norm_box[0] + norm_box[2]) / 2 <= 0.62)
        # Restored glyph cores should be dark (< 100) on white (255) background
        self.assertGreater(int(np.count_nonzero(restored < 100)), 120)
        # subtitle_regions on light background should return the detected outlined region
        regions = subtitle_regions(img)
        self.assertEqual(len(regions), 1)

        # Plain dark footer text without enclosed bright interior must NOT be mistaken for outlined subtitles
        plain = _make_slide_with_outlined_subtitle(0, None)
        cv2.putText(plain, "Page 12 - Chapter 3 Footer", (430, 678),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (60, 60, 60), 2, cv2.LINE_AA)
        self.assertIsNone(_outlined_band(plain))
        self.assertEqual(subtitle_regions(plain), [])

    def test_pipeline_recognize_uses_restored_fallback_when_raw_ocr_is_low_confidence(self):
        img = _make_slide_with_outlined_subtitle(0, "PHASE DIFF")

        class FakeReader:
            def __init__(self):
                self.calls = 0

            def readtext(self, crop, **_kwargs):
                self.calls += 1
                if self.calls == 1:
                    # Simulate EasyOCR failing on raw hollow outlined text
                    return [([[480, 120], [780, 120], [780, 178], [480, 178]], "乱码", 0.01)]
                # On restored dark-on-white crop, return crisp high-confidence Chinese caption
                h, w = crop.shape[:2]
                return [([[w * 0.35, h * 0.15], [w * 0.65, h * 0.15],
                          [w * 0.65, h * 0.85], [w * 0.35, h * 0.85]], "只差一个相位", 0.91)]

        reader = FakeReader()
        pipe = SubtitlePipeline({"enabled": True, "language": "zh", "min_confidence": 0.25},
                                model_dir=".", reader=reader)
        text, conf, boxes, crop = pipe._recognize(img, offset=round(720 * 0.72))
        self.assertEqual(text, "只差一个相位")
        self.assertGreaterEqual(conf, 0.90)
        self.assertEqual(len(boxes), 1)
        self.assertIsNotNone(crop)
        self.assertGreaterEqual(reader.calls, 2)

    def test_persistent_caption_band_merges_subtitle_only_and_gap_duplicates_but_keeps_real_change(self):
        cfg = {
            "keyframes": {"sample_hz": 2, "analysis_width": 640, "blur_kernel": 5,
                          "canny_low": 35, "canny_high": 100, "ignore_regions": [],
                          "pixel_delta": 12, "score_threshold": 1.0, "min_votes": 2,
                          "min_changed_area": 0.001, "min_event_gap_sec": 2,
                          "before_window_sec": 2, "stable_score": 0.35,
                          "stable_samples": 2, "max_transition_sec": 4,
                          "thresholds": {"hsv": 0.008, "hist": 0.035, "pixel": 0.008,
                                         "edge_count": 0.05, "edge_change": 0.07, "ssim": 0.012},
                          "weights": {"hsv": 0.15, "hist": 0.15, "pixel": 0.2,
                                      "edge_count": 0.1, "edge_change": 0.2, "ssim": 0.2}},
            "subtitles": {"enabled": False, "language": "zh", "sample_hz": 2},
        }
        # Feed 4 identical body slides with changing/vanishing outlined bottom subtitles, then 1 real body change
        frames = [
            (0,     _make_slide_with_outlined_subtitle(0, "FIRST LINE")),
            (500,   _make_slide_with_outlined_subtitle(0, "FIRST LINE")),
            (1000,  _make_slide_with_outlined_subtitle(0, "SECOND SUBTITLE")),
            (1500,  _make_slide_with_outlined_subtitle(0, "SECOND SUBTITLE")),
            (2500,  _make_slide_with_outlined_subtitle(0, "THIRD SUBTITLE LINE")),
            (3000,  _make_slide_with_outlined_subtitle(0, None)),  # Gap frame: subtitle vanishes!
            (3500,  _make_slide_with_outlined_subtitle(0, None)),
            (4500,  _make_slide_with_outlined_subtitle(0, "FOURTH LINE")),
            (5000,  _make_slide_with_outlined_subtitle(0, "FOURTH LINE")),
            (7500,  _make_slide_with_outlined_subtitle(1, "NEW SLIDE TEXT")),
            (8000,  _make_slide_with_outlined_subtitle(1, "NEW SLIDE TEXT")),
            (8500,  _make_slide_with_outlined_subtitle(1, "NEW SLIDE TEXT")),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            analysis = CaptureAnalysis({"title": "测试课", "mode": "ppt", "capture_source": "test"},
                                       cfg, Path(tmp), Path(tmp), progress=lambda _m: None)
            for t_ms, frame in frames:
                analysis.observe(t_ms, frame, segment=0)
            self.assertIsNotNone(analysis.persistent_band)
            res = analysis.finish()
            # Exactly 2 retained events: body_variant=0 (all subtitle/gap duplicates merged!) and body_variant=1
            self.assertEqual(len(res["events"]), 2)
            self.assertGreaterEqual(res["events"][1]["trigger_ms"], 7500)


if __name__ == "__main__":
    unittest.main()

"""Focused checks for temporal selection and subtitle merging."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from features import compare, describe
from keyframes import run_keyframes
from subtitles import SubtitleMerger, centered


CONFIG = json.loads((Path(__file__).parent / "configs/templates.json").read_text(encoding="utf-8"))


def slide(x=None):
    image = np.full((180, 320, 3), 24, np.uint8)
    if x is not None:
        cv2.rectangle(image, (x, 40), (x + 65, 125), (240, 240, 240), -1)
    return image


class FakeVideo:
    def __init__(self, frames):
        self.frames = frames

    def samples(self, start, end, hz, width):
        return ((time, frame) for time, frame in self.frames if start <= time < end)

    def snapshot(self, target):
        return min(self.frames, key=lambda item: abs(item[0] - target))


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.ppt = CONFIG["ppt"]["keyframes"]

    def test_identical_and_small_noise_do_not_trigger(self):
        original = slide(20)
        noisy = original.copy()
        noisy[5, 5] = 255
        a = describe(original, self.ppt)
        self.assertFalse(compare(a, describe(original, self.ppt), self.ppt)["trigger"])
        self.assertFalse(compare(a, describe(noisy, self.ppt), self.ppt)["trigger"])

    def test_spatial_edges_detect_moved_shape_with_equal_edge_counts(self):
        a, b = describe(slide(20), self.ppt), describe(slide(180), self.ppt)
        metrics = compare(a, b, self.ppt)
        self.assertEqual(a.edge_count, b.edge_count)
        self.assertGreater(metrics["edge_change"], 0)
        self.assertTrue(metrics["trigger"])

    def test_subtitle_mask_only_applies_to_animation(self):
        original = slide(20)
        caption = original.copy()
        cv2.rectangle(caption, (30, 162), (290, 178), (255, 255, 255), -1)
        animation = CONFIG["animation"]["keyframes"]
        masked = compare(describe(original, animation), describe(caption, animation), animation)
        visible = compare(describe(original, self.ppt), describe(caption, self.ppt), self.ppt)
        self.assertEqual(masked["score"], 0)
        self.assertGreater(visible["score"], 0)


class TemporalTests(unittest.TestCase):
    def setUp(self):
        self.config = deepcopy(CONFIG["ppt"]["keyframes"])
        self.config.update(min_event_gap_sec=0, stable_samples=2, max_transition_sec=2)

    def run_frames(self, frames):
        with TemporaryDirectory() as directory:
            events, count = run_keyframes(FakeVideo(frames), 0, frames[-1][0] + .5,
                                          self.config, Path(directory), lambda _: None)
            self.assertEqual(count, len(frames))
            for event in events:
                self.assertTrue((Path(directory) / event["after"]["image"]).exists())
            return events

    def test_persistent_change_produces_before_and_after(self):
        frames = [(index * .5, slide(20 if index < 4 else 180)) for index in range(10)]
        events = self.run_frames(frames)
        self.assertEqual(len(events), 2)
        self.assertLess(events[1]["before"]["time_ms"], events[1]["after"]["time_ms"])

    def test_one_sample_flash_is_discarded(self):
        frames = [(index * .5, slide(180 if index == 4 else 20)) for index in range(11)]
        events = self.run_frames(frames)
        self.assertEqual(len(events), 1)


class SubtitleTests(unittest.TestCase):
    def setUp(self):
        self.config = CONFIG["animation"]["subtitles"]

    def test_repeats_merge_but_changed_numbers_split(self):
        merger = SubtitleMerger(self.config, .5)
        merger.add(1, "向上概率是1/8", .7, [])
        merger.add(1.5, "向上概率是1/8", .9, [])
        merger.add(2, "向上概率是1/4", .8, [])
        merger.finish()
        self.assertEqual(len(merger.records), 2)
        self.assertEqual(merger.records[0]["observations"], 2)
        self.assertEqual(merger.records[0]["confidence"], .9)

    def test_same_text_after_gap_is_new_entry(self):
        merger = SubtitleMerger(self.config, .5)
        merger.add(1, "你好", .9, [])
        merger.add(3, "你好", .9, [])
        merger.finish()
        self.assertEqual(len(merger.records), 2)

    def test_narrow_ocr_box_is_rejected_by_geometry_filter(self):
        box = {"polygon": [[416, 1014], [542, 1014], [542, 1056], [416, 1056]]}
        self.assertFalse(centered([box], 1920, self.config))


if __name__ == "__main__":
    unittest.main()

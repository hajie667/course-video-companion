import unittest
from dataclasses import replace

import cv2
import numpy as np

from classroom import BoardSignature
from frame_filter import FrameAnalyzer, FrameCandidate, deduplicate_candidates


def classroom_frame():
    image = np.full((270, 480, 3), 135, dtype=np.uint8)
    image[32:204, 18:234] = (72, 97, 60)
    image[44:195, 252:466] = 243
    for y in (70, 96, 122, 148):
        cv2.putText(image, "Example   X + Y = Z", (262, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (20, 20, 20), 2)
        cv2.line(image, (85, y), (154, y), (194, 200, 190), 2)
    return image


def select(samples):
    analyzer = FrameAnalyzer("classroom")
    candidates = []
    for time_ms, image in samples:
        candidates.extend(analyzer.observe(time_ms, image))
    candidates.extend(analyzer.finish())
    return deduplicate_candidates(candidates, "classroom")


class ClassroomFrameTests(unittest.TestCase):
    def test_progressive_writing_keeps_completion_even_when_less_visible(self):
        visible = np.ones((192, 384), np.uint8)
        ink = np.zeros_like(visible)
        ink[25:32, 50:150] = 1
        ink[74:81, 65:180] = 1
        added = ink.copy()
        added[130:138, 55:180] = 1
        blocked = visible.copy()
        blocked[20:85, 125:245] = 0
        first = FrameCandidate(4000, None, 0, "classroom_board", (0, 0, 1, 1),
                               0, 4500, 0.01, BoardSignature(ink, visible))
        final = FrameCandidate(10000, None, 0, "classroom_board", first.roi,
                               5000, 10500, 0.02, BoardSignature(added & blocked, blocked),
                               visibility=blocked.mean())

        selected = deduplicate_candidates([first, final], "classroom")

        self.assertEqual([item.time_ms for item in selected], [10000])
        self.assertEqual([item.time_ms for item in selected[0].board_support], [4000])
        self.assertEqual(selected[0].group_start_ms, 0)
        distant = replace(final, time_ms=21000, group_start_ms=17000, group_end_ms=21000)
        self.assertEqual([item.time_ms for item in deduplicate_candidates([first, distant], "classroom")],
                         [4000, 21000])

    def test_clear_erasure_preserves_both_board_states(self):
        visible = np.ones((192, 384), np.uint8)
        ink = np.zeros_like(visible)
        ink[25:32, 50:150] = 1
        ink[74:81, 65:180] = 1
        erased = ink.copy()
        erased[74:81, 65:180] = 0
        first = FrameCandidate(4000, None, 0, "classroom_board", (0, 0, 1, 1),
                               0, 4500, 0.02, BoardSignature(ink, visible))
        final = FrameCandidate(10000, None, 0, "classroom_board", first.roi,
                               5000, 10500, 0.02, BoardSignature(erased, visible))

        self.assertEqual([item.time_ms for item in deduplicate_candidates([first, final], "classroom")],
                         [4000, 10000])

    def test_same_frame_can_supply_board_and_projection(self):
        image = classroom_frame()
        selected = select([(0, image), (500, image), (1000, image)])
        self.assertEqual({frame.kind for frame in selected},
                         {"classroom_board", "classroom_projection"})
        self.assertEqual({frame.time_ms for frame in selected}, {1000})

    def test_similar_board_keeps_clearer_view_when_teacher_walks_in(self):
        image = classroom_frame()
        covered = image.copy()
        covered[53:202, 150:187] = (35, 31, 27)
        selected = select([(0, image), (500, image), (1000, image),
                           (1500, covered), (2000, covered)])
        boards = [frame for frame in selected if frame.kind == "classroom_board"]
        self.assertEqual([item.time_ms for item in boards], [1000])

    def test_changed_projection_does_not_split_unchanged_board(self):
        first = classroom_frame()
        second = first.copy()
        second[55:164, 256:462] = 243
        for y in (80, 108, 136, 160):
            cv2.putText(second, "Corrected graph", (272, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 2)
        selected = select([(0, first), (500, first), (1000, first),
                           (1500, second), (2000, second), (2500, second)])
        self.assertEqual([frame.time_ms for frame in selected if frame.kind == "classroom_board"],
                         [2500])
        self.assertEqual([frame.time_ms for frame in selected if frame.kind == "classroom_projection"],
                         [1000, 2500])

    def test_bright_furniture_below_the_board_is_not_a_projection(self):
        image = np.full((270, 480, 3), 110, dtype=np.uint8)
        image[26:164, 10:475] = (72, 97, 60)
        image[186:, :425] = 245
        for y in (206, 226, 246):
            cv2.putText(image, "Desk equipment", (60, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.58, (20, 20, 20), 2)

        selected = select([(0, image), (500, image), (1000, image)])

        self.assertEqual([frame.kind for frame in selected], ["classroom_board"])

    def test_wall_with_one_small_sign_is_not_a_projection(self):
        image = classroom_frame()
        image[:, 252:] = 235
        image[112:146, 367:443] = (110, 160, 187)
        cv2.putText(image, "Switch box", (370, 135), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38, (20, 20, 20), 1)

        selected = select([(0, image), (500, image), (1000, image)])

        self.assertEqual([frame.kind for frame in selected], ["classroom_board"])


if __name__ == "__main__":
    unittest.main()

import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from board_content import BoardSampleBuffer, donor_window, rebuild_board, render_ink
from formula_ocr import is_formula_candidate


class BoardContentTests(unittest.TestCase):
    def setUp(self):
        self.clear = np.full((400, 640, 3), (72, 98, 65), dtype=np.uint8)
        for y in (110, 175, 240, 305):
            for x in (65, 384):
                cv2.putText(self.clear, "g(x) = 2x + 1", (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                            1.05, (220, 228, 216), 2, cv2.LINE_AA)
        self.covered = self.clear.copy()
        self.covered[118:290, 225:362] = (18, 24, 23)

    def test_covered_pixels_can_be_recovered_from_an_aligned_earlier_view(self):
        result = rebuild_board(self.covered, [(1500, self.clear)])

        self.assertGreater(result.recovered_fraction, 0.05)
        self.assertEqual(result.donors[0]["time_ms"], 1500)
        np.testing.assert_array_equal(result.image[150:270, 245:340], self.clear[150:270, 245:340])
        np.testing.assert_array_equal(result.image[:100], self.covered[:100])

    def test_changed_writing_is_rejected(self):
        different = self.clear.copy()
        different[:, :200] = (72, 98, 65)
        for y in (111, 180, 251, 332):
            cv2.putText(different, "New", (35, y), cv2.FONT_HERSHEY_SIMPLEX,
                        1.25, (220, 228, 216), 2)

        result = rebuild_board(self.covered, [(1500, different)])

        self.assertEqual(result.donors, [])
        self.assertFalse(result.visible[200, 280])
        self.assertEqual(render_ink(result.image, result.visible)[200, 280], 225)
        self.assertEqual(rebuild_board(self.covered, [], support=[(1500, different)]).donors, [])

    def test_earlier_writing_can_supply_hidden_pixels_without_overwriting_new_ink(self):
        earlier = self.clear.copy()
        cv2.line(earlier, (270, 190), (330, 190), (220, 228, 216), 3)
        completed = self.covered.copy()
        for y in (135, 191, 260):
            cv2.putText(completed, "= 4", (350, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (220, 228, 216), 2, cv2.LINE_AA)

        result = rebuild_board(completed, [], support=[(200, earlier)])

        self.assertEqual(result.donors[0]["time_ms"], 200)
        self.assertEqual(result.donors[0]["source"], "earlier_keyframe")
        self.assertEqual(result.source_map[190, 295], 2)
        self.assertLess(render_ink(result.image, result.visible)[190, 295], 90)
        np.testing.assert_array_equal(result.image[:, 365:], completed[:, 365:])

    def test_paper_diagram_can_be_preserved_as_ink(self):
        paper = np.full_like(self.clear, 246)
        cv2.line(paper, (70, 210), (400, 210), (20, 20, 20), 4)

        ink = render_ink(paper)

        self.assertGreater(ink[25, 25], 240)
        self.assertLess(ink[210, 200], 55)

    def test_chalk_rendering_suppresses_broad_residue_and_keeps_thin_lines(self):
        board = np.full((400, 1600, 3), (72, 98, 65), dtype=np.uint8)
        board[120:133, 250:680] = (108, 134, 101)
        cv2.line(board, (270, 124), (560, 124), (170, 190, 166), 1)

        ink = render_ink(board, np.ones(board.shape[:2], dtype=bool))

        self.assertGreater(ink[126, 320], 240)
        self.assertLess(ink[124, 320], 80)

    def test_paper_background_cleanup_keeps_coordinates_and_diagram(self):
        paper = np.full_like(self.clear, 246)
        paper[:, :52] = (58, 75, 53)
        cv2.line(paper, (12, 110), (45, 110), (249, 249, 249), 3)
        cv2.line(paper, (70, 210), (400, 210), (20, 20, 20), 4)

        ink = render_ink(paper, paper=True)

        self.assertEqual(ink.shape, paper.shape[:2])
        self.assertTrue(np.all(ink[:, :52] == 255))
        self.assertLess(ink[210, 200], 55)

    def test_playback_donors_stay_inside_the_board_state_and_visit(self):
        buffer = BoardSampleBuffer()
        self.addCleanup(buffer.close)
        for time_ms, segment in [(500, 3), (1000, 3), (1500, 3), (1500, 4), (2000, 4)]:
            buffer.add(time_ms, segment, self.clear)
        candidate = SimpleNamespace(time_ms=2500, segment=4, group_start_ms=1750,
                                    roi=(0, 0, 1, 1))
        bounds = donor_window(candidate, [(800, 2600)])

        self.assertEqual(bounds, (1750, 2500))
        self.assertEqual([time for time, *_ in buffer.earlier(candidate, *bounds)], [2000])

    def test_formula_drafts_exclude_list_labels_and_repeated_symbols(self):
        self.assertFalse(is_formula_candidate(r"\textcircled { 4 }"))
        self.assertFalse(is_formula_candidate(r"\cdot " * 24))
        self.assertTrue(is_formula_candidate(r"k _ { 1 } \neq k _ { 2 }"))


if __name__ == "__main__":
    unittest.main()

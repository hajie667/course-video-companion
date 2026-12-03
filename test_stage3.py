from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

from formula_ocr import ink_search_regions
from frame_filter import FrameAnalyzer

sys.path.insert(0, str(Path(__file__).parent / 'windows_companion'))
from windows_capture import WindowCapture


class Stage3Tests(unittest.TestCase):
    def test_locked_desktop_is_a_missing_frame_not_an_exception(self):
        capture = WindowCapture.__new__(WindowCapture)
        capture.user32 = Mock(IsWindowVisible=Mock(return_value=True), IsIconic=Mock(return_value=False),
                              ClientToScreen=Mock(return_value=True))

        def bounds(handle, rectangle):
            rectangle._obj.right, rectangle._obj.bottom = 640, 360
            return True

        capture.user32.GetClientRect.side_effect = bounds
        with patch('windows_capture.ImageGrab.grab', side_effect=[OSError('locked'), 'frame']) as grab:
            self.assertIsNone(capture.image(1, preview=True))
            self.assertEqual(capture.image(1, preview=True), 'frame')
            grab.assert_called_with(bbox=(0, 0, 640, 360), all_screens=True)

    def test_projection_proposes_ink_line_but_not_empty_board(self):
        blank = np.full((500, 900), 255, np.uint8)
        self.assertEqual(ink_search_regions(blank), [])
        for left in range(370, 550, 24):
            blank[218:246, left:left + 12] = 0
        boxes = ink_search_regions(blank)
        self.assertTrue(any(left <= 370 < right and top <= 218 < bottom for left, top, right, bottom in boxes))

    def test_local_animation_change_needs_two_similar_samples(self):
        blank = np.full((180, 320, 3), 240, np.uint8)
        changed = blank.copy()
        changed[60:88, 80:114] = 30
        for samples, expected in [(1, 1), (2, 2)]:
            analyzer = FrameAnalyzer('animation')
            rows = analyzer.observe(0, blank)
            for index in range(samples):
                rows.extend(analyzer.observe(500 + index * 500, changed))
            rows.extend(analyzer.observe(500 + samples * 500, blank))
            rows.extend(analyzer.finish())
            self.assertEqual(len(rows), expected)

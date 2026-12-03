import unittest

import numpy as np

from frame_filter import FrameCandidate, _content_signature, deduplicate_candidates


def candidate(time_ms, image, *, segment=0, start_ms=None, ignore_regions=()):
    return FrameCandidate(
        time_ms=time_ms,
        frame=None,
        segment=segment,
        kind="content",
        roi=None,
        group_start_ms=time_ms if start_ms is None else start_ms,
        group_end_ms=time_ms,
        change_score=0.02,
        signature=_content_signature(image, ignore_regions),
    )


class CandidateMergeTests(unittest.TestCase):
    def setUp(self):
        self.slide = np.full((180, 320, 3), 255, dtype=np.uint8)
        self.slide[52:120, 160:163] = 15
        self.slide[117:120, 160:274] = 15
        self.first = candidate(2000, self.slide, start_ms=500)

    def test_concentrated_plot_change_survives_a_small_whole_frame_distance(self):
        changed = self.slide.copy()
        changed[92:101, 209:234] = 15
        next_state = candidate(3500, changed, start_ms=2500)

        selected = deduplicate_candidates([self.first, next_state], "animation")

        self.assertEqual([item.time_ms for item in selected], [2000, 3500])

    def test_changes_across_several_fields_can_block_a_merge(self):
        changed = self.slide.copy()
        for x, y in [(20, 22), (100, 22), (215, 22), (70, 105), (256, 143)]:
            changed[y:y + 8, x:x + 12] = 15
        next_state = candidate(3500, changed, start_ms=2500)

        selected = deduplicate_candidates([self.first, next_state], "animation")

        self.assertEqual([item.time_ms for item in selected], [2000, 3500])

    def test_small_stroke_still_merges_and_uses_the_last_frame(self):
        changed = self.slide.copy()
        changed[82:84, 216:227] = 15
        next_state = candidate(3500, changed, start_ms=2500)

        selected = deduplicate_candidates([self.first, next_state], "animation")

        self.assertEqual([(item.time_ms, item.group_start_ms, item.group_end_ms)
                          for item in selected], [(3500, 500, 3500)])

    def test_caption_mask_does_not_block_merge_after_replay(self):
        changed = self.slide.copy()
        changed[145:155, 90:125] = 15
        replay = candidate(2500, changed, segment=1, start_ms=1000,
                           ignore_regions=((0.27, 0.79, 0.41, 0.88),))

        selected = deduplicate_candidates([replay, self.first], "animation")

        self.assertEqual([(item.time_ms, item.segment, item.group_start_ms)
                          for item in selected], [(2500, 1, 500)])

    def test_ppt_progressive_black_handwriting_merges_to_final_state_but_erasure_splits(self):
        # Simulate white PDF page with black-pen progressive matrix writing, then erasure/new page.
        page = np.full((180, 320, 3), 250, dtype=np.uint8)
        page[30:36, 40:180] = 30  # Printed title

        step1 = page.copy()
        step1[70:74, 60:115] = 20  # First black handwritten formula
        step1[74:94, 60:64] = 20

        step2 = step1.copy()
        step2[70:74, 150:215] = 20  # Second black handwritten formula added on same page
        step2[74:94, 150:154] = 20

        erased = page.copy()
        erased[110:120, 80:230] = 20  # Completely different derivation after erasing step2

        c0 = candidate(1000, page, start_ms=0)
        c1 = candidate(6000, step1, start_ms=2000)
        c2 = candidate(12000, step2, start_ms=7000)
        c3 = candidate(18000, erased, start_ms=13000)

        selected = deduplicate_candidates([c0, c1, c2, c3], "ppt")
        self.assertEqual([item.time_ms for item in selected], [12000, 18000])
        self.assertEqual(selected[0].group_start_ms, 0)
        self.assertEqual(selected[0].group_end_ms, 12000)

    def test_ppt_top_dark_letterbox_danmaku_does_not_create_duplicate_frames(self):
        # Black letterbox strip (rows 0..29) above white slide (rows 30..179).
        base = np.full((180, 320, 3), 250, dtype=np.uint8)
        base[:30, :] = 8
        base[60:120, 80:240] = 40  # Static slide figure

        danmaku1 = base.copy()
        danmaku1[8:18, 40:140] = 220  # Floating danmaku text in top dark letterbox

        danmaku2 = base.copy()
        danmaku2[10:20, 160:275] = 225  # Another danmaku scrolling across top dark bar

        c0 = candidate(1000, base, start_ms=0)
        c1 = candidate(4000, danmaku1, start_ms=2000)
        c2 = candidate(7000, danmaku2, start_ms=5000)

        selected = deduplicate_candidates([c0, c1, c2], "ppt")
        self.assertEqual([item.time_ms for item in selected], [7000])
        self.assertEqual((selected[0].group_start_ms, selected[0].group_end_ms), (0, 7000))

    def test_ppt_dark_slide_top_formula_change_is_preserved_not_masked_as_letterbox(self):
        # Dark-themed PPT slide (no bright canvas below row 42): top white formula replacement MUST keep both frames!
        slide_a = np.full((180, 320, 3), 18, dtype=np.uint8)
        slide_a[10:26, 40:180] = 235  # White formula A in top region
        slide_a[80:130, 60:260] = 35  # Dark subtle box in body

        slide_b = slide_a.copy()
        slide_b[10:26, 40:180] = 18   # Clear formula A
        slide_b[10:26, 150:290] = 235  # Replace with white formula B in top region

        c0 = candidate(1000, slide_a, start_ms=0)
        c1 = candidate(5000, slide_b, start_ms=2000)

        selected = deduplicate_candidates([c0, c1], "ppt")
        self.assertEqual([item.time_ms for item in selected], [1000, 5000])


if __name__ == "__main__":
    unittest.main()

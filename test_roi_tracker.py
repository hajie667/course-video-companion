import unittest

import numpy as np
from PIL import Image, ImageDraw

from windows_companion.roi_tracker import reference_image, relocate_roi_after_resize


LARGE = (1634, 993), (0, 138, 1274, 855)
NARROW = (960, 993), (0, 328, 600, 665)
FULL = (1920, 1080), (0, 0, 1920, 1080)
SMALL = (1280, 720), (164, 112, 1028, 598)


def slide(seed=19):
    image = Image.new('RGB', (640, 360), 'white')
    pen = ImageDraw.Draw(image)
    rng = np.random.default_rng(seed)
    for _ in range(64):
        left, top = rng.integers([0, 0], [580, 320])
        pen.rectangle((left, top, left + rng.integers(12, 56), top + rng.integers(3, 35)), fill='black')
    return image


def window(layout, page):
    size, (left, top, right, bottom) = layout
    image = Image.new('RGB', size, 'black')
    if right < size[0]:
        ImageDraw.Draw(image).rectangle((right, 0, size[0], size[1]), fill='magenta')
    image.paste(page.resize((right-left, bottom-top)), (left, top))
    return image


def normalized(layout):
    return tuple(value / dim for value, dim in zip(layout[1], layout[0] * 2))


def measure(old, new):
    page = slide()
    ref = reference_image(window(old, page).crop(old[1]))
    image = window(new, page)
    result = relocate_roi_after_resize(ref, normalized(old), old[0], image)
    if result['matched']:
        box = tuple(round(value * dim) for value, dim in zip(result['roi'], image.size * 2))
        truth = new[1]
        intersection = max(0, min(box[2], truth[2])-max(box[0], truth[0])) * max(0, min(box[3], truth[3])-max(box[1], truth[1]))
        area = lambda rect: (rect[2]-rect[0]) * (rect[3]-rect[1])
        result['iou'] = intersection / (area(box) + area(truth) - intersection)
        result['sidebar_pixels'] = int(np.all(np.asarray(image.crop(box)) == (255, 0, 255), axis=2).sum())
    return result


class TrackerTests(unittest.TestCase):
    def test_relocation(self):
        for old, new in ((LARGE, NARROW), (NARROW, FULL), (LARGE, SMALL)):
            with self.subTest(new=new):
                result = measure(old, new)
                self.assertTrue(result['matched'], result)
                self.assertGreaterEqual(result['iou'], .94)
                if new == NARROW:
                    self.assertEqual(result['sidebar_pixels'], 0)

    def test_reject_unrelated_and_blank(self):
        for ref, scene in ((slide(), window(NARROW, slide(42))), (slide(), Image.new('RGB', NARROW[0])),
                           (Image.new('RGB', (640, 360), 'white'), window(NARROW, slide()))):
            result = relocate_roi_after_resize(ref, normalized(LARGE), LARGE[0], scene)
            self.assertFalse(result['matched'], result)
            self.assertIsNone(result['roi'])

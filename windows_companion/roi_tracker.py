"""Relocate a user-confirmed video crop after a client-area resize."""

from time import perf_counter

import cv2
import numpy as np
from PIL import Image


def _gradient(gray):
    return cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))


def _textured(gray):
    return gray.size >= 64 and gray.std() >= 8 and np.mean(_gradient(gray) > 45) >= .015


def reference_image(image):
    small = image.copy()
    small.thumbnail((640, 640), Image.Resampling.BILINEAR)
    return small if _textured(np.asarray(small.convert('L'))) else None


def _fit(box, aspect):
    left, top, right, bottom = box
    width = min(right - left, (bottom - top) * aspect)
    height = width / aspect
    return ((left + right - width) / 2, (top + bottom - height) / 2,
            (left + right + width) / 2, (top + bottom + height) / 2)


def _ncc(first, second):
    if first.std() < 1 or second.std() < 1:
        return 0.0
    return float(cv2.matchTemplate(first, second, cv2.TM_CCOEFF_NORMED)[0, 0])


def relocate_roi_after_resize(ref_crop, old_roi, old_size, new_image):
    started = perf_counter()
    width, height = new_image.size
    best_score, best_box, best_method = 0., None, ''

    def result(reason):
        return dict(matched=best_box is not None, roi=None if best_box is None else tuple(
            value / dim for value, dim in zip(best_box, (width, height) * 2)), window_size=(width, height),
            score=best_score, method=best_method, elapsed_ms=(perf_counter() - started) * 1000, reason=reason)

    if ref_crop is None:
        return result('low_texture_ref')
    ref = np.asarray(ref_crop.convert('L'))
    probe = cv2.resize(ref, (128, 80), interpolation=cv2.INTER_AREA)
    if not _textured(probe):
        return result('low_texture_ref')
    left, top, right, bottom = [round(value * dim) for value, dim in zip(old_roi, old_size * 2)]
    if right <= left or bottom <= top:
        return result('invalid_reference')
    aspect = (right - left) / (bottom - top)
    pinned = (left, top, width - (old_size[0] - right), height - (old_size[1] - bottom))
    proportional = [value * dim for value, dim in zip(old_roi, (width, height) * 2)]
    gray = np.asarray(new_image.convert('L'))
    if gray.max() - gray.min() < 16:
        return result('low_texture_scene')
    edges = _gradient(probe)
    seen = set()

    def verify(box, method):
        nonlocal best_box, best_score, best_method
        box = tuple(round(value) for value in box)
        if box in seen:
            return
        seen.add(box)
        x0, y0, x1, y1 = box
        size_x, size_y = x1 - x0, y1 - y0
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height and size_x >= 120 and size_y >= 80
                and abs(size_x / size_y / aspect - 1) <= .08):
            return
        patch = cv2.resize(gray[y0:y1, x0:x1], (128, 80), interpolation=cv2.INTER_AREA)
        intensity = _ncc(probe, patch)
        if intensity < .72:
            return
        structure = _ncc(edges, _gradient(patch))
        score = .55 * intensity + .45 * structure
        if structure >= .50 and score >= .78 and score > best_score:
            best_score, best_box, best_method = score, box, method

    layouts = [(_fit(pinned, aspect), 'layout_pinned'), (pinned, 'layout_pinned'),
               (proportional, 'layout_proportional'), (_fit((0, 0, width, height), aspect), 'layout_fullscreen'),
               (_fit((0, min(top, 48), width, height), aspect), 'layout_fullscreen')]
    for box, method in layouts:
        verify(box, method)
    if best_score >= .90:
        return result('matched')

    scale = min(1., 320 / max(width, height))
    search = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    candidates = {}

    def search_width(target_width):
        target_width = round(target_width)
        target_height = round(target_width / aspect)
        if (target_width in candidates or not 8 <= target_height <= search.shape[0]
                or not 12 <= target_width <= search.shape[1]):
            return
        template = cv2.resize(ref, (target_width, target_height), interpolation=cv2.INTER_AREA)
        response = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x0, y0) = cv2.minMaxLoc(response)
        candidates[target_width] = score
        if score >= .50:
            verify(tuple(v / scale for v in (x0, y0, x0 + target_width, y0 + target_height)), 'multiscale_template')

    for box, _ in layouts:
        search_width((box[2] - box[0]) * scale)
    for fraction in np.arange(.30, 1.01, .05):
        search_width(search.shape[1] * fraction)
    if candidates:
        peak = max(candidates, key=candidates.get)
        radius = max(2, round(search.shape[1] * .03))
        for offset in range(-radius, radius + 1, 2):
            search_width(peak + offset)
    return result('matched' if best_box else 'insufficient_similarity')

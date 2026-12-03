"""Recover visible chalkboard pixels and render a traceable ink image."""
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from tempfile import TemporaryFile

import cv2
import numpy as np

from classroom import _green_surface, crop_roi


@dataclass
class BoardImage:
    image: np.ndarray
    visible: np.ndarray
    base_fraction: float
    recovered_fraction: float
    donors: list
    source_map: np.ndarray


def _board_mask(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    green = _green_surface(hsv)
    if cv2.countNonZero(green):
        floor = max(22, float(np.median(hsv[:, :, 2][green != 0])) * 0.55)
        green[hsv[:, :, 2] < floor] = 0
    green = cv2.morphologyEx(green, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    diameter = max(7, round(min(image.shape[:2]) * 0.037)) | 1
    return cv2.boxFilter(green, cv2.CV_32F, (diameter, diameter)) >= 145


def _strokes(gray, dark=False, *, thin=False):
    scale = 0.005 if thin else 0.015
    diameter = max(7, min(31, round(gray.shape[1] * scale))) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    return cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT if dark else cv2.MORPH_TOPHAT, kernel)


def _paper_field(gray):
    # Estimate the white sheet boundaries without cropping or changing coordinates.
    bright = gray >= 155
    rows = np.flatnonzero(bright.mean(axis=1) >= 0.59)
    columns = np.flatnonzero(bright.mean(axis=0) >= 0.59)
    if rows.size < 0.76 * gray.shape[0] or columns.size < 0.76 * gray.shape[1]:
        return None
    return slice(rows[0], rows[-1] + 1), slice(columns[0], columns[-1] + 1)


def render_ink(image, visible=None, *, paper=False):
    """Keep the geometry of the strokes. Gray marks pixels without board evidence."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if visible is None:
        dark_strokes = np.median(gray) >= 130
        if dark_strokes:
            background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))
            strength = cv2.subtract(background, gray)
        else:
            strength = _strokes(gray)
    else:
        strength = _strokes(gray, thin=True)
    # Suppress compression noise; retain intermediate shades along thin lines.
    noise, gain = (7, 8) if visible is not None else (11, 5)
    ink = 255 - np.clip((strength.astype(np.int16) - noise) * gain, 0, 255).astype(np.uint8)
    if paper:
        field = _paper_field(gray)
        if field is not None:
            cleaned = np.full_like(ink, 255)
            cleaned[field] = ink[field]
            ink = cleaned
    if visible is not None:
        ink[~visible] = 225
    return ink


def _aligned_donor(base_gray, base_mask, donor, donor_mask):
    gray = cv2.cvtColor(donor, cv2.COLOR_BGR2GRAY)
    shared = cv2.erode((base_mask & donor_mask).astype(np.uint8), np.ones((15, 15), np.uint8))
    corners = cv2.goodFeaturesToTrack(base_gray, 160, 0.012, 8, mask=shared)
    if corners is None or len(corners) < 10:
        return None
    matched, status, _ = cv2.calcOpticalFlowPyrLK(base_gray, gray, corners, None)
    if matched is None:
        return None
    restored, back_status, _ = cv2.calcOpticalFlowPyrLK(gray, base_gray, matched, None)
    if restored is None:
        return None
    forward_error = np.linalg.norm((restored - corners).reshape(-1, 2), axis=1)
    reliable = status.ravel().astype(bool) & back_status.ravel().astype(bool) & (forward_error < 1.0)
    delta = (matched - corners).reshape(-1, 2)[reliable]
    if len(delta) < 10:
        return None
    offset = np.median(delta, axis=0)
    agreeing = np.linalg.norm(delta - offset, axis=1) <= 1.5
    anchors = corners.reshape(-1, 2)[reliable][agreeing]
    height, width = base_gray.shape
    # A few matches in one corner cannot establish the same board framing.
    if (len(anchors) < max(10, len(delta) * 0.75)
            or np.any(np.ptp(anchors, axis=0) < (0.22 * width, 0.20 * height))
            or np.any(np.abs(offset) > (0.022 * width, 0.022 * height))):
        return None
    transform = np.float32([[1, 0, -offset[0]], [0, 1, -offset[1]]])
    board = cv2.warpAffine(donor, transform, (width, height))
    visible = cv2.warpAffine(donor_mask.astype(np.uint8), transform, (width, height),
                             flags=cv2.INTER_NEAREST).astype(bool)
    return board, visible, offset


def _same_writing(base_gray, base_mask, donor_gray, donor_mask, *, additive=False):
    shared = base_mask & donor_mask
    if shared.mean() < 0.43:
        return False
    tolerance = np.ones((5, 5), np.uint8)
    level = 17
    if additive:
        height, width = base_gray.shape
        if width > 640:
            size = (640, round(640 * height / width))
            base_gray = cv2.resize(base_gray, size, interpolation=cv2.INTER_AREA)
            donor_gray = cv2.resize(donor_gray, size, interpolation=cv2.INTER_AREA)
            shared = cv2.resize(shared.astype(np.uint8) * 255, size, interpolation=cv2.INTER_AREA) >= 245
        shared = cv2.erode(shared.astype(np.uint8), tolerance, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        level = 13
    first = (_strokes(base_gray) >= level).astype(np.uint8)
    second = (_strokes(donor_gray) >= level).astype(np.uint8)
    added = second & (1 - cv2.dilate(first, tolerance)) & shared
    count = cv2.countNonZero(added)
    if additive:
        return 0 < shared.sum() and count <= 0.0025 * shared.sum() and cv2.boxFilter(
            added, cv2.CV_32F, (25, 17)).max() < 0.09
    removed = first & (1 - cv2.dilate(second, tolerance)) & shared
    count = max(count, cv2.countNonZero(removed))
    ink_total = max(np.count_nonzero(first & shared), np.count_nonzero(second & shared))
    return count <= min(0.005 * shared.sum(), 0.20 * ink_total)


class PersonMask:
    """A second occlusion signal for people whose clothing resembles the board."""

    FILENAME = "human_segmentation_pphumanseg_2023mar.onnx"

    def __init__(self, path):
        self.model = cv2.dnn.readNet(str(path))

    def within(self, frame, roi):
        blob = cv2.dnn.blobFromImage(frame, 1 / 127.5, (192, 192),
                                     (127.5, 127.5, 127.5), swapRB=True)
        try:
            self.model.setInput(blob)
            scores = self.model.forward()[0]
        except cv2.error:
            return None
        size = (frame.shape[1], frame.shape[0])
        difference = cv2.resize(scores[1] - scores[0], size, interpolation=cv2.INTER_LINEAR)
        blocked = (difference > 0).astype(np.uint8)
        radius = max(5, round(min(size) * 0.018)) | 1
        blocked = cv2.dilate(blocked, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius, radius)))
        return crop_roi(blocked, roi).astype(bool)


def local_person_mask(model_dir):
    path = Path(model_dir) / PersonMask.FILENAME
    return PersonMask(path) if path.is_file() else None


def rebuild_board(base, earlier_frames, *, person=None, support=()):
    base_gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
    base_visible = _board_mask(base)
    if person is not None:
        base_visible &= ~person
    visible = base_visible.copy()
    source_map = base_visible.astype(np.uint8)
    image = base.copy()
    sources = []
    # A manual non-green board still gets an ink image, with no green-mask fusion.
    if base_visible.mean() >= 0.42:
        observations = chain(((row, False) for row in earlier_frames), ((row, True) for row in support))
        for observation, additive in observations:
            if visible.mean() >= 0.99:
                break
            time_ms, donor = observation[:2]
            person = observation[2] if len(observation) == 3 else None
            height, width = base_gray.shape
            if donor.shape != base.shape:
                donor = cv2.resize(donor, (width, height), interpolation=cv2.INTER_LINEAR)
            donor_mask = _board_mask(donor)
            if person is not None:
                person = cv2.resize(person.astype(np.uint8), (width, height),
                                    interpolation=cv2.INTER_NEAREST)
                donor_mask &= person == 0
            recovered = _aligned_donor(base_gray, base_visible, donor, donor_mask)
            if recovered is None:
                continue
            aligned, donor_visible, offset = recovered
            added = donor_visible & ~visible
            minimum_gain = 0.002 if additive else 0.005
            if added.mean() < minimum_gain or not _same_writing(
                    base_gray, base_visible, cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY), donor_visible,
                    additive=additive):
                continue
            image[added] = aligned[added]
            visible |= added
            source_map[added] = len(sources) + 2
            sources.append({"time_ms": int(time_ms), "pixels": int(added.sum()),
                            "translation_xy": [round(float(-value), 2) for value in offset],
                            "source": "earlier_keyframe" if additive else "nearby_sample"})
    return BoardImage(image, visible, float(base_visible.mean()),
                      float((visible & ~base_visible).mean()), sources, source_map)


def donor_window(candidate, intervals):
    for start, end in intervals:
        if start <= candidate.time_ms <= end:
            local_start = getattr(candidate, "board_local_start_ms", None)
            if local_start is None:
                local_start = candidate.group_start_ms
            return (max(start, local_start, candidate.time_ms - 4000), candidate.time_ms)
    return candidate.time_ms, candidate.time_ms


class BoardSampleBuffer:
    """Temporary disk-backed frames from playback; time and segment bound lookups."""

    def __init__(self):
        self._file = TemporaryFile()
        self._offsets = defaultdict(dict)
        self._last = None

    def add(self, time_ms, segment, frame):
        if self._last and self._last[0] == segment and 0 <= time_ms - self._last[1] < 425:
            return
        self._last = segment, time_ms
        height, width = frame.shape[:2]
        if width > 960:
            frame = cv2.resize(frame, (960, round(960 * height / width)), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 86])
        if ok:
            key = self._file.tell(), encoded.size
            self._file.write(encoded.tobytes())
            self._offsets[segment][time_ms] = key

    def earlier(self, candidate, lower, upper, person_mask=None):
        entries = self._offsets[candidate.segment]
        times = sorted(entries)
        for stamp in reversed(times[bisect_left(times, lower):bisect_left(times, upper)]):
            offset, size = entries[stamp]
            self._file.seek(offset)
            raw = np.frombuffer(self._file.read(size), dtype=np.uint8)
            frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if frame is not None:
                yield board_sample(stamp, frame, candidate.roi, person_mask)

    def close(self):
        self._file.close()
        self._offsets.clear()


def board_sample(timestamp, frame, roi, person_mask):
    person = person_mask.within(frame, roi) if person_mask is not None else None
    return timestamp, crop_roi(frame, roi), person


def video_donors(snapshot, candidate, lower, upper, person_mask=None):
    # Source timestamps can round more than once onto the same decoded frame.
    seen = set()
    for query in range(upper - 500, lower - 1, -500):
        seconds, image = snapshot(query / 1000)
        timestamp = round(seconds * 1000)
        if lower <= timestamp < upper and timestamp not in seen:
            seen.add(timestamp)
            yield board_sample(timestamp, image, candidate.roi, person_mask)

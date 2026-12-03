"""Select the last useful view in each run of nearby, similar video frames."""

from dataclasses import dataclass, replace

import cv2
import numpy as np

from classroom import (BoardSignature, ClassroomSurfaces, board_completion, board_signature,
                       compare_board, crop_roi, persistent_board)
from features import compare, describe, ssim_distance


@dataclass
class ContentSignature:
    color: np.ndarray
    gray: np.ndarray
    ignore_regions: tuple = ()
    palette_open: bool = False
    document: tuple | None = None


@dataclass
class FrameCandidate:
    time_ms: int
    frame: np.ndarray | None
    segment: int
    kind: str
    roi: tuple[float, float, float, float] | None
    group_start_ms: int
    group_end_ms: int
    change_score: float
    signature: ContentSignature | BoardSignature
    asset: str | None = None
    visibility: float = 1.0
    board_support: tuple["FrameCandidate", ...] = ()
    board_local_start_ms: int | None = None
    caption_run: int | None = None

    @property
    def image(self):
        return self.frame

    def with_frame(self, frame):
        return replace(self, frame=frame)

    def with_caption_band(self, band, run):
        if not band or not isinstance(self.signature, ContentSignature):
            return self
        regions = tuple(dict.fromkeys((*map(tuple, self.signature.ignore_regions), tuple(band))))
        return replace(self, signature=replace(self.signature, ignore_regions=regions), caption_run=run)


@dataclass
class _Observation:
    time_ms: int
    image: np.ndarray
    kind: str
    roi: tuple[float, float, float, float] | None
    signature: ContentSignature | BoardSignature
    visibility: float = 1.0


def _content_signature(image, ignore_regions=()):
    small = cv2.resize(image, (320, 180), interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(small, (3, 3), 0)
    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
    return ContentSignature(blurred, gray, tuple(ignore_regions))


def _bounds(shape, regions):
    height, width = shape[:2]
    for x0, y0, x1, y1 in regions:
        # Account for resizing and the one-pixel blur around caption contours.
        yield (slice(max(0, int(y0 * height) - 1), min(height, round(y1 * height) + 2)),
               slice(max(0, int(x0 * width) - 1), min(width, round(x1 * width) + 2)))


def _relative_regions(regions, roi):
    if roi is None:
        return regions
    rx0, ry0, rx1, ry1 = roi
    rw, rh = rx1 - rx0, ry1 - ry0
    local = []
    for x0, y0, x1, y1 in regions:
        left, top, right, bottom = max(x0, rx0), max(y0, ry0), min(x1, rx1), min(y1, ry1)
        if right > left and bottom > top:
            local.append(((left - rx0) / rw, (top - ry0) / rh, (right - rx0) / rw, (bottom - ry0) / rh))
    return tuple(local)


def _annotation_palette(color):
    # Screen-recorded pen palettes are small, flat, bright panels next to an
    # annotation bar. A lone white content panel or a white slide fails the test.
    pale = (color.min(axis=2) >= 205).astype(np.uint8)
    _, _, components, _ = cv2.connectedComponentsWithStats(pale)
    for x, y, width, height, area in components[1:]:
        if not (x >= 220 and y >= 95 and 32 <= width <= 68 and 24 <= height <= 43
                and 0.40 <= area / (width * height) <= 0.72):
            continue
        panel = pale[y:y + height - 6, x:x + width]
        # The narrow vertical panel occupies the right half of a wider bar.
        if panel[:, :width // 3].mean() > 0.20 or panel[:, width // 2:].mean() < 0.68:
            continue
        hsv = cv2.cvtColor(color[y:y + height, x:x + width], cv2.COLOR_BGR2HSV)
        colored = hsv[:, :, 0][(hsv[:, :, 1] >= 70) & (hsv[:, :, 2] >= 100)]
        if len(set(colored // 15)) >= 3:
            return (((x + width // 3) / 320, y / 180, (x + width) / 320, (y + height - 5) / 180),)
    return ()


def _recording_regions(signature, mode):
    if mode == "ppt":
        palette = _annotation_palette(signature.color)
        return replace(signature, ignore_regions=signature.ignore_regions + palette, palette_open=bool(palette))
    return replace(signature, document=_document_panel(signature))


def _document_panel(signature):
    # A filmed document can be briefly readable despite drifting a few pixels
    # between frames. Detect its pale page and the dense lines inside the page.
    visible = signature.color.min(axis=2)
    bright_share = np.count_nonzero(visible >= 145) / visible.size
    if not 0.18 <= bright_share <= 0.64:
        return None
    pale = cv2.inRange(visible, 145, 255)
    _, _, components, _ = cv2.connectedComponentsWithStats(pale)
    for x, y, w, h, area in components[1:]:
        if w < 100 or h < 62 or area < visible.size * 0.18 or area < 0.65 * w * h:
            continue
        left, top = x + w // 10, y + h // 9
        right, bottom = x + w * 9 // 10, min(y + h * 8 // 9, 152)
        if bottom - top < 35:
            continue
        inside = signature.gray[top:bottom, left:right]
        edges = cv2.Canny(inside, 23, 70)
        text_rows = np.count_nonzero(np.count_nonzero(edges, axis=1) >= 0.10 * inside.shape[1])
        if text_rows >= 0.35 * inside.shape[0]:
            return x / 320, y / 180, (x + w) / 320, (y + h) / 180
    return None


def _document_icons(signature):
    gray = signature.gray[:153]
    if np.count_nonzero(gray <= 37) < 0.80 * gray.size:
        return None
    color = signature.color[:153]
    # A labeled view uses colored outlines around its groups. Keep that state
    # separate even if all document icons remain in exactly the same positions.
    brightest = color.max(axis=2)
    colorful = (brightest - color.min(axis=2) >= 20) & (brightest >= 45)
    if np.count_nonzero(colorful) >= 0.008 * gray.size:
        return None
    _, _, components, centers = cv2.connectedComponentsWithStats(cv2.inRange(gray, 174, 255))
    selected = []
    for index, (_, _, width, height, area) in enumerate(components[1:], 1):
        if (3 <= width <= 22 and 5 <= height <= 22 and 0.35 <= width / height <= 1.45
                and area >= 0.45 * width * height):
            selected.append(index)
    if len(selected) < 24:
        return None
    points = centers[selected]
    if np.ptp(points[:, 0]) < 70 or np.ptp(points[:, 1]) < 55:
        return None
    return points


def _same_zooming_document_graph(before, after):
    first = _document_icons(before)
    second = _document_icons(after)
    if first is None or second is None or not len(first) <= len(second) <= len(first) * 1.22:
        return False
    first_centered = first - np.median(first, axis=0)
    second_centered = second - np.median(second, axis=0)
    first_radius = np.percentile(np.linalg.norm(first_centered, axis=1), 84)
    second_radius = np.percentile(np.linalg.norm(second_centered, axis=1), 84)
    scale = second_radius / first_radius
    if not 0.76 <= scale <= 1.03:
        return False
    distance_squared = np.sum((first_centered[:, None] * scale - second_centered[None, :]) ** 2, axis=2)
    # Count unique matches to avoid mistaking unrelated clusters for a zoom.
    nearest = np.argmin(distance_squared, axis=1)
    aligned = np.min(distance_squared, axis=1) <= 7 ** 2
    return len(np.unique(nearest[aligned])) >= 0.76 * len(first)


def _dark_letterbox_rows(before_gray, after_gray, max_rows=42):
    """Return contiguous top dark letterbox height only when a clear bright slide boundary exists below."""
    limit = min(max_rows, before_gray.shape[0] - 12)
    if limit < 8:
        return 0
    rows = 0
    for idx in range(limit):
        # Median stays near-black (< 30) even when bright danmaku text crosses part of the row.
        if np.median(before_gray[idx]) < 30 and np.median(after_gray[idx]) < 30:
            rows = idx + 1
        else:
            break
    if rows < 8:
        return 0
    # Guard against dark-themed slides: require a sharp bright slide canvas directly below the letterbox.
    below_end = min(before_gray.shape[0], rows + 14)
    if np.median(before_gray[rows:below_end]) < 95 or np.median(after_gray[rows:below_end]) < 95:
        return 0
    return rows


def _ink_edit(before, after, *, dark_top_rows=0):
    before_hsv = cv2.cvtColor(before.color, cv2.COLOR_BGR2HSV)
    after_hsv = cv2.cvtColor(after.color, cv2.COLOR_BGR2HSV)
    before_channels = before_hsv[:, :, 1:].astype(np.int16)
    after_channels = after_hsv[:, :, 1:].astype(np.int16)
    difference = after_channels - before_channels
    changed = cv2.absdiff(before.color, after.color).max(axis=2) >= 22
    if dark_top_rows > 0:
        changed[:min(changed.shape[0], dark_top_rows + 2)] = False
    for bounds in _bounds(changed.shape, before.ignore_regions + after.ignore_regions):
        changed[bounds] = False

    def count_color(channels, delta):
        ink = changed & (channels[:, :, 0] >= 85) & (channels[:, :, 1] >= 65)
        ink &= (delta[:, :, 0] >= 26) | (delta[:, :, 1] >= 22)
        return ink

    # Also detect dark/black handwriting strokes drawn on bright/white slides or PDF pages.
    before_gray = before.gray.astype(np.int16)
    after_gray = after.gray.astype(np.int16)
    dark_added = (changed & (before_gray >= 185) & (before_channels[:, :, 0] <= 65)
                  & ((before_gray - after_gray) >= 18))
    dark_removed = (changed & (after_gray >= 185) & (after_channels[:, :, 0] <= 65)
                    & ((after_gray - before_gray) >= 18))

    added = (count_color(after_channels, difference) | dark_added).astype(np.uint8)
    removed = (count_color(before_channels, -difference) | dark_removed).astype(np.uint8)
    return added, removed


def _substantial_ink(mask):
    _, _, components, _ = cv2.connectedComponentsWithStats(mask)
    components = components[1:]
    pixels = components[:, cv2.CC_STAT_AREA]
    return (np.any((pixels >= 65) & (components[:, cv2.CC_STAT_WIDTH] >= 16)
                   & (components[:, cv2.CC_STAT_HEIGHT] >= 13))
            or np.count_nonzero(pixels >= 12) >= 3 and pixels[pixels >= 12].sum() >= 95)


def _content_distance(before, after, *, local_detail=False):
    gray_after = after.gray
    chroma = cv2.absdiff(before.color, after.color)
    dark_top = _dark_letterbox_rows(before.gray, after.gray) if local_detail else 0
    regions = before.ignore_regions + after.ignore_regions
    if regions or dark_top > 0:
        gray_after = gray_after.copy()
        if dark_top > 0:
            cutoff = min(gray_after.shape[0], dark_top + 2)
            gray_after[:cutoff] = before.gray[:cutoff]
            chroma[:cutoff] = 0
        # Apply the union to both frames. Blanking only the frame with a detected
        # caption would turn the new mask itself into the biggest visual change.
        for bounds in _bounds(gray_after.shape, regions):
            gray_after[bounds] = before.gray[bounds]
            chroma[bounds] = 0
    delta = cv2.absdiff(before.gray, gray_after)
    changed = float(np.count_nonzero(delta >= 16) / delta.size)
    structure = ssim_distance(before.gray, gray_after)
    color = cv2.resize(chroma, (128, 72), interpolation=cv2.INTER_AREA).max(axis=2)
    changed_color = float(np.count_nonzero(color >= 25) / color.size)
    # High structure change with sub-pixel coverage is usually a cursor or one stroke.
    score = max(changed, min(structure * 0.30, changed * 2.1), changed_color * 0.70)
    if local_detail and 0.002 <= score < 0.012:
        # Colored or black-ink formulas can occupy < 1% of the slide. Give local changes
        # more weight when distributed across meaningful components outside top danmaku bands.
        difference = (chroma.max(axis=2) >= 27).astype(np.uint8)
        _, _, components, _ = cv2.connectedComponentsWithStats(difference)
        body_areas = []
        top_danmaku_areas = []
        for _, y, _w, h, area in components[1:]:
            if area < 16:
                continue
            if y + h <= 40 and h <= 12:
                top_danmaku_areas.append(area)
            else:
                body_areas.append(area)
        selected = body_areas if (len(body_areas) >= 2 or top_danmaku_areas) else (body_areas + top_danmaku_areas)
        meaningful = np.array(selected, dtype=np.int64)
        if len(meaningful) >= 3 and meaningful.sum() >= 175:
            score = max(score, 0.009 * min(1.5, meaningful.sum() / 175))
        elif any(_substantial_ink(mask) for mask in _ink_edit(before, after, dark_top_rows=dark_top)):
            score = max(score, 0.009)
    return score


def _content_change_mask(before, after, *, dark_top_rows=0):
    # Measure concentrated changes (e.g. formula values in a mostly static slide)
    # at the same 320 x 180 scale and with the same caption exclusions as above.
    changed = (cv2.absdiff(before.gray, after.gray) >= 16).astype(np.uint8)
    if dark_top_rows > 0:
        changed[:min(changed.shape[0], dark_top_rows + 2)] = 0
    for bounds in _bounds(changed.shape, before.ignore_regions + after.ignore_regions):
        changed[bounds] = 0
    return changed


def _has_local_content_change(before, after, *, dark_top_rows=0):
    changed = _content_change_mask(before, after, dark_top_rows=dark_top_rows)
    windows = cv2.boxFilter(changed, cv2.CV_32F, (40, 30), borderType=cv2.BORDER_CONSTANT)
    peak = float(windows.max())
    # A large local edit is enough. Smaller edits can matter in combination,
    # such as numbers changing in both a formula and its table.
    return peak >= 0.15 or (peak >= 0.08 and cv2.countNonZero(changed) >= 0.01 * changed.size)


def _distance(before, after):
    if type(before) is not type(after):
        return 1.0
    if isinstance(before, BoardSignature):
        return compare_board(before, after)
    return _content_distance(before, after)


def _overlap(a, b):
    if a is None or b is None:
        return a is b
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    return intersection / (area_a + area_b - intersection)


def _roi_area(roi):
    return (roi[2] - roi[0]) * (roi[3] - roi[1])


class _FrameTimeline:
    """Select representatives from a single stream of comparable views."""

    def __init__(self, mode, config=None):
        if mode not in {"ppt", "animation", "classroom"}:
            raise ValueError(f"未知视频模式：{mode}")
        config = config or {}
        self.mode = mode
        detector_config = config.get("keyframes", config)
        default_ignores = [(0, 0.88, 1, 1)] if mode == "animation" else []
        self.ignore_regions = tuple(tuple(region) for region in detector_config.get("ignore_regions", default_ignores))
        self.dynamic_ignore_regions = tuple(region for region in self.ignore_regions
                                            if mode != "animation" or region != (0, 0.88, 1, 1))
        self.content_threshold = float(detector_config.get("dedup_change_threshold", 0.022 if mode == "animation" else 0.009))
        self.feature_config = None
        feature_keys = {"blur_kernel", "canny_low", "canny_high", "pixel_delta", "thresholds", "weights"}
        if feature_keys <= detector_config.keys():
            self.feature_config = {"score_threshold": 1.0, "min_votes": 2, "min_changed_area": 0.001,
                                   **detector_config}
        self.board_threshold = float(detector_config.get("board_change_threshold", 0.007))
        self.board_quiet_delta = float(detector_config.get("board_quiet_delta", 0.0026))
        self.max_gap_ms = int(detector_config.get("max_sample_gap_ms", 5500))
        self._segment = None
        self._last_time = None
        self._reset()

    def _reset(self):
        self._anchor = None
        self._anchor_feature = None
        self._anchor_row = None
        self._representative = None
        self._start_ms = None
        self._end_ms = None
        self._change_score = 0.0
        self._pending = None
        self._pending_start_ms = None
        self._pending_confirmed = False
        self._quiet_from = None
        self._previous_board = None
        self._previous_roi = None
        self._slide_has_markup = False
        self._palette_free = None

    def _observation(self, time_ms, image, regions, surface):
        if self.mode != "classroom":
            signature = _recording_regions(_content_signature(image, regions), self.mode)
            return _Observation(time_ms, image, "content", None, signature)
        if surface is None:
            self._previous_board = self._previous_roi = None
            return None
        if surface.kind == "classroom_board":
            raw = board_signature(surface)
            for bounds in _bounds(raw.visible.shape, _relative_regions(regions, surface.roi)):
                raw.visible[bounds] = 0
                raw.ink[bounds] = 0
            previous = self._previous_board if _overlap(self._previous_roi, surface.roi) >= 0.80 else None
            signature = persistent_board(previous, raw)
            self._previous_board = raw
            self._previous_roi = surface.roi
            if signature.clarity < 0.42:
                return None
        else:
            self._previous_board = self._previous_roi = None
            excluded = _relative_regions(regions, surface.roi) + surface.occlusions
            signature = _content_signature(surface.image, excluded)
        visibility = raw.clarity if isinstance(signature, BoardSignature) else surface.visibility
        return _Observation(time_ms, image, surface.kind, surface.roi, signature, visibility)

    def _begin(self, first, start_ms=None, score=0.0):
        self._anchor = first.signature
        self._anchor_feature = None
        self._anchor_row = first if isinstance(first.signature, ContentSignature) and self.feature_config else None
        self._representative = first
        self._best_visibility = first.visibility
        self._start_ms = first.time_ms if start_ms is None else start_ms
        self._end_ms = first.time_ms
        self._change_score = score
        self._slide_has_markup = False
        self._palette_free = None
        self._clear_pending()

    def _clear_pending(self):
        self._pending = None
        self._pending_start_ms = None
        self._pending_confirmed = False
        self._quiet_from = None

    def _start_pending(self, row):
        self._pending = row
        self._pending_start_ms = self._quiet_from = row.time_ms
        self._pending_confirmed = False

    def _emit(self):
        if self._representative is None:
            return []
        item = self._representative
        if self._palette_free is not None and item.signature.palette_open:
            if _content_distance(self._palette_free.signature, item.signature, local_detail=True) < self.content_threshold:
                item = self._palette_free
        return [FrameCandidate(item.time_ms, item.image, self._segment, item.kind, item.roi,
                               self._start_ms, self._end_ms, self._change_score, item.signature,
                               visibility=item.visibility)]

    def _distance_to(self, row, target):
        if row.kind != target.kind or _overlap(row.roi, target.roi) < 0.78:
            return 1.0
        if isinstance(row.signature, ContentSignature) and isinstance(target.signature, ContentSignature):
            return _content_distance(row.signature, target.signature, local_detail=self.mode == "ppt")
        return _distance(row.signature, target.signature)

    def _describe(self, row, regions):
        image = crop_roi(row.image, row.roi)
        width = min(image.shape[1], int(self.feature_config.get("analysis_width", 640)))
        height = round(image.shape[0] * width / image.shape[1])
        if width != image.shape[1]:
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        return describe(image, {**self.feature_config, "ignore_regions": regions})

    def _content_change(self, row):
        score = _content_distance(self._anchor, row.signature, local_detail=self.mode == "ppt")
        # Use the established six signals to check borderline changes. The hard
        # lower bound prevents a cursor or a few pixels from creating an event.
        if self.feature_config is None or not self.content_threshold * 0.60 <= score < self.content_threshold:
            return score
        regions = tuple(dict.fromkeys(self._anchor.ignore_regions + row.signature.ignore_regions))
        if self._anchor_feature is None or self._anchor_feature[0] != regions:
            self._anchor_feature = regions, self._describe(self._anchor_row, regions)
        anchor = self._anchor_feature[1]
        feature = self._describe(row, regions)
        if feature.gray.shape != anchor.gray.shape:
            return score
        if compare(anchor, feature, self.feature_config)["trigger"]:
            return self.content_threshold
        return score

    def _can_replace_board(self, row):
        return row.signature.clarity >= 0.51

    def _extend(self, row):
        # Compare against the clearest sample in the group so that gradually
        # increasing occlusion cannot replace a clear view one step at a time.
        self._best_visibility = max(self._best_visibility, row.visibility)
        if row.visibility >= self._best_visibility - 0.035:
            self._representative = row
        self._end_ms = row.time_ms

    def _observe_board(self, row):
        previous = self._pending or self._representative
        change = _distance(self._anchor, row.signature)
        step = _distance(previous.signature, row.signature)
        if change is None or step is None:
            return []
        if change < self.board_threshold:
            if self._can_replace_board(row):
                self._extend(row)
            else:
                self._end_ms = row.time_ms
            self._clear_pending()
            return []

        if self._pending is None:
            self._start_pending(row)
            return []

        if step > self.board_quiet_delta:
            self._quiet_from = row.time_ms
        self._pending = row
        # Store the most recent actual image. Delay closing the preceding state while
        # the lecturer is still writing, then keep the completed state before erasure.
        settled = row.time_ms - self._quiet_from >= 2600
        long_change = row.time_ms - self._pending_start_ms >= 15000
        if (settled or long_change) and self._can_replace_board(row):
            keep = self._emit()
            self._begin(row, self._pending_start_ms, change)
            return keep
        return []

    def _observe_content(self, row, score):
        if score is None:
            return []
        if self.mode == "animation":
            panel = row.signature.document
            previous = self._representative.signature.document
            if panel is not None and previous is not None and _overlap(panel, previous) >= 0.75:
                # Frame-to-frame motion within the same readable document stays in one group.
                self._representative = row
                self._end_ms = row.time_ms
                self._clear_pending()
                return []
            if panel is not None and score >= 0.14:
                pending_panel = self._pending.signature.document if self._pending is not None else None
                if pending_panel is None or _overlap(panel, pending_panel) < 0.75:
                    self._start_pending(row)
                elif row.time_ms - self._pending_start_ms >= 450:
                    keep = self._emit()
                    self._begin(row, self._pending_start_ms, score)
                    return keep
                return []
        local_transition = (self.mode == "animation" and panel is None and previous is None
                            and 0.65 * self.content_threshold <= score < self.content_threshold
                            and _has_local_content_change(self._anchor, row.signature))
        if score < self.content_threshold and not local_transition:
            self._extend(row)
            self._clear_pending()
            return []

        if self._pending is None:
            self._start_pending(row)
            return []
        required_ms = 800 if self.mode == "classroom" else 850
        if row.kind == self._representative.kind == "classroom_board":
            # A brief wide cut often repeats the close-up at lower legibility.
            # Save it only if it remains the active teaching view for long enough.
            if _roi_area(row.roi) < 0.65 * _roi_area(self._representative.roi):
                required_ms = 5500
        stable = self._distance_to(row, self._pending)
        if local_transition and stable is not None and stable >= 0.003:
            self._start_pending(row)
            return []
        if stable is None or stable >= self.content_threshold:
            if row.kind != self._pending.kind or _overlap(row.roi, self._pending.roi) < 0.78:
                self._start_pending(row)
            self._pending = row
            self._pending_confirmed = False
            if row.time_ms - self._quiet_from < max(required_ms, 4500):
                return []
        else:
            self._pending = row
            self._pending_confirmed = row.time_ms - self._pending_start_ms >= 300
        if local_transition and stable is not None and stable < 0.003 and self._pending_confirmed:
            required_ms = 450
        if row.time_ms - self._quiet_from < required_ms:
            return []
        keep = self._emit()
        self._begin(row, self._pending_start_ms, score)
        return keep

    def _ppt_markup(self, row, score):
        if score >= 0.036:
            return None
        previous = self._representative
        dark_top = _dark_letterbox_rows(previous.signature.gray, row.signature.gray)
        step = _content_distance(previous.signature, row.signature, local_detail=dark_top > 0)
        if step < 0.0004 or step >= 0.025:
            return None
        added, removed = _ink_edit(previous.signature, row.signature, dark_top_rows=dark_top)
        added_count, removed_count = cv2.countNonZero(added), cv2.countNonZero(removed)
        if _rewritten_footer(added, removed):
            return None
        if self._slide_has_markup and removed_count > 1.65 * added_count and _substantial_ink(removed):
            keep = self._emit()
            self._begin(row, score=score)
            return keep
        if added_count >= 15 and added_count + removed_count >= 0.55 * step * added.size:
            self._slide_has_markup = True
            self._representative = row
            self._end_ms = row.time_ms
            self._clear_pending()
            return []
        if self._slide_has_markup and step < 0.008 and added_count >= removed_count:
            # A growing note may add a handful of pixels per sample. Keep the
            # completed run together until annotations are erased or the page changes.
            self._representative = row
            self._end_ms = row.time_ms
            self._clear_pending()
            return []
        return None

    def starts_segment(self, time_ms, segment):
        return self._segment != segment or (self._last_time is not None and (
            time_ms < self._last_time or time_ms - self._last_time > self.max_gap_ms))

    def observe(self, time_ms, image, segment, subtitle_regions, surface=None):
        keep = self.finish() if self.starts_segment(time_ms, segment) else []
        self._last_time = time_ms
        self._segment = segment
        regions = (self.ignore_regions if subtitle_regions is None else
                   self.dynamic_ignore_regions + tuple(tuple(region) for region in subtitle_regions))
        row = self._observation(time_ms, image, regions, surface)
        if row is None:
            if self._representative is not None and time_ms - self._end_ms > 1800:
                keep.extend(self.finish())
                self._last_time = time_ms
            elif self._representative is None:
                self._clear_pending()
            return keep
        if self._representative is None:
            if self.mode == "classroom" and isinstance(row.signature, ContentSignature):
                if (self._pending is None or
                        self._distance_to(row, self._pending) >= self.content_threshold):
                    self._start_pending(row)
                    return keep
                if time_ms - self._pending_start_ms < 350:
                    return keep
                self._begin(self._pending, self._pending_start_ms)
                self._extend(row)
            else:
                self._begin(row)
            return keep
        if (row.kind == self._representative.kind == "classroom_board"
                and _overlap(row.roi, self._representative.roi) >= 0.80):
            if self._pending is not None and (self._pending.kind != row.kind or _overlap(row.roi, self._pending.roi) < 0.80):
                self._clear_pending()
            keep.extend(self._observe_board(row))
            return keep
        score = 1.0
        if row.kind == self._representative.kind and _overlap(row.roi, self._representative.roi) >= 0.78:
            score = (self._content_change(row) if isinstance(row.signature, ContentSignature)
                     else _distance(self._anchor, row.signature))
        if self.mode == "ppt" and score is not None:
            if not self._representative.signature.palette_open:
                self._palette_free = self._representative
            markup = self._ppt_markup(row, score)
            if markup is not None:
                keep.extend(markup)
                return keep
        keep.extend(self._observe_content(row, score))
        return keep

    def finish(self):
        keep = self._emit()
        pending = self._pending
        if pending is not None and self._representative is not None:
            score = self._distance_to(pending, self._representative)
            if pending.kind == "classroom_board":
                valid = (self._representative.kind == "classroom_board"
                         and _overlap(pending.roi, self._representative.roi) >= 0.80
                         and pending.time_ms - self._pending_start_ms >= 1000
                         and self._can_replace_board(pending)
                         and score is not None and score >= self.board_threshold)
            else:
                valid = self._pending_confirmed and (score is not None and score >= self.content_threshold)
            if valid:
                self._begin(pending, self._pending_start_ms, score)
                keep.extend(self._emit())
        self._reset()
        self._last_time = None
        return keep


class FrameAnalyzer:
    """Consume sampled BGR frames in arrival order, splitting on media seeks."""

    def __init__(self, mode, config=None):
        self._timeline = _FrameTimeline(mode, config)
        self._surfaces = None
        if mode == "classroom":
            config = config or {}
            options = config.get("keyframes", config)
            self._surfaces = ClassroomSurfaces(config.get("board_roi", options.get("board_roi")))
            self._presentation = _FrameTimeline(mode, config)

    def observe(self, time_ms, image, segment=0, *, subtitle_regions=None):
        """Pass normalized caption boxes per frame, or None for the template fallback."""
        time_ms = int(time_ms)
        timeline = self._timeline
        if timeline._last_time == time_ms and timeline._segment == segment:
            return []
        if self._surfaces is None:
            return timeline.observe(time_ms, image, segment, subtitle_regions)
        if timeline.starts_segment(time_ms, segment):
            self._surfaces.reset()
        board, presentation = self._surfaces.observe(image)
        return (timeline.observe(time_ms, image, segment, subtitle_regions, board)
                + self._presentation.observe(time_ms, image, segment, subtitle_regions, presentation))

    def finish(self):
        selected = self._timeline.finish()
        if self._surfaces is not None:
            self._surfaces.reset()
            selected.extend(self._presentation.finish())
        return sorted(selected, key=lambda item: item.time_ms)


def _consolidate_board_steps(candidates):
    retained = []
    for item in candidates:
        if item.kind != "classroom_board":
            retained.append(item)
            continue
        reused = False
        for index in range(len(retained) - 1, -1, -1):
            prior = retained[index]
            if prior.kind != "classroom_board" or item.time_ms - prior.time_ms > 25000:
                break
            if prior.segment != item.segment:
                break
            if _overlap(prior.roi, item.roi) < 0.88:
                continue
            if item.group_start_ms > prior.group_end_ms + 8500:
                break
            progress = board_completion(prior.signature, item.signature, prior.roi, item.roi)
            if progress is None:
                break
            if any(board_completion(row.signature, item.signature, row.roi, item.roi) is None
                   for row in prior.board_support):
                break
            if not progress and item.visibility < prior.visibility - 0.035:
                # Two views can agree where both are exposed but reveal different
                # pieces. Keep them separately when the later one loses visibility.
                break
            support = prior.board_support + (replace(prior, frame=None, board_support=()),)
            merged = replace(item, board_support=support, board_local_start_ms=item.group_start_ms,
                             group_start_ms=min(prior.group_start_ms, item.group_start_ms),
                             group_end_ms=max(prior.group_end_ms, item.group_end_ms))
            retained.pop(index)
            retained.append(merged)
            reused = True
            break
        if not reused:
            retained.append(item)
    return sorted(retained, key=lambda item: item.time_ms)


def deduplicate_candidates(candidates, mode, config=None, *, persistent_band=None):
    """Merge adjoining media-time groups and replay copies, keeping their last view."""
    config = config or {}
    detector_config = config.get("keyframes", config)
    time_tolerance_ms = int(detector_config.get("dedup_time_tolerance_ms", 900))
    board_limit = float(detector_config.get("board_change_threshold", 0.007)) * 0.75
    content_limit = float(detector_config.get("dedup_change_threshold", 0.022 if mode == "animation" else 0.009)) * 0.85
    result = []
    if persistent_band and mode in {"ppt", "animation"}:
        candidates = (item.with_caption_band(persistent_band.get(item.segment), item.segment)
                      if isinstance(persistent_band, dict) else item.with_caption_band(persistent_band, None)
                      for item in candidates)
    for candidate in sorted(candidates, key=lambda item: (item.group_start_ms, item.time_ms)):
        duplicate = None
        nearest = True
        for index in range(len(result) - 1, -1, -1):
            previous = result[index]
            if candidate.caption_run != previous.caption_run:
                continue
            # Different angles, even if close in time, may show different board columns.
            if candidate.group_start_ms > previous.group_end_ms + time_tolerance_ms:
                continue
            if candidate.kind != previous.kind or _overlap(candidate.roi, previous.roi) < 0.80:
                continue
            adjacent = nearest if mode == "classroom" else index == len(result) - 1
            nearest = False
            if not adjacent and candidate.group_start_ms > previous.group_end_ms:
                continue
            if isinstance(candidate.signature, ContentSignature):
                score = _content_distance(previous.signature, candidate.signature, local_detail=mode == "ppt")
            else:
                score = _distance(previous.signature, candidate.signature)
            limit = board_limit if candidate.kind == "classroom_board" else content_limit
            zoom = (mode == "animation" and isinstance(candidate.signature, ContentSignature)
                    and isinstance(previous.signature, ContentSignature) and index == len(result) - 1
                    and 0 <= candidate.time_ms - previous.time_ms <= 4500
                    and _same_zooming_document_graph(previous.signature, candidate.signature))
            similar = score is not None and score < limit
            if similar and not zoom and isinstance(candidate.signature, ContentSignature):
                dark_top = _dark_letterbox_rows(previous.signature.gray, candidate.signature.gray) if mode == "ppt" else 0
                # Recheck only pairs the whole-frame score would merge. These
                # are already candidate teaching states from the timeline.
                similar = not _has_local_content_change(previous.signature, candidate.signature, dark_top_rows=dark_top)
            if zoom or similar:
                duplicate = index
                break
        if duplicate is None:
            result.append(candidate)
            continue
        previous = result[duplicate]
        latest = candidate if candidate.time_ms >= previous.time_ms else previous
        if mode == "classroom" and abs(candidate.visibility - previous.visibility) > 0.035:
            latest = max((candidate, previous), key=lambda item: item.visibility)
        result[duplicate] = replace(latest, group_start_ms=min(candidate.group_start_ms, previous.group_start_ms),
                                    group_end_ms=max(candidate.group_end_ms, previous.group_end_ms))
    ordered = sorted(result, key=lambda item: item.time_ms)
    if mode == "classroom":
        return _consolidate_board_steps(ordered)
    if mode == "ppt":
        return _consolidate_ppt_steps(ordered, content_limit)
    return ordered


def _rewritten_footer(added, removed):
    footer = int(0.8 * removed.shape[0])
    erased = cv2.countNonZero(removed[footer:])
    return erased >= 15 and cv2.countNonZero(added[footer:]) >= 15 and erased * 3 >= cv2.countNonZero(added)


def _consolidate_ppt_steps(candidates, content_limit):
    """Merge consecutive progressive handwriting/annotation steps on the same static PPT/PDF page."""
    retained = []
    for item in candidates:
        if not isinstance(item.signature, ContentSignature) or not retained:
            retained.append(item)
            continue
        prior = retained[-1]
        if (not isinstance(prior.signature, ContentSignature)
                or prior.segment != item.segment or prior.caption_run != item.caption_run
                or prior.kind != item.kind
                or _overlap(prior.roi, item.roi) < 0.80
                or item.group_start_ms > prior.group_end_ms + 30000
                or item.time_ms - prior.time_ms > 60000):
            retained.append(item)
            continue
        dark_top = _dark_letterbox_rows(prior.signature.gray, item.signature.gray)
        dist = _content_distance(prior.signature, item.signature, local_detail=True)
        # Case 1: Identical slide body after masking top dark-letterbox danmaku.
        same_body = dist < content_limit and not _has_local_content_change(
            prior.signature, item.signature, dark_top_rows=dark_top
        )
        # Case 2: Monotonic progressive handwriting (black ink or colored pen) on the same page.
        progressive = False
        if not same_body and dist < 0.045:
            added, removed = _ink_edit(prior.signature, item.signature, dark_top_rows=dark_top)
            added_n, removed_n = cv2.countNonZero(added), cv2.countNonZero(removed)
            changed_mask = _content_change_mask(prior.signature, item.signature, dark_top_rows=dark_top)
            changed_n = cv2.countNonZero(changed_mask)
            if (not _rewritten_footer(added, removed) and added_n >= 15 and added_n >= 2.0 * max(1, removed_n)
                    and changed_n > 0 and added_n >= 0.45 * changed_n):
                progressive = True
        if same_body or progressive:
            retained[-1] = replace(
                item,
                group_start_ms=min(prior.group_start_ms, item.group_start_ms),
                group_end_ms=max(prior.group_end_ms, item.group_end_ms),
            )
        else:
            retained.append(item)
    return retained

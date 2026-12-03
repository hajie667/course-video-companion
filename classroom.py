"""Locate classroom teaching surfaces and track persistent writing on them."""

from dataclasses import dataclass
from math import isfinite

import cv2
import numpy as np


_BOARD_SIZE = (384, 192)
_GREEN_CLOSE = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 7))
_GREEN_OPEN = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 7))
_SCREEN_FILL = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
_INK_TOLERANCE = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
_STROKE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
_ALIGNMENT_WINDOW = cv2.createHanningWindow(_BOARD_SIZE, cv2.CV_32F)


def normalize_roi(value):
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or len(value) != 4:
        raise ValueError("区域应为 [x0, y0, x1, y1] 四个归一化坐标。")
    x0, y0, x1, y1 = rectangle = tuple(map(float, value))
    if (not all(map(isfinite, rectangle))
            or not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1)
            or x1 - x0 < 0.08 or y1 - y0 < 0.08):
        raise ValueError("区域坐标须在 0 和 1 之间，宽、高均至少为画面的 8%。")
    return rectangle


def crop_roi(image, roi):
    if roi is None:
        return image
    height, width = image.shape[:2]
    x0, y0, x1, y1 = roi
    return image[round(y0 * height):round(y1 * height), round(x0 * width):round(x1 * width)]


def _intersection_over_union(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    areas = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (areas - intersection)


def _green_surface(hsv):
    return cv2.inRange(hsv, (35, 25, 22), (98, 255, 194))


def _rectangles(mask, close_kernel, open_kernel):
    connected = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
    connected = cv2.morphologyEx(connected, cv2.MORPH_OPEN, open_kernel)
    contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return sorted(map(cv2.boundingRect, contours), key=lambda rect: rect[2] * rect[3], reverse=True)


def _rectangular_surface(mask, *, minimum_area, minimum_fill, minimum_width=0.36):
    height, width = mask.shape
    for x, y, w, h in _rectangles(mask, _GREEN_CLOSE, _GREEN_OPEN):
        if w < width * minimum_width or h < height * 0.18 or w * h < width * height * minimum_area:
            continue
        if cv2.countNonZero(mask[y:y + h, x:x + w]) / (w * h) < minimum_fill:
            continue
        return x / width, y / height, (x + w) / width, (y + h) / height
    return None


@dataclass
class TeachingSurface:
    kind: str
    roi: tuple[float, float, float, float]
    image: np.ndarray
    green_board: bool = False
    visibility: float = 1.0
    occlusions: tuple = ()


class ClassroomSurfaces:
    def __init__(self, board_roi=None):
        self.manual_roi = normalize_roi(board_roi)
        self.reset()

    def reset(self):
        self.tracked_roi = None
        self.screen_roi = None

    def observe(self, frame):
        small = cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        green = _green_surface(hsv)
        board = self.manual_roi
        if board is None:
            board = _rectangular_surface(green, minimum_area=0.12, minimum_fill=0.50)
            if self.tracked_roi is not None:
                covered = crop_roi(green, self.tracked_roi)
                coverage = cv2.countNonZero(covered) / covered.size
                if coverage >= 0.45 and (board is None or _intersection_over_union(board, self.tracked_roi) >= 0.60):
                    board = self.tracked_roi
            self.tracked_roi = board

        presentation = self._presentation(frame, small, hsv, board)
        if presentation is not None and board is not None:
            a, b, c, d = board
            x, y, right, bottom = presentation.roi
            covered = max(0, min(c, right) - max(a, x)) * max(0, min(d, bottom) - max(b, y))
            if covered >= 0.35 * (c - a) * (d - b):
                # A large insert hides too much of the board to be a representative.
                board = None
        writing = (self._surface(frame, "classroom_board", board, green_board=self.manual_roi is None)
                   if board is not None else None)
        return writing, presentation

    def _presentation(self, frame, small, hsv, board):
        # A projection is usually a flat screen with a bright, low-saturation field.
        # Requiring dark text/linework inside its border avoids saving plain walls.
        screen = cv2.inRange(hsv, (0, 0, 185), (179, 85, 255))
        roi = _rectangular_surface(screen, minimum_area=0.16, minimum_fill=0.72, minimum_width=0.29)
        if roi is None:
            dimmer = cv2.inRange(hsv, (0, 0, 164), (179, 85, 255))
            roi = _rectangular_surface(dimmer, minimum_area=0.16, minimum_fill=0.82, minimum_width=0.29)
            if roi is not None:
                screen = dimmer
        filled = cv2.morphologyEx(screen, cv2.MORPH_CLOSE, _SCREEN_FILL)
        if self.screen_roi is not None:
            visible = crop_roi(filled, self.screen_roi)
            same_panel = roi is None or _intersection_over_union(roi, self.screen_roi) >= 0.79
            if same_panel and cv2.countNonZero(visible) / visible.size >= 0.76:
                roi = self.screen_roi
        visibility = 1.0
        bright_panel = roi is not None
        if bright_panel:
            visible = crop_roi(filled, roi)
            visibility = cv2.countNonZero(visible) / visible.size
        elif board is None:
            # Digital slides also use dark, predominantly flat backgrounds.
            # A near-full-frame panel with many persistent line details may be such a slide.
            dark = cv2.inRange(hsv, (0, 0, 0), (179, 255, 78))
            roi = _rectangular_surface(dark, minimum_area=0.71, minimum_fill=0.75)
        if roi is None:
            self.screen_roi = None
            return None
        inner = crop_roi(small, roi)
        gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
        guard = max(2, gray.shape[0] // 30)
        edge = cv2.Canny(gray[guard:-guard, guard:-guard], 40, 110)
        if edge.size == 0 or cv2.countNonZero(edge) / edge.size < 0.007:
            self.screen_roi = None
            return None
        width = roi[2] - roi[0]
        height = roi[3] - roi[1]
        kind = "classroom_slide" if width >= 0.95 and height >= 0.86 else "classroom_projection"
        if (kind == "classroom_projection" and roi[3] >= 0.985
                and (roi[0] <= 0.015 or roi[2] >= 0.985)
                and (board is None or roi[1] >= board[3] - 0.04)):
            # The wall or desk can fill a lower corner beneath the teaching area.
            self.screen_roi = None
            return None
        if kind == "classroom_projection" and roi[1] <= 0.015 and roi[3] >= 0.985:
            # A wall strip that fills the camera height often contains a small
            # sign and an upper watermark. Check the spatial extent of linework.
            h, w = gray.shape
            interior = cv2.Canny(gray[round(h * 0.13):round(h * 0.92),
                                      round(w * 0.09):round(w * 0.91)], 40, 110)
            active = np.array([[cv2.countNonZero(tile) >= 0.03 * tile.size
                                for tile in np.array_split(band, 3, axis=1)]
                               for band in np.array_split(interior, 3)])
            if not active.any(axis=1).all() or active.any(axis=0).sum() < 2:
                self.screen_roi = None
                return None
        self.screen_roi = roi if bright_panel else None
        occlusions = ()
        if bright_panel and kind == "classroom_projection":
            occlusions = self._screen_occlusions(visible)
        return TeachingSurface(kind, roi, crop_roi(frame, roi), visibility=visibility, occlusions=occlusions)

    @staticmethod
    def _screen_occlusions(visible):
        height, width = visible.shape
        _, _, components, _ = cv2.connectedComponentsWithStats(255 - visible)
        return tuple((x / width, y / height, (x + w) / width, (y + h) / height)
                     for x, y, w, h, area in components[1:]
                     if area >= 0.025 * visible.size and w >= 0.06 * width and h >= 0.19 * height
                     and (x == 0 or y == 0 or x + w == width or y + h == height))

    @staticmethod
    def _surface(frame, kind, roi, green_board=False):
        image = crop_roi(frame, roi)
        return TeachingSurface(kind, roi, image, green_board)


@dataclass
class BoardSignature:
    ink: np.ndarray
    visible: np.ndarray

    @property
    def clarity(self):
        return cv2.countNonZero(self.visible) / self.visible.size


def board_signature(surface):
    view = cv2.resize(surface.image, _BOARD_SIZE, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
    green = _green_surface(hsv)
    if surface.green_board or cv2.countNonZero(green) / green.size >= 0.35:
        # The teacher masks out the board surface. Existing chalk and new chalk
        # are visible where the local background still belongs to the board.
        background = green
        polarity = "light"
    else:
        # Let a user-selected ROI also cover a whiteboard or a neutral chalkboard.
        level = float(np.median(gray))
        radius = 35 if level > 130 else 28
        background = cv2.inRange(gray, max(0, level - radius), min(255, level + radius))
        polarity = "dark" if level > 130 else "light"

    background_density = cv2.boxFilter(background, cv2.CV_32F, (13, 13))
    visible = (background_density >= 145).astype(np.uint8)
    # Top/black-hat isolates thin strokes from gradual illumination changes.
    operation = cv2.MORPH_BLACKHAT if polarity == "dark" else cv2.MORPH_TOPHAT
    stroke = cv2.morphologyEx(gray, operation, _STROKE_KERNEL)
    ink = ((stroke >= 14) & (visible != 0)).astype(np.uint8)
    ink[:4] = 0
    ink[-4:] = 0
    ink[:, :5] = 0
    ink[:, -5:] = 0
    return BoardSignature(ink, visible)


def persistent_board(previous, current):
    if previous is None:
        return current
    persistent = current.ink & cv2.dilate(previous.ink, _INK_TOLERANCE)
    visible = previous.visible & current.visible
    return BoardSignature(persistent & visible, visible)


def board_completion(before, after, before_roi=None, after_roi=None):
    """Return whether a later view adds ink, or None if it cannot cover the earlier view."""
    if before_roi is not None and before_roi != after_roi:
        ax0, ay0, ax1, ay1 = before_roi
        bx0, by0, bx1, by1 = after_roi
        w, h = _BOARD_SIZE
        transform = np.float32([[(bx1 - bx0) / (ax1 - ax0), 0, w * (bx0 - ax0) / (ax1 - ax0)],
                                [0, (by1 - by0) / (ay1 - ay0), h * (by0 - ay0) / (ay1 - ay0)]])
        field = cv2.warpAffine(np.ones_like(after.visible), transform, _BOARD_SIZE,
                               flags=cv2.INTER_NEAREST)
        outside = cv2.countNonZero(before.ink & (1 - field))
        if outside > max(40, cv2.countNonZero(before.ink) * 0.035):
            return None
        after = BoardSignature(cv2.warpAffine(after.ink, transform, _BOARD_SIZE, flags=cv2.INTER_NEAREST),
                               cv2.warpAffine(after.visible, transform, _BOARD_SIZE, flags=cv2.INTER_NEAREST))
    shared = before.visible & after.visible
    area = cv2.countNonZero(shared)
    old = cv2.countNonZero(before.ink)
    common_ink = cv2.countNonZero(before.ink & shared)
    if area < 0.56 * shared.size or common_ink < max(100, 0.60 * old):
        return None
    progression = _completion_delta(before, after, shared, area, common_ink)
    if progression is not None:
        return progression
    first = (before.ink & shared).astype(np.float32)
    second = (after.ink & shared).astype(np.float32)
    (dx, dy), response = cv2.phaseCorrelate(first, second, _ALIGNMENT_WINDOW)
    if response < 0.48 or not 0.75 <= max(abs(dx), abs(dy)) <= 3:
        return None
    transform = np.float32([[1, 0, -round(dx)], [0, 1, -round(dy)]])
    aligned = BoardSignature(cv2.warpAffine(after.ink, transform, _BOARD_SIZE, flags=cv2.INTER_NEAREST),
                             cv2.warpAffine(after.visible, transform, _BOARD_SIZE, flags=cv2.INTER_NEAREST))
    shared = before.visible & aligned.visible
    area = cv2.countNonZero(shared)
    common_ink = cv2.countNonZero(before.ink & shared)
    if area < 0.56 * shared.size or common_ink < max(100, 0.60 * old):
        return None
    return _completion_delta(before, aligned, shared, area, common_ink)


def _completion_delta(before, after, shared, area, common_ink):
    # Ignore the unstable one-pixel rim where the visible board meets a person or crop edge.
    shared = cv2.erode(shared, _INK_TOLERANCE, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    lost = before.ink & (1 - cv2.dilate(after.ink, _INK_TOLERANCE)) & shared
    gained = after.ink & (1 - cv2.dilate(before.ink, _INK_TOLERANCE)) & shared
    # A small but concentrated edit can be an erased number or symbol.
    local = cv2.boxFilter(lost, cv2.CV_32F, (25, 17), borderType=cv2.BORDER_CONSTANT)
    if cv2.countNonZero(lost) > min(0.0018 * area, 0.075 * common_ink) or local.max() >= 0.08:
        return None
    return cv2.countNonZero(gained) >= 0.0020 * area


def _ink_difference(before, after):
    visible = before.visible & after.visible
    area = cv2.countNonZero(visible)
    if area < visible.size * 0.34:
        return None
    new_ink = after.ink & (1 - cv2.dilate(before.ink, _INK_TOLERANCE)) & visible
    removed_ink = before.ink & (1 - cv2.dilate(after.ink, _INK_TOLERANCE)) & visible
    return max(cv2.countNonZero(new_ink), cv2.countNonZero(removed_ink)) / area


def compare_board(before, after):
    difference = _ink_difference(before, after)
    if difference is None or difference < 0.005:
        return difference
    # Align small camera translations using stable chalk. Large pans and cuts may
    # reveal teaching content outside the old view and use separate groups.
    visible = before.visible & after.visible
    source = (before.ink & visible).astype(np.float32)
    target = (after.ink & visible).astype(np.float32)
    if min(cv2.countNonZero(source), cv2.countNonZero(target)) < 150:
        return difference
    (dx, dy), response = cv2.phaseCorrelate(source, target, _ALIGNMENT_WINDOW)
    if response < 0.36 or max(abs(dx), abs(dy)) > 7:
        return difference
    dx, dy = round(dx), round(dy)
    if dx == dy == 0:
        return difference
    transform = np.float32([[1, 0, -dx], [0, 1, -dy]])
    aligned = BoardSignature(
        cv2.warpAffine(after.ink, transform, _BOARD_SIZE, flags=cv2.INTER_NEAREST),
        cv2.warpAffine(after.visible, transform, _BOARD_SIZE, flags=cv2.INTER_NEAREST),
    )
    aligned_difference = _ink_difference(before, aligned)
    return min(difference, aligned_difference) if aligned_difference is not None else difference

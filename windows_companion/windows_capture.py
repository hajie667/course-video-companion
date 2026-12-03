"""Capture the selected Windows player, clock, and optional output audio."""

import asyncio
from collections import deque
import ctypes
from ctypes import wintypes
import io
from pathlib import Path
import re
from threading import Lock
import time
import wave

from PIL import ImageGrab


def parse_position(value):
    """Convert a player position such as 01:02 or 1:23:45 to milliseconds."""
    parts = re.fullmatch(r"(?:(\d+):)?(\d{1,2}):(\d{2})", value.strip())
    if parts is None:
        raise ValueError("请输入播放器时间，例如 07:23 或 1:07:23。")
    hours, minutes, seconds = (int(part or 0) for part in parts.groups())
    if (minutes >= 60 and parts.group(1) is not None) or seconds >= 60:
        raise ValueError("请输入有效的播放器时间。")
    return (hours * 3600 + minutes * 60 + seconds) * 1000


def clock_text(milliseconds):
    seconds = max(0, milliseconds // 1000)
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"


class WindowCapture:
    def __init__(self):
        self.user32 = ctypes.WinDLL("user32", use_last_error=True)
        self.kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self.user32.GetForegroundWindow.restype = wintypes.HWND
        self.user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
        self.user32.GetAncestor.restype = wintypes.HWND
        self.user32.WindowFromPoint.argtypes = [wintypes.POINT]
        self.user32.WindowFromPoint.restype = wintypes.HWND
        self.user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
        self.user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        self.user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        self.user32.IsWindowVisible.argtypes = [wintypes.HWND]
        self.user32.IsIconic.argtypes = [wintypes.HWND]
        self.user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        self.user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
        self.kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        self.kernel32.OpenProcess.restype = wintypes.HANDLE
        self.kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        self.kernel32.QueryFullProcessImageNameW.argtypes = [
            wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD),
        ]
        self.user32.EnumWindows.argtypes = [ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM), wintypes.LPARAM]
        self._last_rect = None

    def process_stem(self, handle):
        pid = wintypes.DWORD()
        if not self.user32.GetWindowThreadProcessId(handle, ctypes.byref(pid)):
            return ""
        process = self.kernel32.OpenProcess(0x1000, False, pid.value)
        if not process:
            return ""
        try:
            filename = ctypes.create_unicode_buffer(1024)
            size = wintypes.DWORD(len(filename))
            if self.kernel32.QueryFullProcessImageNameW(process, 0, filename, ctypes.byref(size)):
                return Path(filename.value).stem.casefold()
        finally:
            self.kernel32.CloseHandle(process)
        return ""

    def app_info(self, handle):
        stem = self.process_stem(handle)
        if any(token in stem for token in ("bilibili", "哔哩哔哩")):
            return {"stem": stem, "keywords": ("bilibili", "哔哩哔哩")}
        if any(token in stem for token in ("douyin", "抖音", "aweme")):
            return {"stem": stem, "keywords": ("douyin", "抖音", "aweme")}
        return {"stem": stem, "keywords": (stem,)} if stem else {"stem": "", "keywords": ()}

    def available(self, include_all=False, exclude_handles=()):
        windows = []
        excluded = {int(handle) for handle in exclude_handles}
        shell_titles = {"program manager", "windows input experience", "microsoft text input application",
                        "default ime", "msctfime ui"}

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def add(handle, unused):
            length = self.user32.GetWindowTextLengthW(handle)
            if not length or not self.user32.IsWindowVisible(handle):
                return True
            title = ctypes.create_unicode_buffer(length + 1)
            self.user32.GetWindowTextW(handle, title, length + 1)
            pid = wintypes.DWORD()
            self.user32.GetWindowThreadProcessId(handle, ctypes.byref(pid))
            if int(handle) in excluded:
                return True
            process = self.kernel32.OpenProcess(0x1000, False, pid.value)
            stem = ""
            if process:
                try:
                    filename = ctypes.create_unicode_buffer(1024)
                    size = wintypes.DWORD(len(filename))
                    if self.kernel32.QueryFullProcessImageNameW(process, 0, filename, ctypes.byref(size)):
                        stem = Path(filename.value).stem.casefold()
                finally:
                    self.kernel32.CloseHandle(process)
            normalized = title.value.strip().casefold()
            preferred = ("bilibili" in stem or "哔哩哔哩" in stem or normalized in {"哔哩哔哩", "哔哩哔哩客户端"}
                         or "douyin" in stem or "抖音" in stem or "aweme" in stem or "抖音" in normalized)
            if not include_all and not preferred:
                return True
            rect = wintypes.RECT()
            if not preferred and (normalized in shell_titles or
                                  not self.user32.GetClientRect(handle, ctypes.byref(rect)) or
                                  rect.right < 200 or rect.bottom < 120):
                return True
            windows.append((int(handle), title.value.strip(), 0 if preferred else 1))
            return True

        self.user32.EnumWindows(add, 0)
        return [(handle, title) for handle, title, _ in sorted(windows, key=lambda row: (row[2], row[1].casefold(), row[0]))]

    def _client_rect_screen(self, handle):
        bounds = wintypes.RECT()
        origin = wintypes.POINT()
        if not self.user32.GetClientRect(handle, ctypes.byref(bounds)) or not self.user32.ClientToScreen(
            handle, ctypes.byref(origin)
        ):
            return None
        if bounds.right < 80 or bounds.bottom < 60:
            return None
        return (origin.x, origin.y, origin.x + bounds.right, origin.y + bounds.bottom, bounds.right, bounds.bottom)

    def _is_region_visible(self, handle, left, top, right, bottom, occluder_rect=None):
        try:
            if occluder_rect is not None:
                ox0, oy0, ox1, oy1 = occluder_rect
                if max(left, ox0) < min(right, ox1) and max(top, oy0) < min(bottom, oy1):
                    return False
            width = max(1, right - left)
            height = max(1, bottom - top)
            # 9-point probe (4 corners inset 8%, 4 edge midpoints inset 8%, and center)
            probes = (
                (0.08, 0.08), (0.50, 0.08), (0.92, 0.08),
                (0.08, 0.50), (0.50, 0.50), (0.92, 0.50),
                (0.08, 0.92), (0.50, 0.92), (0.92, 0.92),
            )
            for rx, ry in probes:
                pt = wintypes.POINT(int(left + width * rx), int(top + height * ry))
                top_win = self.user32.WindowFromPoint(pt)
                if not top_win or self.user32.GetAncestor(top_win, 2) != handle:
                    return False
            return True
        except (AttributeError, OSError):
            return False

    def image(self, handle, preview=False, roi=None, expected_size=None, occluder_rect=None):
        if not self.user32.IsWindowVisible(handle) or self.user32.IsIconic(handle):
            return None
        before = self._client_rect_screen(handle)
        if before is None:
            return None
        left, top, right, bottom, width, height = before
        if not preview:
            prev = getattr(self, "_last_rect", None)
            current_key = (handle, left, top, right, bottom)
            self._last_rect = current_key
            # Skip frame while the window is actively being dragged or resized to prevent race crops.
            if prev is not None and prev[0] == handle and prev[1:] != (left, top, right, bottom):
                return None
            if expected_size and any(abs(actual - old) > max(12, round(.03 * old))
                                     for actual, old in zip((width, height), expected_size)):
                roi = None
            if roi is not None:
                vx0 = left + round(roi[0] * width)
                vy0 = top + round(roi[1] * height)
                vx1 = left + round(roi[2] * width)
                vy1 = top + round(roi[3] * height)
            else:
                vx0, vy0, vx1, vy1 = left, top, right, bottom
            if not self._is_region_visible(handle, vx0, vy0, vx1, vy1, occluder_rect):
                return None
        try:
            pic = ImageGrab.grab(bbox=(left, top, right, bottom), all_screens=True)
        except OSError:
            return None
        after = self._client_rect_screen(handle)
        if after != before:
            return None
        if not preview and not self._is_region_visible(handle, vx0, vy0, vx1, vy1, occluder_rect):
            return None
        return pic


class MediaClock:
    """Read global Windows media controls when the Bilibili client publishes them."""

    def __init__(self, app_keywords=None):
        from winrt.windows.media.control import GlobalSystemMediaTransportControlsSessionManager

        self.loop = asyncio.new_event_loop()
        try:
            self.manager = self.loop.run_until_complete(self.open(GlobalSystemMediaTransportControlsSessionManager))
        except Exception:
            self.loop.close()
            raise
        self.previous_raw = None
        self.previous_update = None
        self.previous_change = time.monotonic()
        self.duration_ms = None
        self.title = ""
        if app_keywords is None:
            app_keywords = ("bilibili", "哔哩哔哩", "douyin", "抖音", "aweme")
        self.app_keywords = tuple(keyword.casefold() for keyword in app_keywords if keyword)

    @staticmethod
    async def open(manager_type):
        return await manager_type.request_async()

    def read(self):
        if not self.app_keywords:
            return None
        session = next((item for item in self.manager.get_sessions()
                        if any(keyword in item.source_app_user_model_id.casefold() for keyword in self.app_keywords)), None)
        if session is None:
            return None
        if not self.title:
            try:
                self.title = self.loop.run_until_complete(self.properties(session)).title or ""
            except (OSError, RuntimeError):
                pass
        info = session.get_playback_info()
        rate = float(info.playback_rate or 1)
        playing = info.playback_status.name == "PLAYING"
        timeline = session.get_timeline_properties()
        start = timeline.start_time.total_seconds()
        position = max(0, timeline.position.total_seconds() - start)
        duration = timeline.end_time.total_seconds() - start
        if duration <= 0:
            return None
        self.duration_ms = round(duration * 1000)
        update = timeline.last_updated_time
        now = time.monotonic()
        if (position, update) != (self.previous_raw, self.previous_update):
            self.previous_raw = position
            self.previous_update = update
            self.previous_change = now
        if playing:
            position = min(duration, position + (now - self.previous_change) * rate)
        return round(position * 1000), playing and position < duration, rate

    @staticmethod
    async def properties(session):
        return await session.try_get_media_properties_async()

    def close(self):
        self.loop.close()


class OCRClock:
    """Use EasyOCR on a user-selected crop of the player's current-time text."""

    def __init__(self, models, *, download_enabled=True):
        import easyocr

        self.reader = easyocr.Reader(["ch_sim", "en"], gpu=False, verbose=False, detector=False,
                                     model_storage_directory=str(models), download_enabled=download_enabled)
        self.previous = None
        self.changed_at = None
        self.position = None

    def observe(self, image, now):
        import numpy as np

        enlarged = image.resize((max(140, image.width * 2), max(45, image.height * 2)))
        pieces = self.reader.recognize(np.asarray(enlarged.convert("L")), detail=1,
                                       allowlist="0123456789:", paragraph=False)
        if not pieces:
            return None
        _, text, confidence = pieces[0]
        if confidence < 0.25:
            return None
        try:
            decoded = parse_position(text)
        except ValueError:
            return None
        if self.previous is None or decoded != self.previous:
            self.position = self.previous
            if self.previous is not None and (decoded < self.previous or decoded - self.previous > 2000):
                self.position = None
            self.previous = decoded
            self.changed_at = now
        playing = self.position is not None and now - self.changed_at < 1.20
        return decoded + (min(950, round((now - self.changed_at) * 1000)) if playing else 0), playing, 1.0

    def reset(self):
        self.previous = self.position = self.changed_at = None


class LoopbackAudio:
    """Buffer WASAPI output independently of the picture capture loop."""

    BUFFER_SECONDS = 30

    def __init__(self):
        import pyaudiowpatch as pyaudio

        self._lock = Lock()
        self._blocks = deque()
        self._buffered_bytes = 0
        self._closed = False
        self.dropped_blocks = 0
        self.input_overflows = 0
        self._continue = pyaudio.paContinue
        self._input_overflow = pyaudio.paInputOverflow
        self.driver = pyaudio.PyAudio()
        try:
            device = self.driver.get_default_wasapi_loopback()
            self.rate = int(device["defaultSampleRate"])
            self.channels = int(device["maxInputChannels"])
            self._max_bytes = self.BUFFER_SECONDS * self.rate * self.channels * 2
            self.stream = self.driver.open(format=pyaudio.paInt16, channels=self.channels,
                                           rate=self.rate, input=True, frames_per_buffer=1024,
                                           input_device_index=device["index"], stream_callback=self._callback)
        except Exception:
            self.driver.terminate()
            raise

    def _callback(self, in_data, frame_count, time_info, status_flags):
        with self._lock:
            if not self._closed:
                if status_flags & self._input_overflow:
                    self.input_overflows += 1
                if in_data:
                    self._blocks.append(in_data)
                    self._buffered_bytes += len(in_data)
                    while self._buffered_bytes > self._max_bytes:
                        self._buffered_bytes -= len(self._blocks.popleft())
                        self.dropped_blocks += 1
        return None, self._continue

    def read(self):
        with self._lock:
            blocks = self._blocks
            self._blocks = deque()
            self._buffered_bytes = 0
            closed = self._closed
        if blocks:
            return b"".join(blocks)
        if closed or not self.stream.is_active():
            raise OSError("WASAPI 环回音频流已停止。")
        return b""

    def to_wav(self, buffers):
        with io.BytesIO() as output:
            with wave.open(output, "wb") as handle:
                handle.setnchannels(self.channels)
                handle.setsampwidth(2)
                handle.setframerate(self.rate)
                for buffer in buffers:
                    handle.writeframesraw(buffer)
            return output.getvalue()

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._blocks.clear()
            self._buffered_bytes = 0
        try:
            try:
                self.stream.stop_stream()
            except OSError:
                pass
            finally:
                self.stream.close()
        finally:
            self.driver.terminate()

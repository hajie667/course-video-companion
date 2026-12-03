"""External Windows companion for watching a video in the Bilibili desktop app.

Provides a modern dual-mode desktop interface:
1. Offline Capture & HTML Report: auto-hosts the local watch_service, captures
   Bilibili desktop playback + WASAPI loopback audio, supports 1.0x-2.0x speed
   and progress-bar seek re-calibration, and outputs offline HTML reports.
2. Online AI Note Prompt Helper: inspects generated report folders and builds a
   copyable prompt specifying which folder to open and where to save notes.
"""

from concurrent.futures import ThreadPoolExecutor
import ctypes
from http.client import HTTPException
import io
import json
import os
from pathlib import Path
from queue import Empty, Full, Queue
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from uuid import uuid4
import webbrowser

from PIL import ImageTk

try:
    from windows_companion.roi_tracker import reference_image, relocate_roi_after_resize
    from windows_companion.windows_capture import (
        LoopbackAudio, MediaClock, OCRClock, WindowCapture, clock_text, parse_position,
    )
    from windows_companion.ai_prompt import PROMPT_STYLES, build_ai_note_prompt, inspect_report_dir
except ImportError:
    from roi_tracker import reference_image, relocate_roi_after_resize
    from windows_capture import (
        LoopbackAudio, MediaClock, OCRClock, WindowCapture, clock_text, parse_position,
    )
    from ai_prompt import PROMPT_STYLES, build_ai_note_prompt, inspect_report_dir


SERVICE = "http://127.0.0.1:8765"
RETRY_DELAYS = (0.25, 0.6, 1.2, 2.0)
RETRY_STATUSES = {408, 425, 429, 500, 502, 503, 504}
MANUAL_RATES = (1.0, 1.25, 1.5, 2.0)
MANUAL_RATE_OPTIONS = tuple(f"{rate}x" for rate in MANUAL_RATES)

# Unified project visual palette (matches HTML reports & final defense theme)
PALETTE = {
    "bg": "#F2F6F5",
    "card": "#FFFFFF",
    "border": "#D4E0DE",
    "divider": "#E5EEEC",
    "ink": "#1E2B30",
    "slate": "#56686F",
    "muted": "#7C8F96",
    "teal": "#087F75",
    "teal_hover": "#06665E",
    "teal_soft": "#E6F4F2",
    "teal_soft_hover": "#D2EAE6",
    "teal_border": "#A8D5CF",
    "amber": "#C46A20",
    "amber_hover": "#A55516",
    "amber_soft": "#FDF3E7",
    "amber_border": "#E8C39E",
    "blue": "#3563A8",
    "blue_soft": "#EBF2FA",
    "green": "#1E7F4B",
    "green_soft": "#E8F6EE",
    "red": "#B83B3B",
    "red_soft": "#FDEEEE",
    "ghost": "#F2F6F5",
    "ghost_hover": "#E2ECEA",
    "disabled_bg": "#DCE5E4",
    "disabled_fg": "#8DA0A3",
}
FONT_FAMILY = "Microsoft YaHei UI"
MODE_OPTIONS = (
    ("classroom", "传统课堂（推荐）"),
    ("ppt", "PPT 与屏幕"),
    ("animation", "教学动画"),
)


def parse_rate(value):
    message = f"请选择播放倍速：{'、'.join(MANUAL_RATE_OPTIONS)}。"
    if not isinstance(value, str):
        raise ValueError(message)
    try:
        rate = float(value.strip().removesuffix("x"))
    except ValueError:
        raise ValueError(message) from None
    if rate not in MANUAL_RATES:
        raise ValueError(message)
    return rate


def _default_output_root():
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "outputs" / "watch"
    return Path(__file__).resolve().parents[1] / "outputs" / "watch"


def _open_folder(path):
    target = Path(path)
    if target.is_file():
        target = target.parent
    if not target.exists():
        return False
    if hasattr(os, "startfile"):
        os.startfile(str(target))
        return True
    webbrowser.open(target.as_uri())
    return True


def _load_embedded_starter():
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import watch_service

    return watch_service.start_embedded_server


class DeliveryError(RuntimeError):
    def __init__(self, message, retry=False, status=None):
        super().__init__(message)
        self.retry = retry
        self.status = status


class LocalService:
    def __init__(self, token, base_url=None):
        self.token = token
        self.base_url = base_url

    def request(self, path, body=None, mime="application/json", capture_id=None):
        headers = {"Authorization": f"Bearer {self.token}"}
        if capture_id:
            headers["X-Capture-Id"] = capture_id
        if body is not None:
            headers["Content-Type"] = mime
            if mime == "application/json":
                body = json.dumps(body, ensure_ascii=False).encode()
        for attempt, delay in enumerate((*RETRY_DELAYS, None)):
            try:
                result = self.request_once(path, body, headers)
                if capture_id and path != "/sessions":
                    receipt = result.get("receipt") or {}
                    if receipt.get("id") != capture_id or receipt.get("state") not in {"accepted", "duplicate"}:
                        raise DeliveryError("未收到对应采集编号的确认。", retry=True)
                return result
            except DeliveryError as error:
                if delay is None or not error.retry or (body is None and attempt >= 1):
                    raise
                time.sleep(delay)

    def request_once(self, path, body, headers):
        try:
            with urlopen(Request((self.base_url or SERVICE).rstrip("/") + path, body, headers), timeout=3) as response:
                result = json.load(response)
                if not isinstance(result, dict):
                    raise ValueError("回执格式不完整。")
                return result
        except HTTPError as error:
            try:
                result = json.load(error)
                detail = result.get("error") or result.get("detail") if isinstance(result, dict) else None
            except (ValueError, OSError):
                detail = None
            raise DeliveryError(detail or f"本地服务返回 {error.code}", error.code in RETRY_STATUSES,
                                error.code) from error
        except (ValueError, URLError, OSError, HTTPException) as error:
            raise DeliveryError("本地服务未返回完整回执。请确认服务已启动。", retry=True) from error


def crop(image, box):
    return image.crop(tuple(round(number * size) for number, size in zip(box, (*image.size, *image.size))))


def choose_mini_card_position(card_size, screen_size, target_rect=None, roi=None, margin=12):
    """Place the card outside the normalized (x, y, width, height) playback ROI if possible."""
    width, height = card_size
    screen_width, screen_height = screen_size
    min_x = min(margin, max(0, screen_width - width))
    min_y = min(margin, max(0, screen_height - height))
    max_x = max(min_x, screen_width - width - margin)
    max_y = max(min_y, screen_height - height - 48)
    corners = [(max_x, max_y), (max_x, min_y), (min_x, max_y), (min_x, min_y)]
    if target_rect is None:
        return corners[0]
    left, top, right, bottom = target_rect
    if roi is not None:
        rx, ry, rw, rh = roi
        span_x, span_y = right - left, bottom - top
        right, bottom = left + (rx + rw) * span_x, top + (ry + rh) * span_y
        left, top = left + rx * span_x, top + ry * span_y
    left, top, right, bottom = map(round, (left, top, right, bottom))
    preferred = [(right + margin, top), (right + margin, bottom - height),
                 (right - width, bottom + margin), (left, bottom + margin),
                 (left - width - margin, top), (right - width, top - height - margin)]

    def overlap(position):
        x_pos, y_pos = position
        return (max(0, min(x_pos + width, right) - max(x_pos, left))
                * max(0, min(y_pos + height, bottom) - max(y_pos, top)))

    return min(((min(max_x, max(min_x, x_pos)), min(max_y, max(min_y, y_pos)))
                for x_pos, y_pos in preferred + corners), key=overlap)


def choose_box(parent, image, title, callback):
    preview = tk.Toplevel(parent)
    preview.title(title)
    preview.transient(parent)
    preview.configure(bg=PALETTE["ink"])
    tip = tk.Label(
        preview,
        text=f"  {title}  （按住左键拖拽框选，松开确认 · 按 Esc 取消）",
        bg=PALETTE["teal"], fg="#FFFFFF", font=(FONT_FAMILY, 10, "bold"),
        anchor="w", pady=7, padx=10,
    )
    tip.pack(fill="x")
    preview_image = image.copy()
    preview_image.thumbnail((min(1080, parent.winfo_screenwidth() - 90), min(660, parent.winfo_screenheight() - 150)))
    picture = ImageTk.PhotoImage(preview_image)
    area = tk.Canvas(preview, width=preview_image.width, height=preview_image.height, highlightthickness=0, cursor="crosshair")
    area.pack()
    area.create_image(0, 0, image=picture, anchor="nw")
    area.picture = picture
    selection = area.create_rectangle(0, 0, 0, 0, outline="#2EE6B8", width=3)
    points = []

    def start(event):
        points[:] = [event.x, event.y]

    def drag(event):
        if points:
            area.coords(selection, *points, event.x, event.y)

    def release(event):
        if not points:
            return
        x0, x1 = sorted((points[0], event.x))
        y0, y1 = sorted((points[1], event.y))
        if x1 - x0 >= 10 and y1 - y0 >= 8:
            callback((max(0, x0 / preview_image.width), max(0, y0 / preview_image.height),
                      min(1, x1 / preview_image.width), min(1, y1 / preview_image.height)))
            preview.destroy()

    area.bind("<ButtonPress-1>", start)
    area.bind("<B1-Motion>", drag)
    area.bind("<ButtonRelease-1>", release)
    preview.bind("<Escape>", lambda event: preview.destroy())
    return preview


class Recording:
    def __init__(self, service, settings, notifications):
        self.service = service
        self.settings = settings
        self.notifications = notifications
        self.controls = Queue()
        self.stop = threading.Event()
        self.pending = Queue(maxsize=240)
        self.missing = []
        self.ending = False
        self.finish_deadline = None
        self.permanent_failure = None
        self.stream = None
        self.audio_buffers = []
        self.audio_times = None
        self.interval = None
        self.sequence = 0
        self.captured_frames = 0
        self.captured_audio = 0
        self.capture_error = None
        self.uploader = None
        self.thread = threading.Thread(target=self.run, daemon=True)

    def event(self, kind, value=None):
        self.notifications.put((kind, value))

    @staticmethod
    def entry(kind, start, end, segment):
        return {"id": uuid4().hex, "kind": kind, "start_ms": start, "end_ms": end, "segment": segment}

    def send(self, endpoint, body, kind, start, end, segment, mime="application/json"):
        entry = self.entry(kind, start, end, segment)
        try:
            self.pending.put_nowait((endpoint, body, mime, entry))
        except Full:
            self.missing.append({**entry, "reason": "待确认的数据太多，未能排入发送队列。"})

    def upload_loop(self):
        while True:
            item = self.pending.get()
            try:
                if item is None:
                    return
                endpoint, body, mime, entry = item
                if self.permanent_failure:
                    self.missing.append({**entry, "reason": self.permanent_failure})
                    continue
                if self.finish_deadline and time.monotonic() >= self.finish_deadline:
                    self.missing.append({**entry, "reason": "结束记录时，本地服务未能及时收到这条数据。"})
                    continue
                self.service.request(f"/sessions/{self.session_id}/{endpoint}", body, mime, capture_id=entry["id"])
            except DeliveryError as error:
                self.missing.append({**entry, "reason": str(error)})
                if error.status in {401, 403, 404}:
                    self.permanent_failure = str(error)
            finally:
                self.pending.task_done()

    def flush(self):
        if self.interval:
            start, end, segment = self.interval
            if end > start:
                self.send("timeline", {"start_ms": start, "end_ms": end, "segment": segment},
                          "timeline", start, end, segment)
            self.interval = None
        if self.stream and self.audio_times:
            start, end, segment, rate = self.audio_times
            if end > start + 175:
                try:
                    body = self.stream.to_wav(self.audio_buffers)
                except (OSError, ValueError) as error:
                    self.missing.append({**self.entry("audio", start, end, segment),
                                         "reason": f"已录制的音频无法编码。{error}"})
                else:
                    self.captured_audio += 1
                    self.send(f"audio?start_ms={start}&end_ms={end}&segment={segment}&rate={rate}",
                              body, "audio", start, end, segment, "audio/wav")
            self.audio_buffers = []
            self.audio_times = None

    def frame(self, image, position):
        image = crop(image, self.settings["roi"]).convert("RGB")
        image.thumbnail((1600, 1600))
        with io.BytesIO() as output:
            try:
                image.save(output, "JPEG", quality=91)
            except OSError as error:
                self.missing.append({**self.entry("frame", position, position, self.sequence),
                                     "reason": f"播放器截图无法编码。{error}"})
            else:
                self.captured_frames += 1
                self.send(f"frames?time_ms={position}&segment={self.sequence}", output.getvalue(),
                          "frame", position, position, self.sequence, "image/jpeg")

    def record_audio(self, position, previous_position, connected, playing, rate):
        if self.stream is None:
            return
        try:
            audio = self.stream.read()
        except OSError as error:
            self.capture_error = f"输出音频读取失败。{error}"
            if connected and playing:
                self.flush()
                self.missing.append({**self.entry("audio", previous_position, position, self.sequence),
                                     "reason": self.capture_error})
            return
        if not audio or not connected or not playing:
            return
        if self.audio_times is None:
            self.audio_times = (previous_position, position, self.sequence, rate)
        self.audio_times = (self.audio_times[0], position, self.sequence, rate)
        self.audio_buffers.append(audio)

    def watch(self, player_clock, optical_clock):
        capture = WindowCapture()
        mini_rect = self.settings.get("mini_rect_provider")
        last_target = None
        previous = None
        last_picture = None
        last_ocr_attempt = 0
        reading = None
        ocr_sync_anchor = None
        auto_start = bool(self.settings.get("auto_start", False)) and player_clock is None
        start_position = self.settings["position"]
        start_wall_time = time.monotonic() + (float(self.settings.get("start_delay", 0.3)) if auto_start else 0.0)
        running = auto_start
        manual = auto_start
        manual_rate = self.settings.get("rate", 1.0)
        maximum_gap = 2450 if optical_clock else 1500
        last_status = None
        last_telemetry = 0.0
        stay_open_until = None
        roi = self.settings.get("roi")
        last_clean_crop = self.settings.get("roi_ref_image")
        while not self.stop.wait(0.23):
            now = time.monotonic()
            while True:
                try:
                    action, supplied_position, *supplied_rate = self.controls.get_nowait()
                except Empty:
                    break
                if action == "roi":
                    roi = self.settings["roi"] = supplied_position
                    self.settings["roi_window_size"] = supplied_rate[0]
                    last_clean_crop = supplied_rate[1] if len(supplied_rate) > 1 else None
                elif action == "rate":
                    if manual and running and now >= start_wall_time:
                        start_position = start_position + max(0, round((now - start_wall_time) * 1000 * manual_rate))
                    elif previous:
                        start_position = previous[0]
                    if supplied_rate:
                        manual_rate = supplied_rate[0]
                    manual = True
                    start_wall_time = now
                elif action == "seek":
                    manual = True
                    start_position, start_wall_time, running = supplied_position, now, True
                    if supplied_rate:
                        manual_rate = supplied_rate[0]
                else:
                    manual = action != "auto"
                    if action == "run":
                        start_position, start_wall_time, running = supplied_position, now + 1.5, True
                        if supplied_rate:
                            manual_rate = supplied_rate[0]
                    elif action == "hold":
                        if manual and running and now >= start_wall_time:
                            start_position = start_position + max(0, round((now - start_wall_time) * 1000 * manual_rate))
                        running = False
                self.flush()
                previous = last_picture = None
                self.sequence += 1
                if optical_clock:
                    optical_clock.reset()
                reading = None
                ocr_sync_anchor = None
            if mini_rect is not None:
                before_card = mini_rect()
                image = capture.image(self.settings["window"], roi=roi, expected_size=self.settings.get("roi_window_size"),
                                      occluder_rect=before_card)
                if mini_rect() is not before_card:
                    image = None
                target = capture._last_rect
                if last_target is not None and target != last_target:
                    self.event("target-moved")
                last_target = target
            else:
                try:
                    image = capture.image(self.settings["window"], roi=roi, expected_size=self.settings.get("roi_window_size"))
                except TypeError:
                    image = capture.image(self.settings["window"])
            resized_notice = None
            expected_size = self.settings.get("roi_window_size")
            if image is not None and expected_size is not None and hasattr(image, "size"):
                w0, h0 = expected_size
                w, h = image.size
                tol_w = max(12, round(0.03 * w0))
                tol_h = max(12, round(0.03 * h0))
                if abs(w - w0) > tol_w or abs(h - h0) > tol_h:
                    match = relocate_roi_after_resize(last_clean_crop, roi, expected_size, image)
                    if match['matched']:
                        roi = self.settings['roi'] = match['roi']
                        self.settings['roi_window_size'] = image.size
                        self.flush()
                        previous = last_picture = reading = ocr_sync_anchor = None
                        self.sequence += 1
                        if optical_clock:
                            optical_clock.reset()
                        self.event('roi-tracked', (roi, image.size, match['score'], match['method']))
                        resized_notice = f"已自动追踪新窗口播放区（{w}×{h}），无缝续录中。"
                    else:
                        image = None
                        resized_notice = (f"B 站窗口尺寸已变为 {w}×{h}（原 {w0}×{h0}），画面变动较大暂未自动锁定；"
                                          "请恢复原大小或点「重选播放区域」续录。")
                if image is not None and roi is not None:
                    last_clean_crop = reference_image(crop(image, roi).convert('RGB')) or last_clean_crop
            if manual:
                position = start_position + (max(0, round((now - start_wall_time) * 1000 * manual_rate))
                                             if running else 0)
                if running and now >= start_wall_time and optical_clock and image and now - last_ocr_attempt >= 0.72:
                    last_ocr_attempt = now
                    obs = optical_clock.observe(crop(image, self.settings["clock_roi"]), now)
                    if obs:
                        obs_pos = obs[0]
                        if ocr_sync_anchor is not None:
                            prev_obs_pos, prev_obs_wall = ocr_sync_anchor
                            obs_dt = now - prev_obs_wall
                            obs_jump = obs_pos - prev_obs_pos
                            if 0.2 <= obs_dt <= 2.5 and 0 <= obs_jump <= max(3500, round(obs_dt * 1000 * manual_rate + 1800)):
                                if abs(obs_pos - position) >= 2500:
                                    self.flush()
                                    previous = last_picture = None
                                    self.sequence += 1
                                    start_position = obs_pos
                                    start_wall_time = now
                                    position = obs_pos
                        ocr_sync_anchor = (obs_pos, now)
                clock = (position, running and now >= start_wall_time, manual_rate)
                clock_label = "手动校时" if manual_rate == 1.0 else f"手动校时 {manual_rate}x"
            else:
                clock = player_clock.read() if player_clock else None
                clock_label = "Windows 播放时间"
                if clock and player_clock.duration_ms and clock[0] >= player_clock.duration_ms - 140:
                    stay_open_until = stay_open_until or now + 2
                    if now >= stay_open_until:
                        break
                else:
                    stay_open_until = None
                if clock is None and optical_clock and image and now - last_ocr_attempt >= 0.72:
                    last_ocr_attempt = now
                    reading = optical_clock.observe(crop(image, self.settings["clock_roi"]), now)
                if clock is None and optical_clock and reading and now - last_ocr_attempt < 1.15:
                    clock_label = "读取播放器计时显示"
                    position, playing, rate = reading
                    clock = (position + (round((now - last_ocr_attempt) * 1000) if playing else 0), playing, rate)
            if clock is None:
                position, playing, rate = start_position, False, 1.0
                status = "未检测到自动时钟，请点击「更新时间戳」开始走表。"
            else:
                position, playing, rate = clock
                status = (f"已暂停　{clock_text(position)}" if (manual and not running)
                          else f"{clock_label}　{clock_text(position)}")
            if not image or resized_notice:
                status = resized_notice or "B 站播放区域被遮挡、正在拖动或已最小化，请保持视频画面静止可见（支持左右分屏）。"
            effective = playing and image is not None
            connected = False
            if previous and effective:
                previous_time, previous_wall, previous_rate = previous
                delta = position - previous_time
                gap = (now - previous_wall) * 1000
                media_gap_limit = max(maximum_gap, round(maximum_gap * previous_rate))
                connected = 0 <= delta <= min(media_gap_limit, gap * previous_rate + 1150) and rate == previous_rate
            if not connected:
                self.flush()
                if previous:
                    self.sequence += 1
                last_picture = None
            elif position > previous[0]:
                if self.interval is None:
                    self.interval = (previous[0], position, self.sequence)
                else:
                    self.interval = (self.interval[0], position, self.sequence)
            self.record_audio(position, previous[0] if previous else position, connected, effective, rate)
            if effective and (last_picture is None or position - last_picture >= 475):
                self.frame(image, position)
                last_picture = position
            if self.interval and self.interval[1] - self.interval[0] >= 8000:
                self.flush()
            previous = (position, now, rate) if effective else None
            if status != last_status:
                self.event("status", status)
                last_status = status
            if now - last_telemetry >= 0.5:
                last_telemetry = now
                self.event("telemetry", (self.captured_frames, self.captured_audio, clock_text(position), effective))

    def run(self):
        player_clock = None
        optical_clock = None
        self.session_id = None
        problem = None
        try:
            try:
                keywords = self.settings.get("media_app_keywords")
                if keywords is None or keywords:
                    player_clock = MediaClock(keywords)
                    player_clock.read()
            except (ImportError, OSError, RuntimeError):
                if player_clock:
                    player_clock.close()
                player_clock = None
            metadata = {key: self.settings.get(key) for key in ("title", "video_url", "mode", "note_path")}
            metadata["capture_source"] = self.settings.get("capture_source", "windows-desktop")
            if player_clock:
                metadata["duration_ms"] = player_clock.duration_ms
            if player_clock and not metadata.get("title"):
                metadata["title"] = player_clock.title
            metadata["title"] = metadata["title"] or "B 站课堂"
            self.session_id = self.service.request("/sessions", metadata, capture_id=uuid4().hex)["id"]
            self.event("started", self.session_id)
            self.uploader = threading.Thread(target=self.upload_loop, daemon=True)
            self.uploader.start()
            if self.settings.get("clock_roi"):
                try:
                    models = self.settings.get("model_dir")
                    if models is None:
                        models = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1])) / ".models"
                    optical_clock = OCRClock(Path(models), download_enabled=self.settings.get(
                        "ocr_download_enabled", not getattr(sys, "frozen", False)))
                except Exception as error:
                    self.capture_error = f"计时文字识别不可用。{error}"
            if self.settings["audio"]:
                try:
                    self.stream = LoopbackAudio()
                except (ImportError, OSError, RuntimeError) as error:
                    self.capture_error = f"系统输出音频无法录制。{error}"
            self.watch(player_clock, optical_clock)
        except Exception as error:
            problem = str(error)
        finally:
            if self.uploader:
                self.finish_deadline = time.monotonic() + 30
                self.flush()
                self.pending.put(None)
                self.uploader.join()
            if self.stream:
                self.stream.close()
            if player_clock:
                player_clock.close()
            if self.session_id:
                self.ending = True
                self.finish_upload()
            notice = problem or self.capture_error
            if notice:
                self.event("error", notice)
            if not self.session_id:
                self.event("idle")

    def finish_upload(self):
        try:
            result = self.service.request(f"/sessions/{self.session_id}/finish", {"missing": self.missing})
        except Exception as error:
            self.event("finish-pending", str(error))
        else:
            self.event("finished", result)


# =============================================================================
# Modern UI Building Blocks (Zero extra third-party GUI dependencies)
# =============================================================================
class FlatButton(tk.Button):
    """Crisp modern flat button with hover and disabled color transitions."""

    def __init__(self, parent, text, command=None, variant="primary", padx=14, pady=7,
                 font_size=10, bold=True, **kwargs):
        self._variant = variant
        styles = {
            "primary":   (PALETTE["teal"], PALETTE["teal_hover"], "#FFFFFF", PALETTE["teal"]),
            "amber":     (PALETTE["amber"], PALETTE["amber_hover"], "#FFFFFF", PALETTE["amber"]),
            "soft":      (PALETTE["teal_soft"], PALETTE["teal_soft_hover"], PALETTE["teal_hover"], PALETTE["teal_border"]),
            "ghost":     (PALETTE["ghost"], PALETTE["ghost_hover"], PALETTE["ink"], PALETTE["border"]),
            "blue_soft": (PALETTE["blue_soft"], "#DAE7F6", PALETTE["blue"], "#B6CCE8"),
        }
        bg, hover, fg, border = styles[variant]
        self._bg, self._hover, self._fg, self._border = bg, hover, fg, border
        weight = "bold" if bold else "normal"
        super().__init__(
            parent, text=text, command=command,
            bg=bg, fg=fg, activebackground=hover, activeforeground=fg,
            disabledforeground=PALETTE["disabled_fg"],
            relief="flat", bd=0, highlightthickness=1,
            highlightbackground=border, highlightcolor=border,
            padx=padx, pady=pady, cursor="hand2",
            font=(FONT_FAMILY, int(round(font_size)), weight),
            **kwargs,
        )
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)

    def _on_enter(self, _event=None):
        if str(self["state"]) != "disabled":
            super().configure(bg=self._hover)

    def _on_leave(self, _event=None):
        if str(self["state"]) != "disabled":
            super().configure(bg=self._bg)

    def set_state(self, state):
        if state == "disabled":
            super().configure(state="disabled", bg=PALETTE["disabled_bg"],
                              highlightbackground=PALETTE["border"], cursor="arrow")
        else:
            super().configure(state="normal", bg=self._bg, fg=self._fg,
                              highlightbackground=self._border, cursor="hand2")


class SegmentedGroup(tk.Frame):
    """Horizontal pill selector bound to a tk.StringVar."""

    def __init__(self, parent, options, variable, on_change=None, accent=None):
        super().__init__(parent, bg=PALETTE["ghost"], highlightthickness=1, highlightbackground=PALETTE["border"])
        self.variable = variable
        self.on_change = on_change
        self.accent = accent or PALETTE["teal"]
        self.buttons = {}
        for idx, (value, label) in enumerate(options):
            btn = tk.Button(
                self, text=label, relief="flat", bd=0, padx=5, pady=5, cursor="hand2",
                font=(FONT_FAMILY, 9, "bold"),
                command=lambda v=value: self.select(v),
            )
            btn.pack(side="left", padx=(2 if idx == 0 else 1, 2 if idx == len(options) - 1 else 1), pady=2)
            self.buttons[value] = btn
        self.refresh()

    def select(self, value):
        self.variable.set(value)
        self.refresh()
        if self.on_change:
            self.on_change(value)

    def refresh(self):
        current = self.variable.get()
        for value, btn in self.buttons.items():
            if value == current:
                btn.configure(bg=self.accent, fg="#FFFFFF", activebackground=self.accent, activeforeground="#FFFFFF")
            else:
                btn.configure(bg=PALETTE["ghost"], fg=PALETTE["slate"],
                              activebackground=PALETTE["ghost_hover"], activeforeground=PALETTE["ink"])

    def set_enabled(self, enabled):
        state = "normal" if enabled else "disabled"
        for btn in self.buttons.values():
            btn.configure(state=state, cursor="hand2" if enabled else "arrow")


class ModernCheck(tk.Frame):
    """Modern checkbox with crisp white checkmark on teal background (no Motif 'x' or dotted focus)."""

    def __init__(self, parent, text, variable, bg=None, font_size=9):
        bg = bg or PALETTE["card"]
        super().__init__(parent, bg=bg, cursor="hand2")
        self.variable = variable
        self._bg = bg
        self.canvas = tk.Canvas(self, width=18, height=18, bg=bg, highlightthickness=0, bd=0, cursor="hand2")
        self.canvas.pack(side="left", padx=(0, 7))
        self.label = tk.Label(self, text=text, bg=bg, fg=PALETTE["ink"],
                              font=(FONT_FAMILY, font_size), cursor="hand2")
        self.label.pack(side="left")
        for widget in (self, self.canvas, self.label):
            widget.bind("<Button-1>", self._toggle)
        self._trace_id = variable.trace_add("write", lambda *_a: self.redraw())
        self.bind("<Destroy>", self._on_destroy)
        self.redraw()

    def _on_destroy(self, _event=None):
        if self._trace_id is not None:
            try:
                self.variable.trace_remove("write", self._trace_id)
            except tk.TclError:
                pass
            self._trace_id = None

    def _toggle(self, _event=None):
        self.variable.set(not bool(self.variable.get()))

    def redraw(self):
        if not self.canvas.winfo_exists():
            return
        self.canvas.delete("all")
        checked = bool(self.variable.get())
        if checked:
            self.canvas.create_rectangle(1, 1, 17, 17, fill=PALETTE["teal"], outline=PALETTE["teal"], width=1)
            self.canvas.create_line(4, 9, 8, 13, 14, 5, fill="#FFFFFF", width=2.2, capstyle="round", joinstyle="round")
        else:
            self.canvas.create_rectangle(1, 1, 17, 17, fill="#FFFFFF", outline="#9FB5B2", width=1.5)


def make_card(parent, title, accent=None, subtitle=None):
    outer = tk.Frame(parent, bg=PALETTE["card"], highlightthickness=1, highlightbackground=PALETTE["border"])
    header = tk.Frame(outer, bg=PALETTE["card"])
    header.pack(fill="x", padx=14, pady=(8, 4))
    bar = tk.Frame(header, bg=accent or PALETTE["teal"], width=4, height=15)
    bar.pack(side="left", padx=(0, 8))
    bar.pack_propagate(False)
    tk.Label(header, text=title, bg=PALETTE["card"], fg=PALETTE["ink"],
             font=(FONT_FAMILY, 10, "bold")).pack(side="left")
    if subtitle:
        tk.Label(header, text=subtitle, bg=PALETTE["card"], fg=PALETTE["muted"],
                 font=(FONT_FAMILY, 9), justify="left", wraplength=300).pack(anchor="w", padx=12)
    body = tk.Frame(outer, bg=PALETTE["card"])
    body.pack(fill="both", expand=True, padx=14, pady=(0, 8))
    return outer, body


class Companion:
    def __init__(self, root):
        self.root = root
        root.title("教学视频伴侣 · 离线关键帧与 AI 笔记工作台")
        self._apply_window_icon(root)
        root.configure(bg=PALETTE["bg"])
        root.minsize(420, 320)
        self.is_mini_mode = False
        self._mini_screen_rect = None
        for event in ("<Configure>", "<Map>", "<Unmap>"):
            root.bind(event, self._publish_card_rect, add="+")
        self._configure_ttk()

        # Core state
        self.capture = WindowCapture()
        self.events = Queue()
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.recording = None
        self.session_id = None
        self.finishing = False
        self.close_after_finish = False
        self._autofilled_sessions = set()
        self._terminal_sessions = set()
        self.service = None
        self.embedded = None
        self.closing = False
        self._after_id = None
        self.result_url = None
        self.last_report_dir = None
        self.status_poll = None
        self.windows = {}
        self.window_keywords = {}
        self.roi = None
        self.roi_window_size = None
        self.roi_ref_image = None
        self.clock_roi = None
        self._picking_clock = False
        self._picking_roi = False

        # Tk Variables
        self.active_tab = tk.StringVar(value="offline")
        self.window_name = tk.StringVar()
        self.mode_code = tk.StringVar(value="classroom")
        self.title = tk.StringVar()
        self.output_root = tk.StringVar(value=str(_default_output_root()))
        self.audio_enabled = tk.BooleanVar(value=True)
        self.position = tk.StringVar(value="00:00")
        self.rate = tk.StringVar(value="1.0x")
        self.show_all_windows = tk.BooleanVar(value=False)
        self.show_all_windows.trace_add("write", lambda *_args: self.refresh_windows())

        # External service (advanced optional override)
        self.use_external = tk.BooleanVar(value=False)
        self.external_url = tk.StringVar(value=SERVICE)
        self.external_token = tk.StringVar()

        # Live telemetry variables
        self.engine_badge_text = tk.StringVar(value="● 正在启动本地离线引擎…")
        self.status = tk.StringVar(value="第 1 步：打开教学视频播放窗口并选择目标窗口与 16:9 播放区域（支持左右分屏）。")
        self.metric_frames = tk.StringVar(value="0 帧 · 留 0 组")
        self.metric_subtitles = tk.StringVar(value="0 段音频 · 0 条字幕")
        self.metric_clock = tk.StringVar(value="待开始")
        self.subtitle_preview = tk.StringVar(value="录制开始后，此处将实时显示语音/字幕预览…")
        self._live_frames = 0
        self._live_audio = 0
        self._keyframe_groups = 0
        self._subtitle_count = 0

        # Online AI Prompt Helper tab variables
        self.ai_report_dir = tk.StringVar()
        self.ai_note_path = tk.StringVar()
        self.ai_style = tk.StringVar(value="obsidian")
        self.ai_extra = tk.StringVar()
        self.ai_summary_text = tk.StringVar(value="完成一次离线录制后将自动载入报告目录，也可手动选择任意历史报告文件夹。")
        self.ai_copy_feedback = tk.StringVar(value="")

        self._build_layout()
        self._center_window(900, 770)
        self.refresh_windows()
        self._boot_embedded_server()

        root.protocol("WM_DELETE_WINDOW", self.close)
        self._after_id = root.after(160, self.update)

    @staticmethod
    def _apply_window_icon(root):
        candidates = []
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass) / "windows_companion" / "assets" / "app_icon.ico")
        candidates.append(Path(__file__).resolve().parent / "assets" / "app_icon.ico")
        for icon_path in candidates:
            if icon_path.is_file():
                try:
                    root.iconbitmap(default=str(icon_path))
                except (tk.TclError, OSError):
                    try:
                        root.iconbitmap(str(icon_path))
                    except (tk.TclError, OSError):
                        pass
                break

    def _configure_ttk(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Modern.TCombobox", fieldbackground="#FFFFFF", background="#FFFFFF",
                        foreground=PALETTE["ink"], bordercolor=PALETTE["border"],
                        arrowcolor=PALETTE["teal"], padding=(7, 4), font=(FONT_FAMILY, 9))
        style.map("Modern.TCombobox",
                  fieldbackground=[("readonly", "#FFFFFF")],
                  selectbackground=[("readonly", PALETTE["teal_soft"])],
                  selectforeground=[("readonly", PALETTE["ink"])])
        style.configure("Modern.TEntry", fieldbackground="#FFFFFF", foreground=PALETTE["ink"],
                        bordercolor=PALETTE["border"], padding=(7, 4), font=(FONT_FAMILY, 9))
        style.configure("Modern.TCheckbutton", background=PALETTE["card"], foreground=PALETTE["ink"],
                        font=(FONT_FAMILY, 9))
        style.map("Modern.TCheckbutton", background=[("active", PALETTE["card"])])

    def _center_window(self, w, h):
        self.root.update_idletasks()
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        w = min(w, max(420, sw - 40))
        h = min(h, max(320, sh - 60))
        x = max(16, (sw - w) // 2)
        y = max(12, (sh - h) // 2 - 12)
        self.root.geometry(f"{w}x{h}+{x}+{y}")

    def _build_layout(self):
        # 1. Top Brand Header Banner (auto-height so high-DPI fonts never clip)
        self.header = header = tk.Frame(self.root, bg=PALETTE["teal"])
        header.pack(fill="x")

        self.mini_toggle_btn = FlatButton(header, "⊟ 精简小卡", command=self.toggle_mini_mode,
                                          variant="soft", padx=6, pady=4, font_size=9)
        self.mini_toggle_btn.pack(side="right", padx=8)

        left_brand = tk.Frame(header, bg=PALETTE["teal"])
        left_brand.pack(side="left", padx=8, pady=9)
        tk.Label(left_brand, text="教学视频伴侣", bg=PALETTE["teal"], fg="#FFFFFF",
                 font=(FONT_FAMILY, 14, "bold")).pack(anchor="w")
        tk.Label(left_brand, text="离线报告 · AI 笔记",
                 bg=PALETTE["teal"], fg="#D4F0EC", font=(FONT_FAMILY, 9)).pack(anchor="w", pady=(1, 0))

        self.engine_badge = tk.Label(
            header, textvariable=self.engine_badge_text,
            bg="#06635B", fg="#E6FAF7", font=(FONT_FAMILY, 9, "bold"),
            padx=5, pady=5, wraplength=150,
        )
        self.engine_badge.pack(side="right", padx=4, pady=6)

        # 2. Mode Switcher Bar (Offline vs Online AI Prompt)
        self.nav_wrap = nav_wrap = tk.Frame(self.root, bg="#FFFFFF", highlightthickness=1, highlightbackground=PALETTE["border"])
        nav_wrap.pack(fill="x")
        nav_inner = tk.Frame(nav_wrap, bg="#FFFFFF")
        nav_inner.pack(fill="x", padx=18, pady=7)

        self.tab_offline_btn = tk.Button(
            nav_inner, text="离线记录与报告",
            relief="flat", bd=0, padx=12, pady=5, cursor="hand2",
            font=(FONT_FAMILY, 10, "bold"),
            command=lambda: self.switch_tab("offline"),
        )
        self.tab_offline_btn.pack(side="left", padx=(0, 8))

        self.tab_online_btn = tk.Button(
            nav_inner, text="AI 笔记提示词",
            relief="flat", bd=0, padx=12, pady=5, cursor="hand2",
            font=(FONT_FAMILY, 10, "bold"),
            command=lambda: self.switch_tab("online"),
        )
        self.tab_online_btn.pack(side="left")

        # 3. Main Content Container
        self.content = tk.Frame(self.root, bg=PALETTE["bg"])
        self.content.pack(fill="both", expand=True, padx=16, pady=9)

        self.content_canvas = tk.Canvas(self.content, bg=PALETTE["bg"], highlightthickness=0, yscrollincrement=20)
        self.content_scrollbar = ttk.Scrollbar(self.content, orient="vertical", command=self.content_canvas.yview)
        self.content_scrollbar.pack(side="right", fill="y")
        self.content_canvas.pack(side="left", fill="both", expand=True)
        self.content_canvas.configure(yscrollcommand=self.content_scrollbar.set)
        holder = tk.Frame(self.content_canvas, bg=PALETTE["bg"])
        self._content_item = self.content_canvas.create_window(0, 0, window=holder, anchor="nw")
        self.offline_view = tk.Frame(holder, bg=PALETTE["bg"])
        self.online_view = tk.Frame(holder, bg=PALETTE["bg"])

        self._flow_rows = []
        self._build_offline_tab(self.offline_view)
        self._build_online_tab(self.online_view)
        self._wrap_labels = []
        self._register_responsive(holder)
        holder.bind("<Configure>", self._update_scrollregion)
        self.content_canvas.bind("<Configure>", self._resize_content)
        self.prompt_text.bind("<MouseWheel>", self._scroll_content)
        self.root.bind("<MouseWheel>", self._scroll_content, add="+")
        self._build_mini_card()
        self.switch_tab("offline")

    def _register_responsive(self, parent):
        for widget in parent.winfo_children():
            if isinstance(widget, tk.Label) and int(widget.cget("wraplength")):
                self._wrap_labels.append(widget)
            self._register_responsive(widget)

    def _update_scrollregion(self, _event=None):
        self.content_canvas.configure(scrollregion=self.content_canvas.bbox(self._content_item))

    def _resize_content(self, event):
        self.content_canvas.itemconfigure(self._content_item, width=event.width)
        for label in self._wrap_labels:
            label.configure(wraplength=max(220, event.width - 68))
        for reserve, widgets, rows in self._flow_rows:
            available = max(1, event.width - reserve)
            row_index = used = 0
            placement = []
            for widget in widgets:
                width = widget.winfo_reqwidth() + 6
                if used and used + width > available:
                    row_index += 1
                    used = 0
                placement.append(rows[row_index])
                used += width
            if any(str(widget.pack_info()["in"]) != str(row) for widget, row in zip(widgets, placement)):
                for widget in widgets:
                    widget.pack_forget()
                for widget, row in zip(widgets, placement):
                    widget.pack(in_=row, side="left", padx=(0, 6), pady=2)
                    widget.lift()
                for row in rows:
                    row.pack_forget()
                for row in rows[:row_index + 1]:
                    row.pack(fill="x")
        self._update_scrollregion()

    def _flow(self, group, reserve=44):
        widgets = tuple(group.pack_slaves())
        rows = [tk.Frame(group, bg=group.cget("bg")) for _ in widgets]
        for row in rows:
            row.lower()
        for widget in widgets:
            widget.pack_forget()
        rows[0].pack(fill="x")
        for widget in widgets:
            widget.pack(in_=rows[0], side="left", padx=(0, 6), pady=2)
            widget.lift()
        self._flow_rows.append((reserve, widgets, rows))

    def _scroll_content(self, event):
        if self.is_mini_mode or not event.delta:
            return
        steps = max(1, abs(event.delta) // 120) * (-1 if event.delta > 0 else 1)
        if event.widget == self.prompt_text and self.prompt_text.yview() != (0.0, 1.0):
            self.prompt_text.yview_scroll(steps, "units")
            return "break"
        if self.content_canvas.yview() != (0.0, 1.0):
            self.content_canvas.yview_scroll(steps, "units")
            return "break"

    def _build_mini_card(self):
        self.mini_view = tk.Frame(self.root, bg=PALETTE["bg"], padx=8, pady=6)
        top = tk.Frame(self.mini_view, bg=PALETTE["bg"])
        top.pack(fill="x")
        FlatButton(top, "⊞ 展开", command=self.toggle_mini_mode, variant="soft", padx=6,
                   pady=3, font_size=9).pack(side="right")
        self.mini_badge = tk.Label(top, textvariable=self.engine_badge_text, bg=self.engine_badge.cget("bg"),
                                   fg=self.engine_badge.cget("fg"), font=(FONT_FAMILY, 9, "bold"), padx=5, wraplength=215)
        self.mini_badge.pack(side="left", fill="x", expand=True)
        metrics = tk.Frame(self.mini_view, bg=PALETTE["bg"])
        metrics.pack(fill="x", pady=4)
        for variable in (self.metric_frames, self.metric_clock):
            tk.Label(metrics, textvariable=variable, bg=PALETTE["bg"], font=(FONT_FAMILY, 9),
                     wraplength=152).pack(side="left", expand=True)
        actions = tk.Frame(self.mini_view, bg=PALETTE["bg"])
        actions.pack(fill="x")
        self.mini_start_btn = FlatButton(actions, "▶ 开始记录", command=self.start, variant="primary", padx=5, font_size=9)
        self.mini_finish_btn = FlatButton(actions, "■ 结束并生成 HTML", command=self.finish, variant="amber", padx=5, font_size=9)
        for button in (self.mini_start_btn, self.mini_finish_btn):
            button.pack(side="left", expand=True, fill="x", padx=2)
        extras = tk.Frame(self.mini_view, bg=PALETTE["bg"])
        extras.pack(fill="x", pady=(4, 0))
        self.mini_rate_box = ttk.Combobox(extras, values=MANUAL_RATE_OPTIONS, textvariable=self.rate, width=6,
                                         state="readonly", style="Modern.TCombobox")
        self.mini_rate_box.pack(side="left", padx=2)
        self.mini_rate_box.bind("<<ComboboxSelected>>", self._mini_rate_changed)
        self.mini_roi_btn = FlatButton(extras, "框选/重选", command=lambda: self.pick("roi"), variant="soft", padx=5, font_size=9)
        self.mini_report_btn = FlatButton(extras, "打开报告", command=self.report, variant="blue_soft", padx=5, font_size=9)
        for button in (self.mini_roi_btn, self.mini_report_btn):
            button.pack(side="left", expand=True, fill="x", padx=2)
        tk.Label(self.mini_view, textvariable=self.status, bg=PALETTE["bg"], fg=PALETTE["slate"],
                 font=(FONT_FAMILY, 8), wraplength=290, justify="left", anchor="nw", height=2).pack(fill="x", pady=(4, 0))
        self._set_finish_state("disabled")
        self._set_report_state("disabled")

    def _mini_rate_changed(self, _event=None):
        self.rate_group.refresh()
        self.on_rate_changed(self.rate.get())

    def _set_start_state(self, state):
        self.start_button.set_state(state)
        self.mini_start_btn.set_state(state)

    def _set_finish_state(self, state, retry=False):
        for button, default in ((self.finish_button, "■  结束并生成 HTML 报告"),
                                (self.mini_finish_btn, "■ 结束并生成 HTML")):
            button.configure(text="重试生成报告" if retry else default)
            button.set_state(state)

    def _set_report_state(self, state):
        self.report_button.set_state(state)
        self.mini_report_btn.set_state(state)

    def _reset_capture_controls(self):
        self._set_finish_state("disabled")
        self.mini_roi_btn.set_state("normal")
        self.mini_rate_box.configure(state="readonly")
        self.rate_group.set_enabled(True)

    def _set_badge(self, **colors):
        self.engine_badge.configure(**colors)
        self.mini_badge.configure(**colors)

    def _publish_card_rect(self, event=None):
        if event is not None and event.widget != self.root:
            return
        if self.is_mini_mode and self.root.winfo_ismapped():
            bounds = ctypes.wintypes.RECT()
            user32 = self.capture.user32
            handle = user32.GetAncestor(self.root.winfo_id(), 2)
            if user32.GetWindowRect(ctypes.wintypes.HWND(handle), ctypes.byref(bounds)):
                self._mini_screen_rect = (bounds.left, bounds.top, bounds.right, bounds.bottom)
                return
            self._mini_screen_rect = (-2**30, -2**30, 2**30, 2**30)
        else:
            self._mini_screen_rect = None

    def _position_mini_card(self):
        handle = (self.recording.settings.get("window") if self.recording else
                  self.windows.get(self.window_name.get()))
        try:
            bounds = self.capture._client_rect_screen(handle) if handle else None
        except (AttributeError, OSError, tk.TclError):
            bounds = None
        roi = None
        if bounds and self.roi and self.roi_window_size == (bounds[2] - bounds[0], bounds[3] - bounds[1]):
            left, top, right, bottom = self.roi
            roi = (left, top, right - left, bottom - top)
        self.root.update_idletasks()
        width = max(336, self.mini_view.winfo_reqwidth())
        height = max(184, self.mini_view.winfo_reqheight())
        screen = (self.root.winfo_screenwidth(), self.root.winfo_screenheight())
        x_pos, y_pos = choose_mini_card_position((width + 16, height + 40), screen,
                                                 bounds[:4] if bounds else None, roi)
        self.root.geometry(f"{width}x{height}+{x_pos}+{y_pos}")

    def toggle_mini_mode(self, force=None):
        mini = not self.is_mini_mode if force is None else bool(force)
        if mini == self.is_mini_mode:
            return
        self.is_mini_mode = mini
        self._publish_card_rect()
        if mini:
            self._full_geometry = self.root.geometry()
            self._full_zoomed = self.root.state() == "zoomed"
            if self._full_zoomed:
                self.root.state("normal")
            for widget in (self.header, self.nav_wrap, self.content):
                widget.pack_forget()
            self.mini_view.pack(fill="both", expand=True)
            self.root.minsize(300, 168)
            self.root.attributes("-topmost", True)
            self._position_mini_card()
        else:
            self.mini_view.pack_forget()
            self.header.pack(fill="x")
            self.nav_wrap.pack(fill="x")
            self.content.pack(fill="both", expand=True, padx=16, pady=9)
            self.root.attributes("-topmost", False)
            self.root.minsize(420, 320)
            self.root.geometry(self._full_geometry)
            if self._full_zoomed:
                self.root.state("zoomed")

    def switch_tab(self, tab_name):
        self.active_tab.set(tab_name)
        if tab_name == "offline":
            self.online_view.pack_forget()
            self.offline_view.pack(fill="both", expand=True)
            self.tab_offline_btn.configure(bg=PALETTE["teal"], fg="#FFFFFF",
                                           activebackground=PALETTE["teal_hover"], activeforeground="#FFFFFF")
            self.tab_online_btn.configure(bg=PALETTE["ghost"], fg=PALETTE["slate"],
                                          activebackground=PALETTE["ghost_hover"], activeforeground=PALETTE["ink"])
        else:
            self.offline_view.pack_forget()
            self.online_view.pack(fill="both", expand=True)
            self.tab_online_btn.configure(bg=PALETTE["amber"], fg="#FFFFFF",
                                          activebackground=PALETTE["amber_hover"], activeforeground="#FFFFFF")
            self.tab_offline_btn.configure(bg=PALETTE["ghost"], fg=PALETTE["slate"],
                                           activebackground=PALETTE["ghost_hover"], activeforeground=PALETTE["ink"])
            self._refresh_ai_prompt()
        self.content_canvas.yview_moveto(0.0)

    # -------------------------------------------------------------------------
    # TAB 1: Offline Capture & HTML Report
    # -------------------------------------------------------------------------
    def _build_offline_tab(self, parent):
        # Card 1: Capture Target & Settings
        c1, b1 = make_card(parent, "1. 采集窗口与课程设置", PALETTE["teal"], "纯本地离线 · 仅生成 HTML 关键帧报告")
        c1.pack(fill="x", pady=(0, 7))
        b1.columnconfigure(1, weight=1)

        # Row 0: Window dropdown + refresh
        tk.Label(b1, text="目标播放窗口", bg=PALETTE["card"], fg=PALETTE["slate"],
                 font=(FONT_FAMILY, 9)).grid(row=0, column=0, sticky="w", pady=3)
        self.window_box = ttk.Combobox(b1, textvariable=self.window_name, state="readonly", style="Modern.TCombobox")
        self.window_box.grid(row=0, column=1, sticky="ew", padx=10, pady=3)
        self.window_box.bind("<<ComboboxSelected>>", self.window_changed)
        FlatButton(b1, "刷新窗口", command=self.refresh_windows, variant="ghost", padx=11, pady=4, font_size=9).grid(
            row=0, column=2, sticky="e", pady=3)
        ModernCheck(b1, "显示全部桌面窗口", self.show_all_windows,
                    bg=PALETTE["card"], font_size=9).grid(row=1, column=0, columnspan=3, sticky="w", pady=(0, 2))

        # Row 2: Region pickers
        tk.Label(b1, text="画面裁剪区域", bg=PALETTE["card"], fg=PALETTE["slate"],
                 font=(FONT_FAMILY, 9)).grid(row=2, column=0, sticky="w", pady=3)
        roi_row = tk.Frame(b1, bg=PALETTE["card"])
        roi_row.grid(row=2, column=1, columnspan=2, sticky="ew", padx=(10, 0), pady=3)
        self.frame_button = FlatButton(roi_row, "框选 16:9 播放区域（必选）",
                                       command=lambda: self.pick("roi"), variant="soft", padx=11, pady=4, font_size=9)
        self.frame_button.pack(anchor="w")
        self.clock_button = FlatButton(roi_row, "框选计时区 OCR（可选）",
                                       command=lambda: self.pick("clock_roi"), variant="ghost", padx=10, pady=4, font_size=9)
        self.clock_button.pack(anchor="w")
        self.roi_badge = tk.Label(roi_row, text="未框选播放区", bg=PALETTE["amber_soft"], fg=PALETTE["amber"],
                                  font=(FONT_FAMILY, 9, "bold"), padx=8, pady=2)
        self.roi_badge.pack(anchor="w")

        # Row 3: Title & Mode segmented chips
        tk.Label(b1, text="课程标题（可选）", bg=PALETTE["card"], fg=PALETTE["slate"],
                 font=(FONT_FAMILY, 9)).grid(row=3, column=0, sticky="w", pady=3)
        title_mode = tk.Frame(b1, bg=PALETTE["card"])
        title_mode.grid(row=3, column=1, columnspan=2, sticky="ew", padx=(10, 0), pady=3)
        title_mode.columnconfigure(0, weight=1)
        ttk.Entry(title_mode, textvariable=self.title, style="Modern.TEntry").grid(row=0, column=0, sticky="ew", padx=(0, 10))
        self.mode_group = SegmentedGroup(title_mode, MODE_OPTIONS, self.mode_code)
        self.mode_group.grid(row=1, column=0, sticky="w", pady=(4, 0))
        self._flow(self.mode_group, reserve=160)

        # Rows 4–5: Output directory + WASAPI Audio checkbox
        tk.Label(b1, text="报告保存位置", bg=PALETTE["card"], fg=PALETTE["slate"],
                 font=(FONT_FAMILY, 9)).grid(row=4, column=0, sticky="w", pady=3)
        out_row = tk.Frame(b1, bg=PALETTE["card"])
        out_row.grid(row=4, column=1, columnspan=2, sticky="ew", padx=(10, 0), pady=3)
        out_row.columnconfigure(0, weight=1)
        ttk.Entry(out_row, textvariable=self.output_root, style="Modern.TEntry").grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self.out_pick_btn = FlatButton(out_row, "更改目录…", command=self.pick_output_root, variant="ghost",
                                       padx=10, pady=3, font_size=9)
        self.out_pick_btn.grid(row=0, column=1)

        audio_row = tk.Frame(b1, bg=PALETTE["card"])
        audio_row.grid(row=5, column=0, columnspan=3, sticky="ew", pady=(4, 0))
        ModernCheck(
            audio_row,
            text="录制系统音频（本地离线转写）",
            variable=self.audio_enabled, bg=PALETTE["card"], font_size=9,
        ).pack(side="left")

        self.adv_toggle_btn = tk.Button(
            audio_row, text="高级：外部服务 ▾", relief="flat", bd=0, cursor="hand2",
            bg=PALETTE["card"], fg=PALETTE["muted"], activeforeground=PALETTE["teal"],
            font=(FONT_FAMILY, 9), command=self._toggle_advanced,
        )
        self.adv_toggle_btn.pack(anchor="w")

        # Collapsible advanced external service bar (hidden by default)
        self.adv_frame = tk.Frame(b1, bg=PALETTE["ghost"], highlightthickness=1, highlightbackground=PALETTE["border"])
        ModernCheck(self.adv_frame, text="外接独立 watch_service.py", variable=self.use_external,
                    bg=PALETTE["ghost"], font_size=9).pack(side="left", padx=8, pady=4)
        tk.Label(self.adv_frame, text="地址", bg=PALETTE["ghost"], fg=PALETTE["slate"], font=(FONT_FAMILY, 9)).pack(side="left")
        ttk.Entry(self.adv_frame, textvariable=self.external_url, width=22, style="Modern.TEntry").pack(side="left", padx=4, pady=3)
        tk.Label(self.adv_frame, text="口令", bg=PALETTE["ghost"], fg=PALETTE["slate"], font=(FONT_FAMILY, 9)).pack(side="left")
        ttk.Entry(self.adv_frame, textvariable=self.external_token, width=22, show="*", style="Modern.TEntry").pack(side="left", padx=4, pady=3)
        self._flow(self.adv_frame)

        # Card 2: Speed / Seek Calibration & Recording Controls
        c2, b2 = make_card(parent, "2. 进度校时、倍速切换与录制控制", PALETTE["amber"],
                           "点开始立即录 · 支持分屏 · 切倍速免暂停")
        c2.pack(fill="x", pady=(0, 7))

        # Row A: Time input + Speed segmented chips
        cal_row = tk.Frame(b2, bg=PALETTE["card"])
        cal_row.pack(fill="x", pady=(1, 5))
        tk.Label(cal_row, text="播放器当前时间", bg=PALETTE["card"], fg=PALETTE["slate"],
                 font=(FONT_FAMILY, 9, "bold")).pack(side="left")
        self.pos_entry = ttk.Entry(cal_row, textvariable=self.position, width=12, style="Modern.TEntry")
        self.pos_entry.pack(side="left", padx=(8, 16))

        tk.Label(cal_row, text="当前播放倍速", bg=PALETTE["card"], fg=PALETTE["slate"],
                 font=(FONT_FAMILY, 9, "bold")).pack(side="left", padx=(0, 8))
        rate_opts = tuple((opt, opt) for opt in MANUAL_RATE_OPTIONS)
        self.rate_group = SegmentedGroup(b2, rate_opts, self.rate,
                                         on_change=self.on_rate_changed, accent=PALETTE["teal"])
        self.rate_group.pack(anchor="w", pady=(0, 5))
        self._flow(cal_row)
        self._flow(self.rate_group)

        # Guidance bar for speed & progress-bar dragging
        hint = tk.Frame(b2, bg=PALETTE["teal_soft"], highlightthickness=1, highlightbackground=PALETTE["teal_border"])
        hint.pack(fill="x", pady=(0, 7))
        tk.Label(
            hint,
            text="操作提示：点「开始记录」后立即走表采集，支持与播放器左右分屏（只要播放画面未被遮挡即可）。录制中直接点上方倍速即可即时切换；若已框选计时区，拖动进度条亮出时间条时会自动同步跳转，无需暂停。",
            bg=PALETTE["teal_soft"], fg=PALETTE["teal_hover"],
            font=(FONT_FAMILY, 9), anchor="w", justify="left", wraplength=820, padx=10, pady=4,
        ).pack(fill="x")

        # Action Buttons Row 1 (Primary lifecycle)
        btn_row1 = tk.Frame(b2, bg=PALETTE["card"])
        btn_row1.pack(fill="x", pady=(0, 5))
        self.start_button = FlatButton(btn_row1, "▶  开始记录", command=self.start, variant="primary", padx=16, pady=6, font_size=10)
        self.start_button.pack(side="left", padx=(0, 8))
        self.pause_button = FlatButton(btn_row1, "⏸  暂停", command=lambda: self.control("hold"), variant="ghost", padx=12, pady=6, font_size=9)
        self.pause_button.pack(side="left", padx=(0, 8))
        self.sync_button = FlatButton(btn_row1, "⟳  更新时间戳 / 继续", command=lambda: self.control("seek"), variant="soft", padx=12, pady=6, font_size=9)
        self.sync_button.pack(side="left", padx=(0, 8))
        self.finish_button = FlatButton(btn_row1, "■  结束并生成 HTML 报告", command=self.finish, variant="amber", padx=14, pady=6, font_size=10)
        self.finish_button.pack(side="right")
        self._flow(btn_row1)

        self.pause_button.set_state("disabled")
        self.sync_button.set_state("disabled")
        self.finish_button.set_state("disabled")

        # Action Buttons Row 2 (Outputs & Jump to Online AI Helper)
        btn_row2 = tk.Frame(b2, bg=PALETTE["card"])
        btn_row2.pack(fill="x")
        self.report_button = FlatButton(btn_row2, "🌐  打开 HTML 报告", command=self.report, variant="blue_soft", padx=12, pady=5, font_size=9)
        self.report_button.pack(side="left", padx=(0, 8))
        self.folder_button = FlatButton(btn_row2, "📂  打开报告文件夹", command=self.open_last_report_dir, variant="ghost", padx=11, pady=5, font_size=9)
        self.folder_button.pack(side="left", padx=(0, 8))
        self.auto_clock_button = FlatButton(btn_row2, "恢复自动校时", command=lambda: self.control("auto"), variant="ghost", padx=10, pady=5, font_size=9)
        self.auto_clock_button.pack(side="left")
        self.goto_ai_button = FlatButton(btn_row2, "✨  去复制 AI 笔记提示词 →", command=self.goto_ai_tab, variant="soft", padx=12, pady=5, font_size=9)
        self.goto_ai_button.pack(side="right")

        self.report_button.set_state("disabled")
        self.folder_button.set_state("disabled")
        self.auto_clock_button.set_state("disabled")
        self.manual_buttons = [self.pause_button, self.sync_button, self.auto_clock_button]
        self._flow(btn_row2)

        # Card 3: Live Telemetry & Subtitle Preview
        c3, b3 = make_card(parent, "3. 实时采集状态与字幕预览", PALETTE["blue"])
        c3.pack(fill="both", expand=True)

        kpi_row = tk.Frame(b3, bg=PALETTE["card"])
        kpi_row.pack(fill="x", pady=(0, 6))
        for idx, (lbl, var, col, bg) in enumerate([
            ("已采集画面 / 关键组", self.metric_frames, PALETTE["teal"], PALETTE["teal_soft"]),
            ("已录音频 / 识别字幕", self.metric_subtitles, PALETTE["blue"], PALETTE["blue_soft"]),
            ("实时时钟与状态", self.metric_clock, PALETTE["amber"], PALETTE["amber_soft"]),
        ]):
            box = tk.Frame(kpi_row, bg=bg, highlightthickness=1, highlightbackground=PALETTE["border"], padx=10, pady=4)
            box.pack(side="left", fill="x", expand=(idx == 2), padx=(0 if idx == 0 else 8, 0))
            tk.Label(box, text=lbl, bg=bg, fg=PALETTE["slate"], font=(FONT_FAMILY, 8)).pack(anchor="w")
            tk.Label(box, textvariable=var, bg=bg, fg=col, font=(FONT_FAMILY, 11 if idx < 2 else 10, "bold")).pack(anchor="w")
        self._flow(kpi_row)

        tk.Label(b3, textvariable=self.status, bg=PALETTE["card"], fg=PALETTE["ink"],
                 font=(FONT_FAMILY, 9, "bold"), anchor="w", justify="left", wraplength=820).pack(fill="x", pady=(1, 3))

        sub_box = tk.Frame(b3, bg=PALETTE["ghost"], highlightthickness=1, highlightbackground=PALETTE["divider"], padx=10, pady=4)
        sub_box.pack(fill="x")
        tk.Label(sub_box, text="最新字幕预览：", bg=PALETTE["ghost"], fg=PALETTE["muted"],
                 font=(FONT_FAMILY, 9, "bold")).pack(anchor="w")
        tk.Label(sub_box, textvariable=self.subtitle_preview, bg=PALETTE["ghost"], fg=PALETTE["slate"],
                 font=(FONT_FAMILY, 9), anchor="w", justify="left", wraplength=700).pack(fill="x")

    # -------------------------------------------------------------------------
    # TAB 2: Online AI Note Helper (Copyable Prompt Mode)
    # -------------------------------------------------------------------------
    def _build_online_tab(self, parent):
        # Safety / usage notice strip
        notice = tk.Frame(parent, bg=PALETTE["amber_soft"], highlightthickness=1, highlightbackground=PALETTE["amber_border"])
        notice.pack(fill="x", pady=(0, 7))
        tk.Label(
            notice,
            text="零配置在线 AI 笔记模式：本软件绝不自动上传任何本地文件。选好离线报告文件夹与笔记保存位置后，点击「一键复制完整提示词」，直接粘贴给 Codex / Claude / Antigravity / Cursor / Kimi / DeepSeek 等 AI 即可。",
            bg=PALETTE["amber_soft"], fg=PALETTE["amber_hover"],
            font=(FONT_FAMILY, 9), anchor="w", justify="left", wraplength=820, padx=10, pady=5,
        ).pack(fill="x")

        # Card 1: Report Folder & Destination Note Settings
        c1, b1 = make_card(parent, "1. 选择离线报告素材与笔记保存位置", PALETTE["amber"])
        c1.pack(fill="x", pady=(0, 7))
        b1.columnconfigure(1, weight=1)

        tk.Label(b1, text="报告素材文件夹", bg=PALETTE["card"], fg=PALETTE["slate"],
                 font=(FONT_FAMILY, 9)).grid(row=0, column=0, sticky="w", pady=3)
        rep_entry = ttk.Entry(b1, textvariable=self.ai_report_dir, style="Modern.TEntry")
        rep_entry.grid(row=0, column=1, sticky="ew", padx=10, pady=3)
        rep_entry.bind("<FocusOut>", lambda _e: self._refresh_ai_prompt())
        FlatButton(b1, "选择报告文件夹…", command=self.pick_ai_report_dir, variant="soft", padx=11, pady=4, font_size=9).grid(
            row=0, column=2, pady=3)

        self.ai_summary_label = tk.Label(
            b1, textvariable=self.ai_summary_text,
            bg=PALETTE["ghost"], fg=PALETTE["slate"],
            font=(FONT_FAMILY, 9), anchor="w", justify="left", wraplength=800, padx=10, pady=4,
        )
        self.ai_summary_label.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(2, 4))

        tk.Label(b1, text="笔记保存路径 (.md)", bg=PALETTE["card"], fg=PALETTE["slate"],
                 font=(FONT_FAMILY, 9)).grid(row=2, column=0, sticky="w", pady=3)
        note_entry = ttk.Entry(b1, textvariable=self.ai_note_path, style="Modern.TEntry")
        note_entry.grid(row=2, column=1, sticky="ew", padx=10, pady=3)
        note_entry.bind("<KeyRelease>", lambda _e: self._refresh_ai_prompt())
        FlatButton(b1, "选择保存位置…", command=self.pick_ai_note_path, variant="ghost", padx=11, pady=4, font_size=9).grid(
            row=2, column=2, pady=3)

        tk.Label(b1, text="笔记输出风格", bg=PALETTE["card"], fg=PALETTE["slate"],
                 font=(FONT_FAMILY, 9)).grid(row=3, column=0, sticky="w", pady=3)
        style_row = tk.Frame(b1, bg=PALETTE["card"])
        style_row.grid(row=3, column=1, columnspan=2, sticky="ew", padx=(10, 0), pady=3)
        self.ai_style_group = SegmentedGroup(style_row, PROMPT_STYLES, self.ai_style,
                                             on_change=lambda _v: self._refresh_ai_prompt(), accent=PALETTE["amber"])
        self.ai_style_group.pack(side="left")
        self._flow(self.ai_style_group, reserve=160)

        tk.Label(b1, text="补充要求（可选）", bg=PALETTE["card"], fg=PALETTE["slate"],
                 font=(FONT_FAMILY, 9)).grid(row=4, column=0, sticky="w", pady=3)
        extra_entry = ttk.Entry(b1, textvariable=self.ai_extra, style="Modern.TEntry")
        extra_entry.grid(row=4, column=1, columnspan=2, sticky="ew", padx=(10, 0), pady=3)
        extra_entry.bind("<KeyRelease>", lambda _e: self._refresh_ai_prompt())

        # Card 2: Copyable Prompt Preview + One-Click Actions
        c2, b2 = make_card(parent, "2. 自动生成的 AI 协作提示词（可直接复制发送）", PALETTE["teal"],
                           "包含打开哪个文件夹、读取哪些板书/字幕、笔记存到哪里")
        c2.pack(fill="both", expand=True)

        text_wrap = tk.Frame(b2, bg=PALETTE["border"], padx=1, pady=1)
        text_wrap.pack(fill="both", expand=True, pady=(0, 8))
        self.prompt_text = tk.Text(
            text_wrap, wrap="word", height=9,
            bg="#FAFDFC", fg=PALETTE["ink"], relief="flat", bd=0,
            font=(FONT_FAMILY, 9), padx=10, pady=6,
        )
        scroll = ttk.Scrollbar(text_wrap, orient="vertical", command=self.prompt_text.yview)
        self.prompt_text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.prompt_text.pack(side="left", fill="both", expand=True)

        ai_btns = tk.Frame(b2, bg=PALETTE["card"])
        ai_btns.pack(fill="x")
        self.copy_prompt_btn = FlatButton(ai_btns, "📋  一键复制完整提示词", command=self.copy_ai_prompt,
                                          variant="primary", padx=16, pady=6, font_size=10)
        self.copy_prompt_btn.pack(side="left", padx=(0, 8))
        FlatButton(ai_btns, "📂  打开报告文件夹", command=self.open_ai_report_dir,
                   variant="soft", padx=11, pady=6, font_size=9).pack(side="left", padx=(0, 8))
        FlatButton(ai_btns, "📁  打开笔记目录", command=self.open_ai_note_dir,
                   variant="ghost", padx=11, pady=6, font_size=9).pack(side="left", padx=(0, 8))
        FlatButton(ai_btns, "🌐  打开 HTML 报告", command=self.open_ai_report_html,
                   variant="blue_soft", padx=11, pady=6, font_size=9).pack(side="left")
        self._flow(ai_btns)
        tk.Label(ai_btns, textvariable=self.ai_copy_feedback, bg=PALETTE["card"], fg=PALETTE["green"],
                 font=(FONT_FAMILY, 9, "bold")).pack(side="right")

    # -------------------------------------------------------------------------
    # Embedded Offline Service Lifecycle
    # -------------------------------------------------------------------------
    def _boot_embedded_server(self):
        out_dir = Path(self.output_root.get().strip() or _default_output_root())
        self.engine_badge_text.set("● 正在启动本地离线引擎…")
        self.engine_badge.configure(bg="#06635B", fg="#E6FAF7")

        def worker():
            try:
                starter = _load_embedded_starter()
                info = starter(output_dir=out_dir)
            except Exception as error:
                self.events.put(("embedded-failed", str(error)))
            else:
                if self.closing:
                    try:
                        info["stop"]()
                    except Exception:
                        pass
                else:
                    self.events.put(("embedded-ready", info))

        threading.Thread(target=worker, daemon=True).start()

    def _restart_embedded_for_output(self, new_output):
        old = self.embedded
        self.embedded = None
        self.engine_badge_text.set("● 正在切换输出目录…")

        def worker():
            if old:
                try:
                    old["stop"]()
                except Exception:
                    pass
            try:
                starter = _load_embedded_starter()
                info = starter(output_dir=Path(new_output))
            except Exception as error:
                self.events.put(("embedded-failed", str(error)))
            else:
                if self.closing:
                    try:
                        info["stop"]()
                    except Exception:
                        pass
                else:
                    self.events.put(("embedded-ready", info))

        threading.Thread(target=worker, daemon=True).start()

    def _toggle_advanced(self):
        if self.adv_frame.winfo_ismapped():
            self.adv_frame.grid_forget()
            self.adv_toggle_btn.configure(text="高级：外部服务 ▾")
        else:
            self.adv_frame.grid(row=6, column=0, columnspan=3, sticky="ew", pady=(6, 0))
            self.adv_toggle_btn.configure(text="高级：外部服务 ▴")

    # -------------------------------------------------------------------------
    # Offline Capture Actions
    # -------------------------------------------------------------------------
    def window_changed(self, _event=None):
        self.roi = self.roi_window_size = self.roi_ref_image = self.clock_roi = None
        self.frame_button.configure(text="框选 16:9 播放区域（必选）")
        self.clock_button.configure(text="框选计时区 OCR（可选）")
        self.roi_badge.configure(text="未框选播放区", bg=PALETTE["amber_soft"], fg=PALETTE["amber"])

    def refresh_windows(self):
        root_handle = self.root.winfo_id()
        try:
            root_handle = self.capture.user32.GetAncestor(root_handle, 2) or root_handle
        except (AttributeError, OSError, tk.TclError):
            pass
        rows = self.capture.available(include_all=self.show_all_windows.get(), exclude_handles=(root_handle,))
        self.windows = {f"{title}  ({handle})": handle for handle, title in rows}
        self.window_keywords = {handle: self.capture.app_info(handle).get("keywords", ()) for handle, _ in rows}
        self.window_box.configure(values=tuple(self.windows))
        if self.window_name.get() not in self.windows:
            self.window_changed()
            self.window_name.set(next(iter(self.windows), ""))

    def pick_output_root(self):
        if self.recording:
            return
        chosen = filedialog.askdirectory(initialdir=self.output_root.get() or str(_default_output_root()),
                                         title="选择离线 HTML 报告保存目录")
        if chosen:
            self.output_root.set(chosen)
            if not self.use_external.get():
                self._restart_embedded_for_output(chosen)

    def pick(self, name):
        if self._picking_roi or self._picking_clock or (self.recording and name != "roi"):
            return
        active_recording = self.recording
        if active_recording and (self.finishing or active_recording.ending):
            return
        handle = (active_recording.settings["window"] if active_recording else
                  self.windows.get(self.window_name.get()))
        if not handle:
            self.status.set("请先打开 B 站或抖音桌面端（或勾选“显示全部桌面窗口”），再点「刷新窗口」。")
            return

        def show_preview():
            self._picking_clock = False
            if name == "clock_roi":
                self.clock_button.configure(text="✓ 已框选计时区" if self.clock_roi else "框选计时区 OCR（可选）")
                self.clock_button.set_state("normal")
            try:
                image = self.capture.image(handle, preview=True)
            except OSError:
                image = None
            finally:
                if not self.closing:
                    self.root.deiconify()
            if self.closing:
                self._picking_roi = False
                return
            if image is None:
                self._picking_roi = False
                self.status.set("无法截取所选窗口画面，请确认播放窗口未最小化后重试。")
                return

            original_size = image.size

            def keep(box):
                if self.recording is not active_recording or self.windows.get(self.window_name.get()) != handle:
                    return
                if active_recording and (self.finishing or active_recording.ending):
                    return
                setattr(self, name, box)
                if name == "roi":
                    self.roi_window_size = original_size
                    self.roi_ref_image = reference_image(crop(image, box).convert('RGB'))
                    width, height = original_size
                    self.frame_button.configure(text="✓ 已框选播放区域（点击重选）")
                    self.roi_badge.configure(text=f"✓ 已就绪 {width}×{height}",
                                             bg=PALETTE["green_soft"], fg=PALETTE["green"])
                    if active_recording:
                        active_recording.controls.put(("roi", box, original_size, self.roi_ref_image))
                        self.status.set(f"已更新播放区域（{width}×{height}），正在无错位续录。")
                    else:
                        self.status.set("播放区域已就绪！点击「开始记录」即可边看边录。")
                    if getattr(self, "is_mini_mode", False):
                        self._position_mini_card()
                else:
                    self.clock_button.configure(text="✓ 已框选计时区")
                    self.status.set("计时区已框选！拖动进度条亮出时间条时将自动同步跳转。")

            label = "拖动框选纯 16:9 视频播放画面" if name == "roi" else "只框选播放器当前时间，例如 01:23"
            picker = choose_box(self.root, image, label, keep)
            if name == "roi":
                def picker_closed(event):
                    if event.widget is picker:
                        self._picking_roi = False

                picker.bind("<Destroy>", picker_closed, add="+")

        if name == "clock_roi":
            self._picking_clock = True
            self.clock_button.set_state("disabled")

            def countdown(remaining):
                if self.closing or self.recording:
                    self._picking_clock = False
                    return
                if remaining > 0:
                    self.clock_button.configure(text=f"请悬停播放器 ({remaining}s)…")
                    self.status.set(f"请在 {remaining} 秒内把鼠标移到播放器画面上，让底部时间条亮起，倒计时结束自动截屏…")
                    self.root.after(1000, lambda: countdown(remaining - 1))
                else:
                    self.root.withdraw()
                    self.root.after(150, show_preview)

            countdown(3)
        else:
            self._picking_roi = True
            self.root.withdraw()
            self.root.after(380, show_preview)

    def on_rate_changed(self, value):
        if not self.recording or self.finishing or self.recording.ending:
            return
        try:
            rate = parse_rate(value)
        except ValueError as error:
            self.status.set(str(error))
            return
        self.recording.controls.put(("rate", 0, rate))
        self.engine_badge_text.set(f"● 录制中 · {value}")
        self._set_badge(bg=PALETTE["amber"], fg="#FFFFFF")
        self.status.set(f"已实时切换播放倍速为 {value}，分段无缝续录中。")

    def control(self, action):
        if not self.recording:
            return
        try:
            command = ((action, parse_position(self.position.get()), parse_rate(self.rate.get()))
                       if action in {"run", "seek"} else (action, 0))
        except ValueError as error:
            self.status.set(str(error))
            return
        self.recording.controls.put(command)
        if action in {"run", "seek"}:
            self.engine_badge_text.set(f"● 录制中 · {self.rate.get()}")
            self._set_badge(bg=PALETTE["amber"], fg="#FFFFFF")
            if action == "run":
                self.root.lower()
        elif action == "hold":
            self.engine_badge_text.set("● 已暂停 · 等待继续")
            self._set_badge(bg=PALETTE["blue"], fg="#FFFFFF")

    def start(self):
        if not self.roi or self.window_name.get() not in self.windows:
            self.status.set("请先选择目标播放窗口，并框选 16:9 视频播放区域。")
            return
        if self.use_external.get():
            token = self.external_token.get().strip()
            base_url = self.external_url.get().strip() or SERVICE
            if not token:
                self.status.set("已勾选外接外部服务，请填写配对口令。")
                return
            model_dir = None
        else:
            if not self.embedded:
                self.status.set("本地离线引擎仍在启动中，请稍候 1–2 秒后再点击「开始记录」。")
                return
            token = self.embedded["token"]
            base_url = self.embedded["url"]
            model_dir = self.embedded["model_dir"]
        try:
            position = parse_position(self.position.get())
            rate = parse_rate(self.rate.get())
        except ValueError as error:
            self.status.set(str(error))
            return
        settings = {
            "window": self.windows[self.window_name.get()],
            "roi": self.roi,
            "roi_window_size": self.roi_window_size,
            "roi_ref_image": self.roi_ref_image,
            "clock_roi": self.clock_roi,
            "audio": self.audio_enabled.get(),
            "position": position,
            "rate": rate,
            "auto_start": True,
            "start_delay": 0.3,
            "mode": self.mode_code.get(),
            "video_url": None,
            "title": self.title.get().strip(),
            "note_path": None,
            "model_dir": model_dir,
            "ocr_download_enabled": False,
            "media_app_keywords": self.window_keywords.get(self.windows[self.window_name.get()], ()),
            "mini_rect_provider": lambda: self._mini_screen_rect,
            "capture_source": "windows-desktop",
        }
        self.service = LocalService(token, base_url=base_url)
        self.recording = Recording(self.service, settings, self.events)
        self.session_id = self.result_url = None
        self.finishing = False
        self.close_after_finish = False
        self._live_frames = 0
        self._live_audio = 0
        self._keyframe_groups = 0
        self._subtitle_count = 0
        self.metric_frames.set("0 帧 · 留 0 组")
        self.metric_subtitles.set("0 段音频 · 0 条字幕")
        self.metric_clock.set("正在启动采集…")
        self.subtitle_preview.set("正在采集画面与系统音频…")

        self._set_start_state("disabled")
        self.out_pick_btn.set_state("disabled")
        self.mode_group.set_enabled(False)
        self._set_finish_state("normal")
        self._set_report_state("disabled")
        self.folder_button.set_state("disabled")
        for btn in self.manual_buttons:
            btn.set_state("normal")
        self.engine_badge_text.set(f"● 录制中 · {self.rate.get()}")
        self._set_badge(bg=PALETTE["amber"], fg="#FFFFFF")
        self.status.set("已开始实时录制（支持左右分屏，无需切回窗口）。可随时直接点击倍速切换。")
        self.recording.thread.start()

    def finish(self):
        if self.recording and not self.finishing:
            self.finishing = True
            self._set_finish_state("disabled", retry=self.recording.ending)
            self.metric_clock.set("正在生成报告…")
            self.mini_roi_btn.set_state("disabled")
            self.mini_rate_box.configure(state="disabled")
            self.rate_group.set_enabled(False)
            if self.recording.ending:
                self.pool.submit(self.recording.finish_upload)
            else:
                self.recording.stop.set()
            self.engine_badge_text.set("● 正在离线生成报告…")
            self._set_badge(bg=PALETTE["blue"], fg="#FFFFFF")
            self.status.set("正在保存记录并离线分析板书与语音，请稍候（生成完成前请勿强制结束程序）…")

    def report(self):
        if self.last_report_dir and (Path(self.last_report_dir) / "report.html").is_file():
            webbrowser.open((Path(self.last_report_dir) / "report.html").as_uri())
        elif self.result_url:
            webbrowser.open(self.result_url)

    def open_last_report_dir(self):
        if self.last_report_dir:
            _open_folder(self.last_report_dir)

    def goto_ai_tab(self):
        if self.last_report_dir and not self.ai_report_dir.get().strip():
            self.ai_report_dir.set(str(self.last_report_dir))
        self.switch_tab("online")

    # -------------------------------------------------------------------------
    # Online AI Prompt Helper Actions
    # -------------------------------------------------------------------------
    def pick_ai_report_dir(self):
        initial = self.ai_report_dir.get().strip() or self.output_root.get().strip() or str(_default_output_root())
        chosen = filedialog.askdirectory(initialdir=initial, title="选择已生成的课程报告文件夹（含 report.html 与 result.json）")
        if chosen:
            self.ai_report_dir.set(chosen)
            self._refresh_ai_prompt()

    def pick_ai_note_path(self):
        default_name = "课程笔记.md"
        info = inspect_report_dir(self.ai_report_dir.get().strip())
        if info.get("valid") and info.get("title"):
            safe = "".join(ch for ch in info["title"] if ch not in r'\/:*?"<>|').strip()
            if safe:
                default_name = f"{safe}_笔记.md"
        chosen = filedialog.asksaveasfilename(
            defaultextension=".md",
            initialfile=default_name,
            filetypes=[("Markdown 笔记", "*.md")],
            title="选择整理后笔记的保存位置",
        )
        if chosen:
            self.ai_note_path.set(chosen)
            self._refresh_ai_prompt()

    def _refresh_ai_prompt(self):
        folder = self.ai_report_dir.get().strip()
        info = inspect_report_dir(folder)
        self.prompt_text.configure(state="normal")
        self.prompt_text.delete("1.0", "end")
        if not info["valid"]:
            msg = info["error"] or "请选择一个包含 report.html 与 result.json 的报告文件夹。"
            self.ai_summary_text.set(f"提示：{msg}")
            self.ai_summary_label.configure(bg=PALETTE["amber_soft"], fg=PALETTE["amber"])
            self.prompt_text.insert("1.0", "请先在上方选择有效的离线报告文件夹（完成一次录制后会自动填入最新目录）。")
            self.copy_prompt_btn.set_state("disabled")
            return
        self.ai_summary_text.set(
            f"✓ 已校验报告「{info['title']}」 · {info['keyframe_count']} 组关键画面 · "
            f"{info['ink_count']} 张白底笔迹 · {info['formula_draft_count']} 条公式草稿 · "
            f"{info['subtitle_count']} 条字幕 · 观看：{info['watched_summary']}"
        )
        self.ai_summary_label.configure(bg=PALETTE["green_soft"], fg=PALETTE["green"])
        try:
            prompt = build_ai_note_prompt(
                folder,
                self.ai_note_path.get().strip(),
                style=self.ai_style.get(),
                extra_instruction=self.ai_extra.get().strip(),
            )
        except ValueError as error:
            self.ai_summary_text.set(f"参数提示：{error}")
            self.ai_summary_label.configure(bg=PALETTE["red_soft"], fg=PALETTE["red"])
            self.prompt_text.insert("1.0", str(error))
            self.copy_prompt_btn.set_state("disabled")
            return
        self.prompt_text.insert("1.0", prompt)
        self.copy_prompt_btn.set_state("normal")

    def copy_ai_prompt(self):
        content = self.prompt_text.get("1.0", "end").strip()
        if not content:
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(content)
        self.root.update()
        self.ai_copy_feedback.set("已复制到剪贴板 ✓ 请直接粘贴给 AI")
        self.root.after(3000, lambda: self.ai_copy_feedback.set(""))

    def open_ai_report_dir(self):
        folder = self.ai_report_dir.get().strip()
        if not folder or not _open_folder(folder):
            self.ai_copy_feedback.set("报告文件夹不存在")

    def open_ai_note_dir(self):
        note_path = self.ai_note_path.get().strip()
        if not note_path:
            self.ai_copy_feedback.set("请先选择笔记保存路径")
            return
        target = Path(note_path).parent
        if not _open_folder(target):
            self.ai_copy_feedback.set("目标目录尚未创建")

    def open_ai_report_html(self):
        info = inspect_report_dir(self.ai_report_dir.get().strip())
        if info["valid"] and info["report_html"]:
            webbrowser.open(Path(info["report_html"]).as_uri())

    # -------------------------------------------------------------------------
    # Polling, Display & Safe Shutdown
    # -------------------------------------------------------------------------
    @staticmethod
    def _call_service(service, session_id, events, operation="", body=None):
        path = f"/sessions/{session_id}" + (f"/{operation}" if operation else "")
        try:
            events.put(("result", service.request(path, body)))
        except Exception as error:
            events.put(("error", str(error)))

    def call(self, operation="", body=None):
        self._call_service(self.service, self.session_id, self.events, operation, body)

    def display(self, result):
        sid = result.get("id")
        if sid is not None:
            if sid in self._terminal_sessions:
                return
            if self.session_id is not None and sid != self.session_id:
                return
        elif self.session_id is None and not self.finishing:
            return
        status = result.get("status")
        received = result.get("capture_received") or {}
        if received:
            self._live_frames = max(self._live_frames, int(received.get("frame", 0)))
            self._live_audio = max(self._live_audio, int(received.get("audio", 0)))
        if result.get("keyframe_count") is not None:
            self._keyframe_groups = int(result["keyframe_count"])
            self._subtitle_count = int(result.get("subtitle_count", 0))
            self.metric_frames.set(f"{self._live_frames} 帧 · 留 {self._keyframe_groups} 组")
            self.metric_subtitles.set(f"{self._live_audio} 段音频 · {self._subtitle_count} 条字幕")
        preview = result.get("subtitle_preview")
        preview_txt = preview.get("text", "") if isinstance(preview, dict) else preview or ""
        if preview_txt:
            self.subtitle_preview.set(preview_txt)
        if result.get("output_dir"):
            self.last_report_dir = result["output_dir"]
        if result.get("report_url"):
            self.result_url = result["report_url"]
            self._set_report_state("normal")
            if self.last_report_dir:
                self.folder_button.set_state("normal")
        if status == "completed" and self.recording is None:
            completed_sid = sid or self.session_id
            if completed_sid is not None:
                self._terminal_sessions.add(completed_sid)
            self.finishing = False
            self.session_id = None
            self._set_start_state("normal")
            self.out_pick_btn.set_state("normal")
            self.mode_group.set_enabled(True)
            if self.embedded:
                self.engine_badge_text.set(f"● 离线引擎就绪 :{self.embedded['port']}")
                self._set_badge(bg="#06635B", fg="#E6FAF7")
            if self.last_report_dir and completed_sid not in self._autofilled_sessions:
                if completed_sid is not None:
                    self._autofilled_sessions.add(completed_sid)
                self.ai_report_dir.set(str(self.last_report_dir))
                self._refresh_ai_prompt()
            missing = result.get("capture_missing_count", 0)
            self.metric_clock.set("已完成")
            self.status.set(
                f"离线 HTML 报告已生成（列出了 {missing} 条未保存采集记录）。可点「打开 HTML 报告」或切到在线 AI 标签复制提示词。"
                if missing else
                "离线 HTML 报告已生成（零采集缺失）！可点「打开 HTML 报告」查看，或切到「在线功能」一键复制 AI 笔记提示词。"
            )
            if self.close_after_finish and not self.closing:
                self.root.after(50, self.close)
        elif status == "failed":
            failed_sid = sid or self.session_id
            if failed_sid is not None:
                self._terminal_sessions.add(failed_sid)
            self.finishing = False
            self.session_id = None
            self.close_after_finish = False
            self.status.set(result.get("error") or "报告生成失败。")
            self._set_start_state("normal")
            self.out_pick_btn.set_state("normal")
            self.mode_group.set_enabled(True)
            self.metric_clock.set("生成失败")
            if self.embedded:
                self.engine_badge_text.set(f"● 离线引擎就绪 :{self.embedded['port']}")
                self._set_badge(bg="#06635B", fg="#E6FAF7")
        elif status == "finishing":
            self.finishing = True
            self.metric_clock.set("离线分析中…")
            self.status.set("正在离线提取板书、白底笔迹与 Qwen3-ASR 语音转写，请耐心等待…")

    def update(self):
        while True:
            try:
                kind, value = self.events.get_nowait()
            except Empty:
                break
            if kind == "embedded-ready":
                self.embedded = value
                suffix = "（多开独立端口）" if value.get("port_fallback") else ""
                self.engine_badge_text.set(f"● 离线引擎就绪 :{value['port']}{suffix}")
                self._set_badge(bg="#06635B", fg="#E6FAF7")
            elif kind == "embedded-failed":
                self.engine_badge_text.set("● 内置引擎启动失败")
                self._set_badge(bg=PALETTE["red"], fg="#FFFFFF")
                self.status.set(f"内置离线引擎启动失败：{value}（可在高级选项切换外接服务）")
            elif kind == "started":
                self.session_id = value
            elif kind == "target-moved":
                if self.is_mini_mode:
                    self._position_mini_card()
            elif kind == "roi-tracked":
                self.roi, self.roi_window_size, _, _ = value
                self.roi_ref_image = None
                width, height = self.roi_window_size
                self.roi_badge.configure(text=f"✓ 已追踪 {width}×{height}")
                if self.is_mini_mode:
                    self._position_mini_card()
            elif kind == "status":
                if "窗口尺寸已变" in value:
                    label = "窗口尺寸变化 · 已暂停"
                elif "已自动追踪" in value:
                    label = "自动追踪成功"
                elif "被遮挡" in value:
                    label = "画面暂不可见 · 已暂停"
                elif "未检测到自动时钟" in value:
                    label = "待校准时间"
                else:
                    label = value if len(value) <= 14 else value[:13] + "…"
                self.metric_clock.set(label)
                self.status.set(value)
            elif kind == "telemetry":
                frames_n, audio_n, pos_txt, is_eff = value
                self._live_frames = max(self._live_frames, frames_n)
                self._live_audio = max(self._live_audio, audio_n)
                self.metric_frames.set(f"{self._live_frames} 帧 · 留 {self._keyframe_groups} 组")
                self.metric_subtitles.set(f"{self._live_audio} 段音频 · {self._subtitle_count} 条字幕")
                if is_eff:
                    self.metric_clock.set(f"采集中 {self.rate.get()} · {pos_txt}")
            elif kind == "error":
                self.status.set(value)
            elif kind == "finish-pending":
                self.finishing = False
                self._set_finish_state("normal", retry=True)
                self.metric_clock.set("等待重试生成")
                for btn in self.manual_buttons:
                    btn.set_state("disabled")
                self.status.set(f"采集已结束，恢复连接后可点击「重试生成报告」。{value}")
            elif kind in {"finished", "idle"}:
                self.recording = None
                self._reset_capture_controls()
                for btn in self.manual_buttons:
                    btn.set_state("disabled")
                if value:
                    self.display(value)
                else:
                    self.finishing = False
                    self.session_id = None
                    self._set_start_state("normal")
                    self.out_pick_btn.set_state("normal")
                    self.mode_group.set_enabled(True)
                    if self.embedded:
                        self.engine_badge_text.set(f"● 离线引擎就绪 :{self.embedded['port']}")
                        self._set_badge(bg="#06635B", fg="#E6FAF7")
            elif kind == "result":
                res_sid = value.get("id")
                if res_sid is not None and res_sid in self._terminal_sessions:
                    continue
                if self.recording and self.recording.ending and value.get("status") in {"finishing", "completed"}:
                    self.recording = None
                    self._reset_capture_controls()
                    for btn in self.manual_buttons:
                        btn.set_state("disabled")
                self.display(value)
        if not self.closing:
            if self._after_id is not None:
                try:
                    self.root.after_cancel(self._after_id)
                except tk.TclError:
                    pass
                self._after_id = None
            if self.session_id and (self.status_poll is None or self.status_poll.done()):
                self.status_poll = self.pool.submit(
                    self._call_service, self.service, self.session_id, self.events
                )
                self._after_id = self.root.after(1500, self.update)
            else:
                self._after_id = self.root.after(160, self.update)

    def close(self):
        if self.recording:
            if messagebox.askyesno("结束记录", "当前正在录制，是否先结束观看记录并生成报告？", parent=self.root):
                self.finish()
            return
        if self.finishing:
            self.close_after_finish = True
            self.status.set("离线报告仍在写盘与转写中，生成完成后软件将自动安全退出，请稍候…")
            messagebox.showinfo(
                "报告生成中",
                "离线报告正在完成板书分析、语音转写与写盘。\n为避免生成不完整的报告，窗口将在报告写完后自动安全退出。",
                parent=self.root,
            )
            return
        self.closing = True
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None
        embedded = self.embedded
        self.embedded = None
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()
        if embedded:
            stopper = threading.Thread(target=embedded["stop"], daemon=True)
            stopper.start()
            stopper.join(timeout=10.0)


def main():
    try:
        ctypes.WinDLL("user32").SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except (AttributeError, OSError):
        pass
    root = tk.Tk()
    Companion(root)
    root.mainloop()


if __name__ == "__main__":
    main()

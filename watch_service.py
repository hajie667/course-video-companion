"""Local service shared by the Bilibili extension and Windows capture companion."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime
from hashlib import sha256
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import math
import mimetypes
from pathlib import Path
import queue
import re
import secrets
import shutil
import socket
import sys
import threading
from urllib.parse import parse_qs, unquote, urlsplit

import cv2
import numpy as np

from capture_analysis import CaptureAnalysis, merge_intervals
from classroom import normalize_roi
from subtitle_pipeline import transcribe_audio
from watch_notes import generate_note, validate_note_path


ROOT = Path(__file__).resolve().parent
MODES = {"ppt", "animation", "classroom"}
MAX_TIME_MS = 24 * 60 * 60 * 1000
REPORT_MIME = {".html", ".json", ".csv", ".jpg", ".jpeg", ".png", ".srt"}
DELIVERY_KINDS = ("frame", "audio", "timeline", "subtitles")


def bundle_root():
    return Path(getattr(sys, "_MEIPASS", ROOT))


def runtime_root():
    return Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else ROOT


class DeliveryConflict(ValueError):
    pass


def capture_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", value):
        raise ValueError("采集编号格式错误。")
    return value


def delivery_row(identifier, kind, start=None, end=None, segment=0):
    if kind not in DELIVERY_KINDS:
        raise ValueError("采集类型无效。")
    if (start is None) != (end is None) or (start is not None and end < start):
        raise ValueError("采集时段无效。")
    return {"id": identifier, "kind": kind, "start_ms": start, "end_ms": end, "segment": segment}


def declared_missing(data):
    if not isinstance(data, dict):
        raise ValueError("结束记录格式错误。")
    items = data.get("missing", [])
    if not isinstance(items, list) or len(items) > 200_000:
        raise ValueError("缺失记录格式错误。")
    missing = {}
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("缺失记录格式错误。")
        identifier = capture_id(item["id"])
        start = None if item.get("start_ms") is None else bounded_int(item["start_ms"])
        end = None if item.get("end_ms") is None else bounded_int(item["end_ms"])
        row = delivery_row(identifier, item["kind"], start, end, bounded_int(item.get("segment", 0), 10**8))
        row["reason"] = str(item.get("reason") or "重试后仍未收到确认。")[:300]
        missing[identifier] = row
    return missing


def bounded_int(value, maximum=MAX_TIME_MS):
    if isinstance(value, bool):
        raise ValueError("时间参数格式错误。")
    if not isinstance(value, int) and not (isinstance(value, str) and value.isdigit()):
        raise ValueError("需要整数参数。")
    number = int(value)
    if not 0 <= number <= maximum:
        raise ValueError("时间或分段号超出范围。")
    return number


def track_cues(rows, language="", bvid=None, part=None):
    if not isinstance(rows, list) or len(rows) > 30_000:
        raise ValueError("字幕轨格式不正确。")
    cues = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        start, end = bounded_int(row.get("start_ms")), bounded_int(row.get("end_ms"))
        text = str(row.get("text") or "").strip()[:4000]
        if text and start < end:
            row_language = str(row.get("language") or language)[:35]
            cues[(start, end, text, row_language)] = {
                "start_ms": start, "end_ms": end, "text": text, "source": "bilibili",
                "confidence": None, "language": row_language, "bvid": bvid, "part": part,
            }
    return cues


def validate_metadata(data):
    if not isinstance(data, dict):
        raise ValueError("观看设置格式错误。")
    mode = data.get("mode")
    if mode not in MODES:
        raise ValueError("请选择 PPT、动画或课堂模式。")
    title = str(data.get("title") or "课程视频")[:300]
    note_path = data.get("note_path")
    if note_path:
        note_path = str(validate_note_path(note_path))
    source = data.get("video_url") or ""
    if source:
        parsed = urlsplit(source)
        if parsed.scheme != "https" or parsed.netloc not in {"www.bilibili.com", "bilibili.com"}:
            raise ValueError("视频地址应是 B 站视频页面。")
    roi = data.get("board_roi")
    if roi is not None:
        if not isinstance(roi, list) or len(roi) != 4:
            raise ValueError("板书区域须使用四个归一化坐标。")
        roi = normalize_roi(roi)
    bvid = str(data.get("bvid") or "")
    if bvid and not re.fullmatch(r"BV[A-Za-z0-9]{10}", bvid):
        raise ValueError("BV 号格式不正确。")
    cid = data.get("cid")
    if cid is not None and cid != "":
        cid = bounded_int(cid, maximum=10**17)
    return {
        "mode": mode, "title": title, "note_path": note_path, "video_url": source,
        "bvid": bvid or None, "cid": cid or None, "board_roi": roi,
        "duration_ms": bounded_int(data["duration_ms"]) if data.get("duration_ms") else None,
        "part": bounded_int(data["part"], 9999) if data.get("part") else None,
        "capture_source": str(data.get("capture_source") or "playback")[:40],
    }


class WatchSession:
    def __init__(self, service, metadata):
        self.service = service
        self.id = secrets.token_hex(16)
        self.report_key = secrets.token_urlsafe(24)
        self.metadata = metadata
        run = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output = service.output / f"{run}_{metadata['mode']}_{self.id[:8]}"
        self.config = deepcopy(service.config[metadata["mode"]])
        self.config["subtitles"]["enabled"] = True
        if metadata["board_roi"]:
            self.config["keyframes"]["board_roi"] = metadata["board_roi"]
        self.analysis = CaptureAnalysis(metadata, self.config, self.output, service.model_dir,
                                        self.log)
        self.lock = threading.RLock()
        self.queue = queue.Queue(maxsize=90)
        self.worker = threading.Thread(target=self.work, name=f"capture-{self.id[:8]}", daemon=True)
        self.status = "capturing"
        self.note_status = "ready" if metadata["note_path"] else "disabled"
        self.error = None
        self.note_error = None
        self.messages = deque(maxlen=4)
        self.intervals = []
        self.receipts = {}
        self.missing_delivery = {}
        self.received_delivery = dict.fromkeys(DELIVERY_KINDS, 0)
        self.platform_cues = {}
        self.audio = {}
        self.audio_drafts = {}
        self.audio_cues = []
        self.ocr_draft = []
        self.frame_count = 0
        self.result = None
        self.worker.start()

    def log(self, message):
        with self.lock:
            self.messages.append(str(message))

    def snapshot(self):
        with self.lock:
            current_ms = self.analysis.previous[0] if self.analysis.previous else 0
            live_cues = self.ocr_draft or list(self.platform_cues.values()) or self.audio_cues
            live_cue = next((row["text"] for row in reversed(live_cues)
                             if row["start_ms"] <= current_ms < row["end_ms"] + 800), None)
            return {
                "id": self.id, "status": self.status, "title": self.metadata["title"],
                "output_dir": str(self.output),
                "error": self.error, "note_status": self.note_status, "note_error": self.note_error,
                "note_path": self.metadata["note_path"], "sample_count": self.frame_count,
                "frames": self.frame_count, "subtitle_preview": live_cue,
                "subtitle_count": len(self.result["subtitles"]) if self.result else len(live_cues),
                "keyframe_count": (len(self.result["events"]) if self.result
                                   else len(self.analysis.candidates)),
                "subtitle_source": (self.result["ocr"].get("source") if self.result else
                                    "ocr" if self.ocr_draft else "bilibili" if self.platform_cues
                                    else "asr" if self.audio_cues else None),
                "report_url": (f"{self.service.url}/report/{self.id}/{self.report_key}/report.html"
                               if self.status == "completed" else None),
                "messages": list(self.messages),
                "capture_missing_count": len(self.missing_delivery),
                "capture_received": self.received_delivery.copy(),
            }

    def receive(self, row, fingerprint, accept):
        with self.lock:
            identifier = row["id"]
            prior = self.receipts.get(identifier)
            if prior:
                if prior != (fingerprint, row):
                    raise DeliveryConflict("同一采集编号不能用来发送不同数据。")
                return {"id": identifier, "state": "duplicate"}
            if self.status != "capturing":
                raise ValueError("这次观看记录已结束。")
            accept()
            self.receipts[identifier] = fingerprint, row
            self.received_delivery[row["kind"]] += 1
            return {"id": identifier, "state": "accepted"}

    def enqueue(self, kind, *payload):
        with self.lock:
            try:
                self.queue.put_nowait((kind, payload))
            except queue.Full as exc:
                raise OverflowError("本机处理队列已满。") from exc

    def delivery_report(self):
        rows = sorted(self.missing_delivery.values(), key=lambda item: (
            item["start_ms"] is None, item["start_ms"] or 0, item["kind"], item["id"]))
        expected = self.received_delivery.copy()
        for row in rows:
            expected[row["kind"]] += 1
        return {"received": self.received_delivery.copy(), "expected": expected, "missing": rows}

    def reject_processed(self, identifier, reason):
        with self.lock:
            _, row = self.receipts[identifier]
            self.missing_delivery[identifier] = {**row, "reason": reason}
            self.received_delivery[row["kind"]] -= 1

    def add_timeline(self, start, end, segment):
        if end <= start:
            raise ValueError("观看区间的终点必须大于起点。")
        self.intervals = merge_intervals([*self.intervals, (start, end)])

    def add_track(self, rows):
        self.platform_cues.update(rows)

    def finish(self, missing):
        with self.lock:
            if self.status != "capturing":
                return
            try:
                self.queue.put_nowait(("finish", ()))
            except queue.Full as exc:
                raise OverflowError("本机正在处理最后几张截图，请稍后结束。") from exc
            self.missing_delivery.update({key: row for key, row in missing.items() if key not in self.receipts})
            self.status = "finishing"

    def note(self):
        with self.lock:
            if self.service.embedded:
                raise ValueError("内置离线服务只生成报告。")
            if self.status != "completed" or not self.metadata["note_path"]:
                raise ValueError("请先完成报告，并在观看前填写笔记文件地址。")
            if self.note_status in {"queued", "running", "completed"}:
                return
            self.note_status, self.note_error = "queued", None
            self.service.note_pool.submit(self.write_note)

    def write_note(self):
        with self.lock:
            self.note_status = "running"
        try:
            generate_note(self.output, self.metadata["note_path"])
        except Exception as exc:
            with self.lock:
                self.note_status, self.note_error = "failed", str(exc)
        else:
            with self.lock:
                self.note_status = "completed"

    def work(self):
        try:
            while True:
                try:
                    kind, payload = self.queue.get(timeout=0.2 if self.service.embedded else None)
                except queue.Empty:
                    with self.lock:
                        if self.service.stopping.is_set() and self.status == "capturing":
                            self.status = "failed"
                            self.error = "服务已停止，观看记录未结束。"
                            return
                    continue
                if kind == "finish":
                    self.write_report()
                    return
                if kind == "frame":
                    identifier, time_ms, segment, data = payload
                    try:
                        picture = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
                    except cv2.error:
                        picture = None
                    if picture is None or not (1 <= picture.shape[0] <= 4320
                                               and 1 <= picture.shape[1] <= 7680):
                        self.reject_processed(identifier, "已收到截图，但无法解码。")
                        continue
                    self.analysis.observe(time_ms, picture, segment)
                    with self.lock:
                        self.frame_count = self.analysis.sample_count
                        if self.frame_count % 4 == 0:
                            self.ocr_draft = self.analysis.subtitle_snapshot()
                elif kind == "audio":
                    identifier, *audio = payload
                    try:
                        self.save_audio(*audio)
                    except OSError as exc:
                        self.reject_processed(identifier, f"已收到音频，但无法保存：{exc}")
        except Exception as exc:
            with self.lock:
                self.error, self.status = str(exc), "failed"

    def save_audio(self, start, end, segment, data, suffix, rate):
        key = start, end, segment
        directory = self.output / "audio"
        directory.mkdir(exist_ok=True)
        # Each confirmed capture item owns its file, including repeated visits at the same media time.
        path = directory / f"{segment}-{start}-{end}-{len(self.audio)}.{suffix}"
        path.write_bytes(data)
        key = (*key, len(self.audio))
        self.audio[key] = (path, rate)
        with self.lock:
            if end - start >= 4000:
                self.audio_drafts[key] = self.service.asr_pool.submit(self.draft_audio, key, path, rate)

    def draft_audio(self, key, path, rate):
        start, end, *_ = key
        try:
            cues = transcribe_audio(path, start, end, start,
                                    model_dir=self.service.model_dir, progress=self.log, media_rate=rate)
        except Exception as exc:
            self.log(f"观看中的语音转写暂不可用：{exc}")
            return None
        with self.lock:
            self.audio_cues.extend(cues)
            self.audio_cues.sort(key=lambda row: row["start_ms"])
        return cues

    def write_report(self):
        with self.lock:
            platform = sorted(self.platform_cues.values(), key=lambda row: row["start_ms"])
            intervals = self.intervals.copy()
            delivery = self.delivery_report()
        missing_intervals = [(row["start_ms"], row["end_ms"]) for row in delivery["missing"]
                             if row["kind"] == "timeline" and row["start_ms"] is not None]
        if missing_intervals or not intervals:
            intervals = merge_intervals([*intervals, *missing_intervals, *self.analysis.frame_intervals,
                                         *((a, b) for a, b, *_ in self.audio)])
        audio_sources, drafts, draft_intervals = [], [], []
        for key, (path, rate) in sorted(self.audio.items()):
            start, end, *_ = key
            audio_sources.append((path, start, end, start, rate))
            future = self.audio_drafts.get(key)
            cues = future.result() if future is not None else None
            if cues is not None:
                drafts.extend(cues)
                draft_intervals.append((start, end))
        result = self.analysis.finish(intervals=intervals, platform_cues=platform,
                                      audio_sources=audio_sources, asr_cues=drafts,
                                      asr_intervals=draft_intervals, capture_delivery=delivery)
        with self.lock:
            self.result, self.status = result, "completed"


class WatchServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def __init__(self, port, token, output, config, model_dir):
        super().__init__(("127.0.0.1", port), WatchHandler)
        self.token, self.output, self.config, self.model_dir = token, output, config, model_dir
        self.url = f"http://127.0.0.1:{self.server_port}"
        self.sessions = {}
        self.creation_receipts = {}
        self.sessions_lock = threading.Lock()
        self.embedded = False
        self.stopping = threading.Event()
        self.asr_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="draft-asr")
        self.note_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="course-note")

    def create_session(self, metadata, identifier=None):
        with self.sessions_lock:
            if self.stopping.is_set():
                raise OverflowError("本机服务正在关闭。")
            if self.embedded:
                metadata = {**metadata, "note_path": None}
            if identifier is not None and identifier in self.creation_receipts:
                session = self.creation_receipts[identifier]
                if session.metadata != metadata:
                    raise DeliveryConflict("同一观看编号不能用于不同的观看设置。")
                return session
            active = sum(s.status in {"capturing", "finishing"} for s in self.sessions.values())
            if active >= 4:
                raise OverflowError("同时进行的观看记录已满，请先结束一条。")
            session = WatchSession(self, metadata)
            self.sessions[session.id] = session
            if identifier is not None:
                self.creation_receipts[identifier] = session
            return session


def start_embedded_server(output_dir=None, model_dir=None, config_path=None, preferred_port=8765):
    output_dir = Path(output_dir if output_dir is not None else runtime_root() / "outputs/watch").resolve()
    model_dir = Path(model_dir if model_dir is not None else bundle_root() / ".models").resolve()
    config_path = Path(config_path if config_path is not None else bundle_root() / "configs/templates.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    for template in config.values():
        template["subtitles"]["bilibili_enabled"] = False
        template["subtitles"]["ocr_download_enabled"] = False
    output_dir.mkdir(parents=True, exist_ok=True)
    token = secrets.token_urlsafe(32)
    try:
        server = WatchServer(preferred_port, token, output_dir, config, model_dir)
    except OSError:
        if preferred_port == 0:
            raise
        server = WatchServer(0, token, output_dir, config, model_dir)
    server.embedded = True
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1},
                              name="embedded-watch", daemon=True)
    thread.start()
    stop_lock = threading.Lock()

    def stop():
        with stop_lock:
            if server.stopping.is_set():
                return
            with server.sessions_lock:
                server.stopping.set()
                sessions = list(server.sessions.values())
            server.shutdown()
            server.server_close()
            thread.join()
            for session in sessions:
                session.worker.join()
                if session.analysis.board_samples is not None:
                    session.analysis.board_samples.close()
                    session.analysis.board_samples = None
            server.asr_pool.shutdown(wait=True, cancel_futures=True)
            server.note_pool.shutdown(wait=True, cancel_futures=True)

    return {"server": server, "thread": thread, "token": token, "url": server.url,
            "port": server.server_port, "port_fallback": preferred_port not in (0, server.server_port),
            "output_dir": output_dir, "model_dir": model_dir, "stop": stop}


class WatchHandler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(20)

    def log_message(self, *_):
        return

    def _origin(self):
        value = self.headers.get("Origin", "")
        return value if re.fullmatch(r"chrome-extension://[a-p]{32}", value) else None

    def _headers(self):
        origin = self._origin()
        if origin:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")

    def _json(self, code, data):
        response = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self._headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)

    def _body(self, limit):
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 <= length <= limit:
            raise ValueError("数据体超过限制。")
        data = self.rfile.read(length)
        if len(data) != length:
            raise ValueError("没有接收到完整数据。")
        return data

    def _request_json(self, limit):
        return json.loads(self._body(limit) or b"{}")

    def _host_ok(self):
        return self.headers.get("Host") in {
            f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}",
        }

    def _authorize(self):
        return (self._host_ok() and (not self.headers.get("Origin") or self._origin())
                and hmac.compare_digest(self.headers.get("Authorization", "").encode("utf-8"),
                                        f"Bearer {self.server.token}".encode("utf-8")))

    def do_OPTIONS(self):
        if not self._host_ok() or not self._origin():
            self._json(HTTPStatus.FORBIDDEN, {"error": "仅本机浏览器扩展可访问。"})
            return
        self.send_response(HTTPStatus.NO_CONTENT)
        self._headers()
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "authorization, content-type, x-capture-id")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        self.end_headers()

    def do_GET(self):
        self.dispatch("GET")

    def do_POST(self):
        self.dispatch("POST")

    def dispatch(self, method):
        parsed = urlsplit(self.path)
        parts = parsed.path.strip("/").split("/")
        try:
            if method == "GET" and parts[0] == "report":
                self.report_file(parts[1:])
                return
            if not self._authorize():
                self._json(HTTPStatus.UNAUTHORIZED, {"error": "本机服务配对口令无效。"})
                return
            if parts in (["health"], ["healthz"]) and method == "GET":
                self._json(HTTPStatus.OK, {"status": "ready"})
                return
            if parts == ["sessions"] and method == "POST":
                raw = self.headers.get("X-Capture-Id")
                identifier = capture_id(raw) if raw is not None else None
                session = self.server.create_session(validate_metadata(self._request_json(8192)), identifier)
                self._json(HTTPStatus.CREATED, session.snapshot())
                return
            if len(parts) not in {2, 3} or parts[0] != "sessions":
                self._json(HTTPStatus.NOT_FOUND, {"error": "接口不存在。"})
                return
            session = self.server.sessions.get(parts[1])
            if session is None:
                self._json(HTTPStatus.NOT_FOUND, {"error": "找不到这次观看记录。"})
                return
            if len(parts) == 2 and method == "GET":
                self._json(HTTPStatus.OK, session.snapshot())
            elif len(parts) == 3 and method == "POST":
                self.session_action(session, parts[2], parse_qs(parsed.query))
            else:
                self._json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "接口操作不支持。"})
        except OverflowError as exc:
            self._json(HTTPStatus.TOO_MANY_REQUESTS, {"error": str(exc)})
        except DeliveryConflict as exc:
            self._json(HTTPStatus.CONFLICT, {"error": str(exc)})
        except (ValueError, TypeError, KeyError, OSError) as exc:
            if not isinstance(exc, (BrokenPipeError, ConnectionResetError)):
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    def session_action(self, session, operation, query):
        def number(name):
            return bounded_int(query[name][0])

        def segment():
            return bounded_int(query.get("segment", ["0"])[0], 10**8)

        raw_identifier = self.headers.get("X-Capture-Id")
        identifier = capture_id(raw_identifier) if raw_identifier is not None else secrets.token_hex(16)
        receipt = None
        if operation == "frames":
            if self.headers.get_content_type() != "image/jpeg":
                raise ValueError("画面必须使用 JPEG。")
            data = self._body(3_000_000)
            if not data.startswith(b"\xff\xd8"):
                raise ValueError("画面必须使用 JPEG。")
            time_ms, seq = number("time_ms"), segment()
            row = delivery_row(identifier, "frame", time_ms, time_ms, seq)
            receipt = session.receive(row, sha256(data).digest(),
                                      lambda: session.enqueue("frame", identifier, time_ms, seq, data))
        elif operation == "audio":
            kind = self.headers.get_content_type()
            data = self._body(8_000_000)
            start, end = number("start_ms"), number("end_ms")
            if not start < end <= start + 90000:
                raise ValueError("每段音频最多 90 秒，且须有起止时间。")
            rate = float(query.get("rate", ["1"])[0])
            if not math.isfinite(rate) or not 0.25 <= rate <= 5:
                raise ValueError("播放速率超出支持范围。")
            if kind in {"audio/wav", "audio/x-wav", "audio/wave"} and data[:4] == b"RIFF":
                suffix = "wav"
            elif kind == "audio/webm" and data[:4] == b"\x1a\x45\xdf\xa3":
                suffix = "webm"
            else:
                raise ValueError("该音频分段无法读取。")
            seq = segment()
            row = delivery_row(identifier, "audio", start, end, seq)
            fingerprint = sha256(data + f"{suffix}:{rate}".encode()).digest()
            receipt = session.receive(row, fingerprint,
                                      lambda: session.enqueue("audio", identifier, start, end, seq, data, suffix, rate))
        elif operation == "track":
            data = self._body(6_000_000)
            track = json.loads(data)
            rows = track_cues(track["cues"], track.get("language") or "", session.metadata["bvid"],
                              session.metadata["part"])
            start = min((row["start_ms"] for row in rows.values()), default=None)
            end = max((row["end_ms"] for row in rows.values()), default=None)
            row = delivery_row(identifier, "subtitles", start, end)
            receipt = session.receive(row, sha256(data).digest(), lambda: session.add_track(rows))
        elif operation == "timeline":
            data = self._request_json(4096)
            start, end = bounded_int(data["start_ms"]), bounded_int(data["end_ms"])
            seq = bounded_int(data.get("segment", 0), 10**8)
            row = delivery_row(identifier, "timeline", start, end, seq)
            receipt = session.receive(row, None, lambda: session.add_timeline(start, end, seq))
        elif operation == "finish":
            session.finish(declared_missing(self._request_json(32_000_000)))
        elif operation == "note":
            self._body(4096)
            session.note()
        else:
            self._json(HTTPStatus.NOT_FOUND, {"error": "接口不存在。"})
            return
        self._json(HTTPStatus.ACCEPTED, {"receipt": receipt} if receipt and raw_identifier else session.snapshot())

    def report_file(self, parts):
        session = self.server.sessions.get(parts[0]) if len(parts) >= 3 else None
        if (not self._host_ok() or not session or session.status != "completed"
                or not hmac.compare_digest(session.report_key.encode(), parts[1].encode())):
            self._json(HTTPStatus.NOT_FOUND, {"error": "找不到报告。"})
            return
        root = session.output.resolve()
        file = root.joinpath(*[unquote(part) for part in parts[2:]]).resolve()
        if (not file.is_relative_to(root) or file.suffix not in REPORT_MIME or not file.is_file()
                or not file.relative_to(root).parts[0] in {
                    "frames", "subtitle_debug", "report.html", "subtitle_observations.json",
                    "result.json", "scores.csv", "subtitles.srt", "subtitles.json",
                    "speech_transcript.json", "speech_transcript.srt", "subtitle_tracks.json"}):
            self._json(HTTPStatus.NOT_FOUND, {"error": "找不到报告文件。"})
            return
        self.send_response(HTTPStatus.OK)
        self._headers()
        mime = mimetypes.guess_type(file.name)[0] or "text/plain"
        self.send_header("Content-Type", mime + ("; charset=utf-8" if mime.startswith("text/") else ""))
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'")
        self.send_header("Content-Length", str(file.stat().st_size))
        self.end_headers()
        with file.open("rb") as contents:
            shutil.copyfileobj(contents, self.wfile)


def main():
    parser = argparse.ArgumentParser(description="课程视频观看助手的本机分析服务")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--output", type=Path, default=runtime_root() / "outputs" / "watch")
    parser.add_argument("--model-dir", type=Path, default=bundle_root() / ".models")
    parser.add_argument("--token-file", type=Path, default=runtime_root() / ".watch-token")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    if not args.token_file.exists():
        try:
            with args.token_file.open("x", encoding="ascii") as handle:
                handle.write(secrets.token_urlsafe(32))
        except FileExistsError:
            pass
    token = args.token_file.read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{32,100}", token):
        parser.error("配对口令文件格式错误。")
    config = json.loads((bundle_root() / "configs/templates.json").read_text(encoding="utf-8"))
    with WatchServer(args.port, token, args.output, config, args.model_dir) as service:
        print(f"本机服务已启动 {service.url}", flush=True)
        print(f"配对口令 {token}", flush=True)
        try:
            service.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()


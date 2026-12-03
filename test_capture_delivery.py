"""Fault-injection acceptance for the two clients and the real local service."""

from collections import Counter
import argparse
from datetime import datetime
import io
import json
from pathlib import Path
from queue import Queue
import socket
import subprocess
import sys
import threading
import time
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen
import wave

import cv2
import numpy as np

import watch_service
from watch_service import WatchHandler, WatchServer

sys.path.insert(0, str(Path(__file__).parent / "windows_companion"))
import watch_client

ROOT = Path(__file__).resolve().parent
TOKEN = "test-local-delivery-" + "0" * 24


class TestFailureHandler(WatchHandler):
    def dispatch(self, method):
        parsed = urlsplit(self.path)
        query = parse_qs(parsed.query)
        identifier = self.headers.get("X-Capture-Id")
        time_ms = int(query.get("time_ms", [-1])[0])
        seq = int(query.get("segment", [-1])[0])
        path = parsed.path
        if method != "POST" or not self._authorize():
            return super().dispatch(method)

        kind = path.rsplit("/", 1)[-1]
        key = path, identifier
        with self.server.test_lock:
            self.server.attempts[key] += 1
            attempt = self.server.attempts[key]

        fault = None
        if kind == "sessions" and identifier in {"browser-create", "windows-create"} and attempt == 1:
            fault = "response_lost"
        if kind == "frames":
            if time_ms == 0 and attempt == 1:
                fault = "503_once"
            elif time_ms == 1000 and seq == 0:
                fault = "every_response_lost"
            elif time_ms == 5500:
                fault = "503_permanent"
            elif time_ms == 1500 and attempt == 1:
                fault = "wrong_confirmation"
        if kind == "audio" and attempt == 1:
            fault = "response_lost"
        if kind == "finish" and attempt == 1:
            fault = "response_lost"
        try:
            if fault:
                with self.server.test_lock:
                    self.server.fault_log.append({"kind": kind, "id": identifier, "attempt": attempt,
                                                  "fault": fault, "time_ms": time_ms, "segment": seq})
            if fault and fault.startswith("503"):
                self._json(503, {"error": "测试用临时 503"})
                return
            self.test_fault = fault
            super().dispatch(method)
        finally:
            self.test_fault = None

    def _json(self, code, data):
        fault = getattr(self, "test_fault", None)
        if fault in {"response_lost", "every_response_lost"}:
            self.close_connection = True
            self.connection.shutdown(socket.SHUT_RDWR)
            return
        if fault == "wrong_confirmation" and data.get("receipt"):
            data = {"receipt": {"id": "wrong-id", "state": "accepted"}}
        super()._json(code, data)


class TestServer(WatchServer):
    def __init__(self, output, config):
        super().__init__(0, TOKEN, output, config, ROOT / ".models")
        self.RequestHandlerClass = TestFailureHandler
        self.test_lock = threading.Lock()
        self.attempts = Counter()
        self.fault_log = []


def wait_report(origin, session_id):
    client = watch_client.LocalService(TOKEN)
    for _ in range(180):
        status = client.request(f"/sessions/{session_id}")
        if status["status"] == "completed":
            report_url = status["report_url"]
            with urlopen(report_url, timeout=5) as response:
                assert "采集" in response.read().decode("utf8")
            with urlopen(report_url.rsplit("/", 1)[0] + "/result.json", timeout=5) as response:
                return status, json.load(response)
        if status["status"] == "failed":
            raise RuntimeError(status["error"])
        time.sleep(0.15)
    raise RuntimeError(f"报告未完成：{origin}/{session_id}")


def exercise_windows(jpeg):
    client = watch_client.LocalService(TOKEN)
    notifications = Queue()
    recording = watch_client.Recording(client, {}, notifications)
    recording.session_id = client.request("/sessions", {"mode": "ppt", "title": "Windows 伴侣回执验收",
                                           "capture_source": "round1-windows"}, capture_id="windows-create")["id"]
    uploader = threading.Thread(target=recording.upload_loop)
    uploader.start()
    for position, segment in [(0, 0), (500, 0), (1000, 0), (1500, 0), (5000, 1), (5500, 1), (1000, 2)]:
        recording.send(f"frames?time_ms={position}&segment={segment}", jpeg, "frame", position,
                       position, segment, "image/jpeg")
    for start, end, segment in [(0, 1800, 0), (5000, 5600, 1), (900, 1300, 2)]:
        recording.send("timeline", {"start_ms": start, "end_ms": end, "segment": segment}, "timeline",
                       start, end, segment)
    with io.BytesIO() as output:
        with wave.open(output, "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(16000)
            audio.writeframes(bytes(32_000))
        recording.send("audio?start_ms=0&end_ms=1000&segment=0", output.getvalue(), "audio", 0, 1000, 0, "audio/wav")
    recording.pending.put(None)
    uploader.join()
    assert sorted(item["start_ms"] for item in recording.missing) == [1000, 5500]
    recording.finish_upload()
    assert notifications.get(timeout=1)[0] == "finished"
    return recording.session_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New directory for test artifacts")
    args = parser.parse_args()
    run = args.output or ROOT / "outputs" / "round1" / "watch" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run = run.resolve()
    run.mkdir(parents=True)
    jpeg_path = run / "input.jpg"
    pixels = np.full((360, 640, 3), 65, dtype=np.uint8)
    cv2.rectangle(pixels, (95, 65), (540, 250), (160, 180, 230), 3)
    ok, encoded = cv2.imencode(".jpg", pixels)
    assert ok
    jpeg = encoded.tobytes()
    jpeg_path.write_bytes(jpeg)
    config = json.loads((ROOT / "configs" / "templates.json").read_text("utf8"))
    with TestServer(run, config) as service:
        control = threading.Thread(target=service.serve_forever, daemon=True)
        control.start()
        original_retries = watch_client.RETRY_DELAYS
        try:
            watch_client.RETRY_DELAYS = (0.03, 0.06, 0.1, 0.15)
            watch_client.SERVICE = service.url
            # Exercise real selection/report output without scheduling model downloads for silent test audio.
            with patch("subtitle_pipeline.transcribe_audio", return_value=[]), patch.object(
                watch_service, "transcribe_audio", return_value=[]
            ):
                browser = subprocess.run(["node", str(ROOT / "browser_extension" / "test_delivery.cjs"),
                                          service.url, TOKEN, str(jpeg_path)], check=True, text=True,
                                         capture_output=True, encoding="utf8", timeout=40)
                browser_data = json.loads(browser.stdout)
                windows_id = exercise_windows(jpeg)
                cases = {}
                for name, session_id, expected in (("browser", browser_data["id"], 9), ("windows", windows_id, 7)):
                    status, result = wait_report(service.url, session_id)
                    session = service.sessions[session_id]
                    delivery = result["capture_delivery"]
                    assert delivery["expected"]["frame"] == expected, delivery
                    assert delivery["received"]["frame"] == expected - 1, delivery
                    assert delivery["received"]["audio"] == 1, delivery
                    assert delivery["received"]["timeline"] == 3, delivery
                    assert status["sample_count"] == expected - 1
                    assert len(delivery["missing"]) == 1 and delivery["missing"][0]["start_ms"] == 5500
                    recorded_times = [(row["start_ms"], row["segment"]) for _, row in session.receipts.values()
                                      if row["kind"] == "frame"]
                    assert len(recorded_times) == expected - 1
                    assert any(time_ms == 1000 and seq > 0 for time_ms, seq in recorded_times)
                    assert not any(2000 < time_ms < 5000 for time_ms, _ in recorded_times)
                    assert all(item["kind"] != "timeline" for item in delivery["missing"])
                    cases[name] = {"delivery": delivery, "accepted_frame_times_and_segments": sorted(recorded_times),
                                   "watched_intervals": session.intervals, "report": str(session.output / "report.html")}

                assert len(service.sessions) == 2, "Repeated creation must retrieve the first session."
                assert any(row["fault"] == "every_response_lost" and row["attempt"] == 5 for row in service.fault_log)
                assert any(row["fault"] == "wrong_confirmation" for row in service.fault_log)
                browser_session = service.sessions[browser_data["id"]]
                assert all(row["language"] == "zh-CN" for row in browser_session.platform_cues.values())
                summary = {"cases": cases, "faults": service.fault_log, "method": {
                    "browser": "真实浏览器扩展发送代码 + Node 播放事件与画面替身",
                    "windows": "真实 Windows 伴侣发送循环 + 模拟采集队列",
                    "backend": "真实本机 HTTP 服务、选帧与 HTML/JSON 报告",
                }}
                (run / "acceptance.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), "utf8")
                print(run / "acceptance.json")
        finally:
            service.shutdown()
            service.asr_pool.shutdown(wait=True)
            service.note_pool.shutdown(wait=True)
            watch_client.RETRY_DELAYS = original_retries


if __name__ == "__main__":
    main()

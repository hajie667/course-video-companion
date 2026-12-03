import io
import json
from pathlib import Path
from queue import Queue
import socket
import os
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit
import wave

from PIL import Image

from test_loopback_audio import load_watch_client
import watch_service
from windows_companion.ai_prompt import PROMPT_STYLES, build_ai_note_prompt, inspect_report_dir
from windows_companion.windows_capture import LoopbackAudio


class EmbeddedServerTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.client = load_watch_client()

    def start(self, **kwargs):
        service = watch_service.start_embedded_server(**kwargs)
        self.addCleanup(service["stop"])
        self.assertTrue(service["thread"].daemon)
        return service, self.client.LocalService(service["token"], service["url"])

    def test_preferred_port_health_frozen_defaults_and_stop(self):
        bundle = self.root / "bundle"
        (bundle / "configs").mkdir(parents=True)
        (bundle / "configs/templates.json").write_bytes(
            (watch_service.ROOT / "configs/templates.json").read_bytes())
        exe = self.root / "install" / "Companion.exe"
        with socket.socket() as available:
            available.bind(("127.0.0.1", 0))
            port = available.getsockname()[1]
        with patch.multiple(sys, _MEIPASS=str(bundle), frozen=True, executable=str(exe), create=True):
            embedded, client = self.start(preferred_port=port)
        self.assertEqual(embedded["port"], port)
        self.assertEqual(embedded["model_dir"], bundle / ".models")
        self.assertEqual(embedded["output_dir"], exe.parent / "outputs/watch")
        self.assertEqual(client.request("/healthz"), {"status": "ready"})
        snapshot = client.request("/sessions", {"mode": "classroom"})
        self.assertEqual(Path(snapshot["output_dir"]).parent, embedded["output_dir"])
        session = embedded["server"].sessions[snapshot["id"]]
        self.assertFalse(session.config["subtitles"]["bilibili_enabled"])
        self.assertFalse(session.config["subtitles"]["ocr_download_enabled"])
        with self.assertRaisesRegex(self.client.DeliveryError, "只生成报告"):
            client.request(f"/sessions/{session.id}/note", {})
        embedded["stop"]()
        embedded["stop"]()
        self.assertFalse(embedded["thread"].is_alive())
        self.assertFalse(session.worker.is_alive())
        for name in ("asr_pool", "note_pool"):
            with self.assertRaises(RuntimeError):
                getattr(embedded["server"], name).submit(lambda: None)

    def test_occupied_port_falls_back_to_loopback_ephemeral_port(self):
        # Simulate both a legacy SO_REUSEADDR listener (like an older companion build on Windows)
        # and a live WatchServer holding the preferred port.
        with socket.socket() as occupied:
            occupied.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            occupied.bind(("127.0.0.1", 0))
            occupied.listen()
            port = occupied.getsockname()[1]
            embedded, client = self.start(preferred_port=port, output_dir=self.root)
            self.assertNotEqual(embedded["port"], port)
            self.assertTrue(embedded["port_fallback"])
            self.assertEqual(urlsplit(embedded["url"]).hostname, "127.0.0.1")
            self.assertEqual(client.request("/healthz")["status"], "ready")
            # A second embedded server requesting the first server's live port must also fall back cleanly.
            second, second_client = self.start(preferred_port=embedded["port"], output_dir=self.root)
            self.assertNotEqual(second["port"], embedded["port"])
            self.assertTrue(second["port_fallback"])
            self.assertEqual(second_client.request("/healthz")["status"], "ready")
            self.assertEqual(client.request("/healthz")["status"], "ready")

    def test_manual_seek_overlap_and_three_audio_rates_through_http(self):
        embedded, client = self.start(preferred_port=0, output_dir=self.root)
        snapshot = client.request("/sessions", {"mode": "ppt", "title": "拖拽回归"})
        recording = self.client.Recording(client, {"position": 0, "window": 7, "roi": (0, 0, 1, 1)}, Queue())
        recording.session_id = snapshot["id"]
        stream = SimpleNamespace(rate=8000, channels=1, read=Mock())
        stream.to_wav = lambda chunks: LoopbackAudio.to_wav(stream, chunks)
        recording.stream = stream
        clock = Mock(return_value=0.0)
        polls = []
        for offset, position, rate, duration, marker in ((0, 10000, 1.0, 12, 1),
                                                        (15, 80000, 1.5, 10, 2),
                                                        (28, 85000, 2.0, 10, 3)):
            polls.append((offset, ("run", position, rate), 99))
            polls.append((offset + 1, None, 99))
            polls.extend((offset + 1.5 + index * 0.5, None, marker if index else 99)
                         for index in range(2 * duration + 1))
            polls.append((offset + 1.75 + duration, ("hold", 0), 99))
        events = iter(polls)

        def next_poll(_delay):
            row = next(events, None)
            if row is None:
                return True
            now, command, marker = row
            clock.return_value = now
            if command:
                recording.controls.put(command)
            stream.read.return_value = bytes((marker, 0)) * 4000
            return False

        capture = Mock()
        capture.image.return_value = Image.new("RGB", (96, 54), "black")
        with patch.object(self.client, "WindowCapture", return_value=capture), \
                patch.object(self.client, "time", SimpleNamespace(monotonic=clock)), \
                patch.object(recording.stop, "wait", side_effect=next_poll):
            recording.watch(None, None)
        recording.flush()
        recording.pending.put(None)
        with patch("watch_service.transcribe_audio", return_value=[]) as transcribe, \
                patch("subtitle_pipeline.transcribe_audio", return_value=[]) as fallback, \
                patch("subtitle_pipeline._easyocr_reader", return_value=Mock(readtext=Mock(return_value=[]))), \
                patch.object(client, "request", wraps=client.request) as requests:
            recording.upload_loop()
            recording.finish_upload()
            session = embedded["server"].sessions[recording.session_id]
            session.worker.join(timeout=15)
            self.assertFalse(session.worker.is_alive())
        self.assertEqual(session.status, "completed", session.error)
        self.assertEqual(recording.missing, [])
        result = json.loads((Path(snapshot["output_dir"]) / "result.json").read_text(encoding="utf-8"))
        self.assertEqual(result["watched_intervals_ms"], [[10000, 22000], [80000, 105000]])
        self.assertEqual(result["capture_delivery"]["missing"], [])
        self.assertGreater(result["capture_delivery"]["received"]["frame"], 0)
        self.assertEqual(result["capture_delivery"]["received"], result["capture_delivery"]["expected"])
        self.assertTrue(inspect_report_dir(snapshot["output_dir"])["valid"])
        self.assertEqual({call.kwargs["media_rate"] for call in [*transcribe.call_args_list, *fallback.call_args_list]},
                         {1.0, 1.5, 2.0})
        audio = [(parse_qs(urlsplit(call.args[0]).query), call.args[1])
                 for call in requests.call_args_list if urlsplit(call.args[0]).path.endswith("/audio")]
        groups = {}
        upload_order = []
        for query, payload in audio:
            segment = int(query["segment"][0])
            rate = float(query["rate"][0])
            begin, end = (int(query[key][0]) for key in ("start_ms", "end_ms"))
            upload_order.append(segment)
            groups.setdefault(segment, []).append((rate, begin, end))
            with wave.open(io.BytesIO(payload), "rb") as wav:
                frames = wav.getnframes()
                self.assertEqual(frames, round((end - begin) * wav.getframerate() / (1000 * rate)))
                self.assertEqual(wav.readframes(frames), bytes(({1.0: 1, 1.5: 2, 2.0: 3}[rate], 0)) * frames)
        self.assertEqual(upload_order, sorted(upload_order))
        self.assertEqual([(group[0][:2], group[-1][2]) for group in groups.values()],
                         [((1.0, 10000), 22000), ((1.5, 80000), 95000), ((2.0, 85000), 105000)])


class AIPromptTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        (self.root / "frames").mkdir()
        for name in ("subtitles.srt", "speech_transcript.srt", "report.html"):
            (self.root / name).touch()
        (self.root / "result.json").write_text(json.dumps({
            "title": "正交分解", "template": "classroom", "watched_intervals_ms": [[10000, 22000]],
            "events": [{"board_image": "frames/K0000-board.jpg", "board_content": {
                "ink_image": "frames/K0000-ink.png", "formulas": [{"latex": "x=0"}]}}],
            "subtitles": [{}], "speech_transcript": [{}, {}], "capture_delivery": {"missing": [{}]},
        }, ensure_ascii=False), encoding="utf-8")

    def test_inspection_counts_and_invalid_reports(self):
        summary = inspect_report_dir(self.root)
        self.assertTrue(summary["valid"], summary["error"])
        self.assertEqual(summary, dict(valid=True, error=None, report_dir=str(self.root),
                                      report_html=str(self.root / "report.html"), title="正交分解", mode="classroom",
                                      keyframe_count=1, board_count=1, ink_count=1, formula_draft_count=1,
                                      subtitle_count=1, speech_count=2, missing_count=1,
                                      watched_summary="1 段：00:00:10–00:00:22"))
        with (self.root / "result.json").open("w", encoding="utf-8") as result:
            result.write("{")
        self.assertFalse(inspect_report_dir(self.root)["valid"])
        (self.root / "speech_transcript.srt").unlink()
        self.assertIn("speech_transcript.srt", inspect_report_dir(self.root)["error"])
        self.assertFalse(inspect_report_dir("")["valid"])

    def test_all_three_styles_preserve_paths_and_evidence_rules(self):
        note = self.root / "笔记.md"
        for style, label in PROMPT_STYLES:
            with self.subTest(style=style):
                prompt = build_ai_note_prompt(self.root, note, style, "保留定义出处")
                for text in (str(self.root), str(note), str(self.root / "笔记_assets"), label, "result.json",
                             "subtitles.srt", "speech_transcript.srt", "*-ink.png", "*-recovered.png",
                             "*-board.jpg", "待核", "灰底", "时间戳", "保留定义出处"):
                    self.assertIn(text, prompt)
        self.assertIn("请先填写笔记文件的绝对路径", build_ai_note_prompt(self.root, None))
        with self.assertRaises(ValueError):
            build_ai_note_prompt(self.root, note, "invalid")


class CompanionLifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import tkinter as tk
        cls._tk_root = tk.Tk()
        cls._tk_root.withdraw()

    @classmethod
    def tearDownClass(cls):
        import gc
        import tkinter as tk
        try:
            if cls._tk_root.winfo_exists():
                cls._tk_root.destroy()
        except tk.TclError:
            pass
        cls._tk_root = None
        gc.collect()

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.client = load_watch_client()

    def tearDown(self):
        import gc
        gc.collect()

    def _new_window(self):
        import tkinter as tk
        win = tk.Toplevel(self._tk_root)
        win.withdraw()
        return win

    def _layout_app(self):
        window = self._new_window()
        self.addCleanup(window.destroy)
        with patch.object(self.client.Companion, "_boot_embedded_server"):
            app = self.client.Companion(window)
        self.addCleanup(app.pool.shutdown, wait=True, cancel_futures=True)
        self.addCleanup(lambda: window.after_cancel(app._after_id) if app._after_id else None)
        window.deiconify()
        window.update()
        return app

    def test_scrollbar_and_settings_grid(self):
        app = self._layout_app()
        app._toggle_advanced()
        settings = app.window_box.master
        for row, count in enumerate((3, 1, 2, 2, 2, 1, 1)):
            self.assertEqual(len(settings.grid_slaves(row=row)), count)
        self.assertEqual(app.root.minsize(), (420, 320))
        self.assertEqual(str(app.content_scrollbar.cget("orient")), "vertical")
        app.root.geometry("420x320")
        app.root.update()
        self.assertLess(app.content_canvas.yview()[1], 1)
        app._scroll_content(SimpleNamespace(widget=app.content_canvas, delta=-120))
        self.assertGreater(app.content_canvas.yview()[0], 0)
        app.switch_tab("online")
        self.assertEqual(app.content_canvas.yview()[0], 0)

    def test_narrow_layout_wraps_text_and_buttons(self):
        app = self._layout_app()
        app.root.geometry("420x320")
        app.root.update()
        narrow = int(app.ai_summary_label.cget("wraplength"))
        self.assertLess(narrow, 400)
        flow = next(widgets for _, widgets, _ in app._flow_rows if app.finish_button in widgets)
        self.assertGreater(len({str(widget.pack_info()["in"]) for widget in flow}), 1)
        # Ensure narrow multi-row wrapping never lets any row frame occlude flow widgets
        for _reserve, widgets, rows in app._flow_rows:
            stack = list(widgets[0].master.winfo_children())
            self.assertLess(max(stack.index(row) for row in rows), min(stack.index(widget) for widget in widgets))
        app.root.geometry("920x740")
        app.root.update()
        self.assertGreater(int(app.ai_summary_label.cget("wraplength")), narrow)
        # Ensure flow row frames never occlude their child widgets in Tk stacking order
        for _reserve, widgets, rows in app._flow_rows:
            stack = list(widgets[0].master.winfo_children())
            row_top = max(stack.index(row) for row in rows)
            widget_bottom = min(stack.index(widget) for widget in widgets)
            self.assertLess(row_top, widget_bottom)
        # Verify mode & rate buttons remain interactive via invoke
        app.mode_group.buttons["ppt"].invoke()
        self.assertEqual(app.mode_code.get(), "ppt")
        app.mode_group.buttons["animation"].invoke()
        self.assertEqual(app.mode_code.get(), "animation")

    def test_mini_card_position_avoids_target_or_precise_roi(self):
        place = self.client.choose_mini_card_position
        size, screen = (336, 184), (1200, 800)
        for rect, roi, avoid, expected_overlap in (
            ((200, 155, 820, 640), None, (200, 155, 820, 640), 0),
            ((0, 10, 770, 800), None, (0, 10, 770, 800), 0),
            ((430, 10, 1200, 800), None, (430, 10, 1200, 800), 0),
            ((0, 0, 1200, 800), (0.05, 0.1, 0.55, 0.8), (60, 80, 720, 720), 0),
            ((0, 0, 1200, 800), None, (0, 0, 1200, 800), 336 * 184),
        ):
            with self.subTest(rect=rect, roi=roi):
                x_pos, y_pos = place(size, screen, rect, roi)
                self.assertTrue(12 <= x_pos <= 852 and 12 <= y_pos <= 568)
                left, top, right, bottom = avoid
                overlap = max(0, min(x_pos + 336, right) - max(x_pos, left)) * max(0, min(y_pos + 184, bottom) - max(y_pos, top))
                self.assertEqual(overlap, expected_overlap)

    def test_mini_toggle_keeps_recording_and_syncs_lifecycle(self):
        app = self._layout_app()
        geometry = app.root.geometry()
        app.recording = recording = Mock(settings={}, ending=False)
        app._set_start_state("disabled")
        app._set_finish_state("normal")
        app.toggle_mini_mode()
        app.root.update_idletasks()
        self.assertTrue(app.is_mini_mode)
        self.assertTrue(app.root.attributes("-topmost"))
        self.assertIs(app.recording, recording)
        app.finish()
        recording.stop.set.assert_called_once()
        app.events.put(("finish-pending", "模拟断开"))
        app.update()
        self.assertEqual(app.mini_finish_btn.cget("text"), "重试生成报告")
        self.assertEqual(app.finish_button.cget("text"), "重试生成报告")
        app.toggle_mini_mode(False)
        app.root.update_idletasks()
        self.assertFalse(app.is_mini_mode)
        self.assertFalse(app.root.attributes("-topmost"))
        self.assertEqual(app.root.geometry(), geometry)
        app.events.put(("finished", {"status": "completed", "report_url": "http://localhost/report"}))
        app.finishing = True
        app.update()
        for full, mini, state in ((app.start_button, app.mini_start_btn, "normal"),
                                  (app.finish_button, app.mini_finish_btn, "disabled"),
                                  (app.report_button, app.mini_report_btn, "normal")):
            self.assertEqual(str(full.cget("state")), state)
            self.assertEqual(str(mini.cget("state")), state)

    def _make_report_dir(self, name, title):
        folder = self.root / name
        (folder / "frames").mkdir(parents=True)
        for fname in ("subtitles.srt", "speech_transcript.srt", "report.html"):
            (folder / fname).write_text(f"<html>{title}</html>", encoding="utf-8")
        (folder / "result.json").write_text(json.dumps({
            "title": title, "template": "classroom", "watched_intervals_ms": [[0, 5000]],
            "events": [], "subtitles": [], "speech_transcript": [], "capture_delivery": {"missing": []},
        }, ensure_ascii=False), encoding="utf-8")
        return folder

    def test_close_deferred_while_finishing_until_report_complete(self):
        import time as _time
        import tkinter as tk

        report_a = self._make_report_dir("report_slow", "慢速写盘测试")
        stop_called = []
        tk_win = self._new_window()
        app = None
        try:
            with patch.object(self.client.Companion, "_boot_embedded_server", lambda _s: None):
                app = self.client.Companion(tk_win)
            app.embedded = {"port": 8765, "url": "http://127.0.0.1:8765", "token": "t",
                            "stop": lambda: stop_called.append(_time.monotonic())}
            app.session_id = "sess-slow"
            app.display({"id": "sess-slow", "status": "finishing", "output_dir": str(report_a)})
            self.assertTrue(app.finishing)

            with patch.object(self.client.messagebox, "showinfo") as info_box:
                app.close()
            self.assertTrue(info_box.called)
            self.assertFalse(app.closing)
            self.assertTrue(app.close_after_finish)
            self.assertEqual(stop_called, [])
            self.assertTrue(tk_win.winfo_exists())

            # Simulate report finishing after >2s (exceeding any short shutdown timeout)
            _time.sleep(2.1)
            (report_a / "report.html").write_text("<html>COMPLETE</html>", encoding="utf-8")
            app.display({"id": "sess-slow", "status": "completed", "output_dir": str(report_a),
                         "report_url": (report_a / "report.html").as_uri()})
            self.assertFalse(app.finishing)
            self.assertIsNone(app.session_id)
            deadline = _time.monotonic() + 2.0
            while _time.monotonic() < deadline and not app.closing:
                self._tk_root.update()
                _time.sleep(0.02)
            self.assertTrue(app.closing)
            self.assertEqual(len(stop_called), 1)
            self.assertEqual((report_a / "report.html").read_text(encoding="utf-8"), "<html>COMPLETE</html>")
            self.assertTrue(inspect_report_dir(report_a)["valid"])
        finally:
            if app is not None:
                app.pool.shutdown(wait=True, cancel_futures=True)
            try:
                if tk_win.winfo_exists():
                    tk_win.destroy()
            except tk.TclError:
                pass

    def test_completed_session_stops_polling_and_preserves_manual_history_selection(self):
        import tkinter as tk

        report_a = self._make_report_dir("report_a", "课程A")
        report_b = self._make_report_dir("report_b", "历史课程B")
        tk_win = self._new_window()
        app = None
        try:
            with patch.object(self.client.Companion, "_boot_embedded_server", lambda _s: None):
                app = self.client.Companion(tk_win)
            app.session_id = "sess-a"
            app.display({"id": "sess-a", "status": "completed", "output_dir": str(report_a),
                         "report_url": (report_a / "report.html").as_uri()})
            self.assertIsNone(app.session_id)
            self.assertEqual(app.ai_report_dir.get(), str(report_a))

            # User switches to online tab and manually picks historical report B
            app.switch_tab("online")
            app.ai_report_dir.set(str(report_b))
            app._refresh_ai_prompt()
            self._tk_root.update()
            self.assertEqual(app.ai_report_dir.get(), str(report_b))
            self.assertIn(str(report_b), app.prompt_text.get("1.0", "end"))

            # Verify no new polls are scheduled and even a stale in-flight completed event for sess-a cannot overwrite B
            with patch.object(app.pool, "submit") as submit_mock:
                app.events.put(("result", {"id": "sess-a", "status": "completed", "output_dir": str(report_a)}))
                app.update()
                app.update()
                submit_mock.assert_not_called()

            self.assertEqual(app.ai_report_dir.get(), str(report_b))
            self.assertIn(str(report_b), app.prompt_text.get("1.0", "end"))
            app.copy_ai_prompt()
            self.assertIn(str(report_b), self._tk_root.clipboard_get())
            app.close()
        finally:
            if app is not None:
                app.pool.shutdown(wait=True, cancel_futures=True)
            try:
                if tk_win.winfo_exists():
                    tk_win.destroy()
            except tk.TclError:
                pass

    def test_stale_finishing_after_completed_cannot_revert_terminal_state(self):
        import tkinter as tk

        report_a = self._make_report_dir("report_a2", "课程A2")
        report_b = self._make_report_dir("report_b2", "历史课程B2")
        tk_win = self._new_window()
        app = None
        try:
            with patch.object(self.client.Companion, "_boot_embedded_server", lambda _s: None):
                app = self.client.Companion(tk_win)
            app.session_id = "sess-a2"
            app.display({"id": "sess-a2", "status": "completed", "output_dir": str(report_a),
                         "report_url": (report_a / "report.html").as_uri()})
            self.assertFalse(app.finishing)
            self.assertIsNone(app.session_id)

            app.switch_tab("online")
            app.ai_report_dir.set(str(report_b))
            app._refresh_ai_prompt()
            self._tk_root.update()

            # Inject out-of-order late "finishing" response for the already-completed session
            with patch.object(app.pool, "submit") as submit_mock:
                app.events.put(("result", {"id": "sess-a2", "status": "finishing", "output_dir": str(report_a)}))
                app.update()
                submit_mock.assert_not_called()

            self.assertFalse(app.finishing)
            self.assertIsNone(app.session_id)
            self.assertEqual(app.ai_report_dir.get(), str(report_b))

            with patch.object(self.client.messagebox, "showinfo") as info_box:
                app.close()
            info_box.assert_not_called()
            self.assertTrue(app.closing)
        finally:
            if app is not None:
                app.pool.shutdown(wait=True, cancel_futures=True)
            try:
                if tk_win.winfo_exists():
                    tk_win.destroy()
            except tk.TclError:
                pass

    def test_close_during_real_server_report_write_completes_files_and_exits(self):
        import threading
        import time as _time
        import tkinter as tk

        out_root = self.root / "real_watch_out"
        embedded = watch_service.start_embedded_server(output_dir=out_root, preferred_port=0)
        self.addCleanup(embedded["stop"])
        client = self.client.LocalService(embedded["token"], embedded["url"])
        created = client.request("/sessions", {"mode": "ppt", "title": "真实写盘关窗测试"})
        sid = created["id"]
        report_dir = Path(created["output_dir"])

        buf = io.BytesIO()
        Image.new("RGB", (96, 54), "navy").save(buf, "JPEG")
        client.request(f"/sessions/{sid}/frames?time_ms=1000&segment=1", buf.getvalue(), "image/jpeg")
        client.request(f"/sessions/{sid}/timeline", {"start_ms": 1000, "end_ms": 2000, "segment": 1})

        entered_write = threading.Event()
        allow_write = threading.Event()
        real_write_report = watch_service.WatchSession.write_report

        def gated_write_report(sess_self, *args, **kwargs):
            entered_write.set()
            allow_write.wait(timeout=10.0)
            return real_write_report(sess_self, *args, **kwargs)

        tk_win = self._new_window()
        app = None
        try:
            with patch.object(self.client.Companion, "_boot_embedded_server", lambda _s: None):
                app = self.client.Companion(tk_win)
            app.embedded = embedded
            app.service = client
            app.session_id = sid

            with patch.object(watch_service.WatchSession, "write_report", gated_write_report), \
                    patch("watch_service.transcribe_audio", return_value=[]), \
                    patch("subtitle_pipeline.transcribe_audio", return_value=[]), \
                    patch("subtitle_pipeline._easyocr_reader", return_value=Mock(readtext=Mock(return_value=[]))):
                finish_snap = client.request(f"/sessions/{sid}/finish", {"missing": []})
                app.display(finish_snap)
                self.assertTrue(entered_write.wait(timeout=10.0), "Real server did not reach write_report")

                # User attempts to close while real server is mid-report write
                with patch.object(self.client.messagebox, "showinfo") as info_box:
                    app.close()
                self.assertTrue(info_box.called)
                self.assertFalse(app.closing)
                self.assertTrue(app.close_after_finish)
                self.assertTrue(tk_win.winfo_exists())
                self.assertTrue(embedded["thread"].is_alive())

                # Release real server report writer and pump Companion polling until auto-close
                allow_write.set()
                deadline = _time.monotonic() + 15.0
                while _time.monotonic() < deadline and not app.closing:
                    snap = client.request(f"/sessions/{sid}")
                    if snap.get("status") == "completed":
                        app.events.put(("result", snap))
                    app.update()
                    self._tk_root.update()
                    _time.sleep(0.05)

            self.assertTrue(app.closing)
            self.assertFalse(embedded["thread"].is_alive())
            self.assertTrue((report_dir / "report.html").is_file())
            parsed = json.loads((report_dir / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(parsed["title"], "真实写盘关窗测试")
            self.assertTrue(inspect_report_dir(report_dir)["valid"])
        finally:
            allow_write.set()
            embedded["stop"]()
            if app is not None:
                app.pool.shutdown(wait=True, cancel_futures=True)
            try:
                if tk_win.winfo_exists():
                    tk_win.destroy()
            except tk.TclError:
                pass


class SideBySideAndAutoStartTests(unittest.TestCase):
    def test_foreground_card_between_probes_and_target_move_recovery(self):
        from windows_companion.windows_capture import WindowCapture
        capture = WindowCapture.__new__(WindowCapture)
        capture.user32 = Mock(IsIconic=Mock(return_value=False), GetForegroundWindow=Mock(return_value=100),
                              WindowFromPoint=Mock(return_value=100), GetAncestor=Mock(side_effect=lambda hwnd, _: hwnd))
        bounds = [0, 0, 1000, 600, 1000, 600]
        capture._client_rect_screen = lambda _: tuple(bounds)
        card = [(200, 200, 230, 230)]
        recording = self.client.Recording(Mock(), {'position': 0, 'window': 100, 'roi': (0, 0, 1, 1),
            'auto_start': True, 'start_delay': 0, 'mini_rect_provider': lambda: card[0]}, Queue())
        app = SimpleNamespace(events=Queue(), closing=True, is_mini_mode=True,
                              _position_mini_card=Mock(side_effect=lambda: card.__setitem__(0, (2000, 0, 2300, 200))))
        ticks = iter(range(4))
        clock = Mock(return_value=0.)
        def poll(_):
            tick = next(ticks)
            clock.return_value = tick * 0.6
            if tick == 1:
                bounds[0], bounds[2] = 100, 1100
            if tick == 2:
                app.events.put(next(event for event in recording.notifications.queue if event[0] == 'target-moved'))
                self.client.Companion.update(app)
            return tick == 3
        with patch.object(self.client, 'WindowCapture', return_value=capture), patch.object(recording.stop, 'wait', side_effect=poll), \
             patch.object(self.client, 'time', SimpleNamespace(monotonic=clock)), \
             patch('windows_companion.windows_capture.ImageGrab.grab', return_value=Image.new('RGB', (1000, 600))) as grab:
            recording.watch(None, None)
        app._position_mini_card.assert_called_once()
        grab.assert_called_once()
        frames = [meta['start_ms'] for _, _, _, meta in recording.pending.queue if meta['kind'] == 'frame']
        self.assertEqual(frames, [1200])
        capture.user32.WindowFromPoint.return_value = 999
        self.assertIsNone(capture.image(100))

    def test_silent_shortcut_targets_portable_executable(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp) / '中文 & portable'
            folder.mkdir()
            script = Path(shutil.copy(Path(__file__).with_name('创建桌面快捷方式.bat'), folder))
            (folder / 'BiliCourseCompanion.exe').touch()
            env = dict(os.environ, COMPANION_SHORTCUT_DIR=temp)
            subprocess.run(['cmd', '/d', '/c', script.name, '--silent'], cwd=folder, env=env, check=True, timeout=20)
            shortcut = Path(temp) / '教学视频伴侣.lnk'
            env['LINK'] = str(shortcut)
            env['EXPECTED'] = str(folder)
            command = ("$s=(New-Object -ComObject WScript.Shell).CreateShortcut($env:LINK); "
                       "if($s.TargetPath -ne (Join-Path $env:EXPECTED 'BiliCourseCompanion.exe') -or "
                       "$s.WorkingDirectory -ne $env:EXPECTED -or $s.Description -ne '教学视频伴侣 · 离线关键帧与 AI 笔记工作台'){exit 1}")
            subprocess.run(['powershell', '-NoProfile', '-Command', command], env=env, check=True, timeout=20)

    def setUp(self):
        self.client = load_watch_client()

    def test_live_roi_tracks_latest_page_and_rejects_unrelated_resize(self):
        from test_roi_tracker import LARGE, NARROW, SMALL, normalized, slide, window

        recording = self.client.Recording(Mock(), {
            'window': 100, 'position': 0, 'roi': normalized(LARGE), 'roi_window_size': LARGE[0],
            'roi_ref_image': slide(42), 'auto_start': True, 'start_delay': 0,
        }, Queue())
        images = [window(LARGE, slide()), window(NARROW, slide()), window(SMALL, slide(42))]
        capture = Mock(image=Mock(side_effect=images))
        with patch.object(self.client, 'WindowCapture', return_value=capture), \
                patch.object(self.client, 'time', SimpleNamespace(monotonic=Mock(side_effect=[0, 0, .6, 1.2]))), \
                patch.object(recording.stop, 'wait', side_effect=[False, False, False, True]):
            recording.watch(None, None)
        frames = [(meta['start_ms'], meta['segment'], Image.open(io.BytesIO(data)).convert('RGB'))
                  for _, data, _, meta in recording.pending.queue if meta['kind'] == 'frame']
        self.assertEqual([row[0] for row in frames], [0, 600])
        self.assertGreater(frames[1][1], frames[0][1])
        self.assertEqual(frames[1][2].size, (600, 337))
        self.assertTrue(all(max(pixel) - min(pixel) < 5 for pixel in frames[1][2].getdata()))
        events = list(recording.notifications.queue)
        tracked, = [value for kind, value in events if kind == 'roi-tracked']
        self.assertEqual(tracked[:2], (normalized(NARROW), NARROW[0]))
        app = SimpleNamespace(events=Queue(), closing=True, is_mini_mode=False,
                              roi_badge=Mock(), metric_clock=Mock(), status=Mock())
        app.events.put(('roi-tracked', tracked))
        self.client.Companion.update(app)
        self.assertEqual(app.roi, normalized(NARROW))
        app.roi_badge.configure.assert_called_with(text='✓ 已追踪 960×993')
        self.assertTrue(any('暂未自动锁定' in value for kind, value in events if kind == 'status'))

    def test_choose_box_shrinks_only_preview_and_normalizes_selection(self):
        original = Image.new("RGB", (1634, 993))
        parent = Mock(winfo_screenwidth=Mock(return_value=1920), winfo_screenheight=Mock(return_value=1080))
        callback = Mock()
        with patch.object(self.client.tk, "Toplevel"), patch.object(self.client.tk, "Label"), \
                patch.object(self.client.tk, "Canvas") as canvas, patch.object(self.client.ImageTk, "PhotoImage") as photo:
            self.client.choose_box(parent, original, "选区", callback)
        preview = photo.call_args.args[0]
        self.assertEqual(original.size, (1634, 993))
        self.assertLess(preview.height, original.height)
        events = dict(call.args for call in canvas.return_value.bind.call_args_list)
        events["<ButtonPress-1>"](SimpleNamespace(x=0, y=0))
        events["<ButtonRelease-1>"](SimpleNamespace(x=preview.width, y=preview.height))
        callback.assert_called_once_with((0, 0, 1, 1))

    def test_pick_original_size_and_resume_recording_after_live_reselection(self):
        app = self.client.Companion.__new__(self.client.Companion)
        app.windows = {"player": 100}
        app.window_name = Mock(get=Mock(return_value="player"))
        app.recording = None
        app.finishing = app.closing = app._picking_roi = app._picking_clock = False
        app.root, app.frame_button, app.roi_badge, app.status = Mock(), Mock(), Mock(), Mock()
        app.capture = Mock()
        original_size, resized_size = (1634, 993), (1200, 760)
        initial_box, new_box = (0, 0, 1, 1), (0, 0, 0.75, 1)

        def select(size, box):
            app.capture.image.return_value = Image.new("RGB", size)
            with patch.object(self.client, "choose_box") as chooser:
                app.pick("roi")
                app.pick("roi")
                preview_callback = app.root.after.call_args.args[1]
                preview_callback()
                chooser.assert_called_once()
                snapshot, keep = chooser.call_args.args[1::2]
                snapshot.thumbnail((1080, 660))
                if box is not None:
                    keep(box)
                picker = chooser.return_value
                picker.bind.call_args.args[1](SimpleNamespace(widget=picker))
            self.assertFalse(app._picking_roi)

        select(original_size, initial_box)
        self.assertEqual(app.roi_window_size, original_size)
        self.assertEqual(app.roi_badge.configure.call_args.kwargs["text"], "✓ 已就绪 1634×993")
        recording = self.client.Recording(Mock(), {
            "position": 0, "window": 100, "roi": app.roi, "roi_window_size": app.roi_window_size,
            "auto_start": True, "start_delay": 0,
        }, Queue())
        app.recording = recording
        optical = Mock(observe=Mock(return_value=None))
        recording.settings["clock_roi"] = initial_box
        clock = Mock(return_value=0.0)
        first_image = Image.new("RGB", original_size)
        resized_image = Image.new("RGB", resized_size)
        capture = Mock(image=Mock(side_effect=[first_image, first_image, resized_image, resized_image, resized_image]))
        polls = iter(range(5))

        def next_poll(_delay):
            step = next(polls, None)
            if step is None:
                return True
            clock.return_value = 0.6 * step
            if step == 3:
                select(resized_size, None)
                self.assertTrue(recording.controls.empty())
                self.assertEqual(app.roi_window_size, original_size)
                select(resized_size, new_box)
                self.assertIn("正在无错位续录", app.status.set.call_args.args[0])
            return False

        with patch.object(self.client, "WindowCapture", return_value=capture), \
                patch.object(self.client, "time", SimpleNamespace(monotonic=clock)), \
                patch.object(recording.stop, "wait", side_effect=next_poll):
            recording.watch(None, optical)
        recording.flush()
        self.assertEqual(recording.captured_frames, 4)
        self.assertEqual(recording.settings["roi_window_size"], resized_size)
        self.assertEqual(capture.image.call_args.kwargs["roi"], new_box)
        optical.reset.assert_called_once()
        pending = list(recording.pending.queue)
        frames = [(entry["start_ms"], entry["segment"], Image.open(io.BytesIO(body)).size)
                  for _, body, _, entry in pending if entry["kind"] == "frame"]
        self.assertEqual([time_ms for time_ms, _, _ in frames], [0, 600, 1800, 2400])
        self.assertGreater(frames[2][1], frames[1][1])
        self.assertEqual(frames[2][2], (900, 760))
        statuses = [value for kind, value in list(recording.notifications.queue) if kind == "status"]
        self.assertEqual(sum("窗口尺寸已变" in value for value in statuses), 1)
        self.assertIn("1200×760", statuses[1])

    def test_clock_card_short_labels_keep_full_status(self):
        app = SimpleNamespace(events=Queue(), metric_clock=Mock(), status=Mock(), closing=True)
        for value, expected in (
            ("B 站窗口尺寸已变为 1634×993（原 1200×760），已暂停截屏防错位", "窗口尺寸变化 · 已暂停"),
            ("播放区域被遮挡，请保持视频画面可见", "画面暂不可见 · 已暂停"),
            ("未检测到自动时钟，请点击「更新时间戳」开始走表。", "待校准时间"),
            ("这是一条需要截断的其他较长状态信息", "这是一条需要截断的其他较长…"),
        ):
            with self.subTest(value=value):
                app.events.put(("status", value))
                self.client.Companion.update(app)
                app.metric_clock.set.assert_called_with(expected)
                app.status.set.assert_called_with(value)

    def test_side_by_side_unoccluded_window_captures_without_foreground_focus(self):
        from windows_companion.windows_capture import WindowCapture

        capture = WindowCapture.__new__(WindowCapture)
        capture.user32 = Mock(
            IsWindowVisible=Mock(return_value=True),
            IsIconic=Mock(return_value=False),
            ClientToScreen=Mock(return_value=True),
            GetForegroundWindow=Mock(return_value=999),  # Companion is foreground, not Bilibili (100)
            GetAncestor=Mock(side_effect=lambda hwnd, _flag: hwnd),
            WindowFromPoint=Mock(return_value=100),  # All 5 ROI probes see Bilibili unobstructed
        )

        def fill_rect(_handle, rect):
            rect._obj.right, rect._obj.bottom = 1000, 600
            return True

        capture.user32.GetClientRect.side_effect = fill_rect
        with patch("windows_companion.windows_capture.ImageGrab.grab", return_value="side_by_side_frame") as grab:
            frame = capture.image(100, preview=False, roi=(0.1, 0.1, 0.8, 0.8))
            self.assertEqual(frame, "side_by_side_frame")
            grab.assert_called_once_with(bbox=(0, 0, 1000, 600), all_screens=True)

        # Now cover the center point with another window (handle 555)
        capture.user32.WindowFromPoint.side_effect = [100, 100, 100, 100, 555, 100, 100, 100, 100]
        with patch("windows_companion.windows_capture.ImageGrab.grab", return_value="should_not_grab") as grab:
            self.assertIsNone(capture.image(100, preview=False, roi=(0.1, 0.1, 0.8, 0.8)))
            grab.assert_not_called()

    def test_window_drag_jitter_and_grab_race_drop_contaminated_frames(self):
        from windows_companion.windows_capture import WindowCapture

        capture = WindowCapture.__new__(WindowCapture)
        capture._last_rect = None
        pos = [0, 0]
        capture.user32 = Mock(
            IsWindowVisible=Mock(return_value=True),
            IsIconic=Mock(return_value=False),
            GetForegroundWindow=Mock(return_value=100),
            GetAncestor=Mock(side_effect=lambda hwnd, _flag: hwnd),
            WindowFromPoint=Mock(return_value=100),
        )

        def fill_rect(_handle, rect):
            rect._obj.right, rect._obj.bottom = 1000, 600
            return True

        def fill_origin(_handle, pt):
            pt._obj.x, pt._obj.y = pos[0], pos[1]
            return True

        capture.user32.GetClientRect.side_effect = fill_rect
        capture.user32.ClientToScreen.side_effect = fill_origin

        with patch("windows_companion.windows_capture.ImageGrab.grab", return_value="ok_frame") as grab:
            # 1. Stationary initial capture succeeds
            self.assertEqual(capture.image(100, preview=False), "ok_frame")
            # 2. Window moves -> skipped during drag
            pos[0] = 240
            self.assertIsNone(capture.image(100, preview=False))
            # 3. Window stops moving at new position -> next poll resumes
            self.assertEqual(capture.image(100, preview=False), "ok_frame")

            # 4. Window moves DURING ImageGrab.grab -> post-grab rect mismatch discards frame
            def move_during_grab(**_kwargs):
                pos[0] += 120
                return "raced_frame"

            grab.side_effect = move_during_grab
            self.assertIsNone(capture.image(100, preview=False))
            # 5. Preview capture ALSO discards frame if window moves during grab
            self.assertIsNone(capture.image(100, preview=True))

    def test_window_resize_pauses_frame_upload_and_resumes_when_restored(self):
        service = Mock()
        recording = self.client.Recording(
            service,
            {"position": 0, "window": 100, "roi": (0, 0, 1, 1), "roi_window_size": (1000, 600),
             "rate": 1.0, "auto_start": True, "start_delay": 0.0},
            Queue(),
        )
        recording.session_id = "resize-guard"
        clock = Mock(return_value=0.0)
        # Poll 0: 1000x600 (ok), Poll 1-2: resized to 700x500 (blocked!), Poll 3-4: restored to 1000x600 (ok)
        frames = iter([
            (0.0, Image.new("RGB", (1000, 600), "white")),
            (0.6, Image.new("RGB", (700, 500), "red")),
            (1.2, Image.new("RGB", (700, 500), "red")),
            (1.8, Image.new("RGB", (1000, 600), "blue")),
            (2.4, Image.new("RGB", (1000, 600), "blue")),
        ])
        current_img = [None]

        def next_poll(_delay):
            row = next(frames, None)
            if row is None:
                return True
            clock.return_value, current_img[0] = row
            return False

        capture = Mock(image=Mock(side_effect=lambda *_a, **_kw: current_img[0]))
        with patch.object(self.client, "WindowCapture", return_value=capture), \
                patch.object(self.client, "time", SimpleNamespace(monotonic=clock)), \
                patch.object(recording.stop, "wait", side_effect=next_poll):
            recording.watch(None, None)
        recording.flush()
        recording.pending.put(None)
        recording.upload_loop()

        # Exactly 3 frames should be uploaded (poll 0, poll 3, poll 4); resized 700x500 frames dropped!
        self.assertEqual(recording.captured_frames, 3)
        statuses = [val for kind, val in list(recording.notifications.queue) if kind == "status"]
        self.assertTrue(any("尺寸已变为 700×500" in s for s in statuses), statuses)

    def test_auto_start_records_immediately_and_live_rate_switch_works_without_pause(self):
        service = Mock()
        recording = self.client.Recording(
            service,
            {"position": 5000, "window": 100, "roi": (0, 0, 1, 1), "rate": 1.0,
             "auto_start": True, "start_delay": 0.0},
            Queue(),
        )
        recording.session_id = "auto-sess"
        stream = SimpleNamespace(rate=8000, channels=1, read=Mock())
        stream.to_wav = lambda chunks: LoopbackAudio.to_wav(stream, chunks)
        recording.stream = stream
        clock = Mock(return_value=0.0)
        # No "run" or "hold" command sent: starts immediately at 1.0x, then switches live to 2.0x via "rate"
        polls = iter([
            (0.0, None, 1), (0.5, None, 1), (1.0, None, 1),
            (1.5, ("rate", 0, 2.0), 2), (2.0, None, 2), (2.5, None, 2),
        ])

        def next_poll(_delay):
            row = next(polls, None)
            if row is None:
                return True
            now, cmd, marker = row
            clock.return_value = now
            if cmd:
                recording.controls.put(cmd)
            stream.read.return_value = bytes((marker, 0)) * 4000
            return False

        capture = Mock()
        capture.image.return_value = Image.new("RGB", (96, 54), "black")
        with patch.object(self.client, "WindowCapture", return_value=capture), \
                patch.object(self.client, "time", SimpleNamespace(monotonic=clock)), \
                patch.object(recording.stop, "wait", side_effect=next_poll):
            recording.watch(None, None)
        recording.flush()
        recording.pending.put(None)
        recording.upload_loop()

        self.assertGreater(recording.captured_frames, 0)
        self.assertGreater(recording.captured_audio, 0)
        timelines = [call.args[1] for call in service.request.call_args_list
                     if urlsplit(call.args[0]).path.endswith("/timeline")]
        audios = [parse_qs(urlsplit(call.args[0]).query) for call in service.request.call_args_list
                  if urlsplit(call.args[0]).path.endswith("/audio")]
        self.assertEqual(timelines[0], {"start_ms": 5000, "end_ms": 6000, "segment": 0})
        self.assertEqual(timelines[1], {"start_ms": 6500, "end_ms": 8500, "segment": 1})
        self.assertEqual([float(q["rate"][0]) for q in audios], [1.0, 2.0])

    def test_ocr_clock_auto_syncs_seek_while_hidden_bar_keeps_recording(self):
        service = Mock()
        recording = self.client.Recording(
            service,
            {"position": 0, "window": 100, "roi": (0, 0, 1, 1), "clock_roi": (0, 0.8, 0.2, 1),
             "rate": 1.0, "auto_start": True, "start_delay": 0.0},
            Queue(),
        )
        recording.session_id = "ocr-sync"
        clock = Mock(return_value=0.0)
        # First 2 polls: progress bar hidden (OCR returns None) -> must keep recording!
        # Next 2 polls: user dragged to 01:00 -> OCR sees 60000 then 61000 -> auto-sync jumps to 61000!
        ocr_outputs = iter([None, None, (60000, False, 1.0), (61000, True, 1.0)])
        optical = Mock(observe=Mock(side_effect=lambda _img, _now: next(ocr_outputs, None)), reset=Mock())
        polls = iter([(0.0, None), (0.8, None), (1.6, None), (2.4, None), (3.2, None), (4.0, None)])

        def next_poll(_delay):
            row = next(polls, None)
            if row is None:
                return True
            clock.return_value = row[0]
            return False

        capture = Mock()
        capture.image.return_value = Image.new("RGB", (96, 54), "black")
        with patch.object(self.client, "WindowCapture", return_value=capture), \
                patch.object(self.client, "time", SimpleNamespace(monotonic=clock)), \
                patch.object(recording.stop, "wait", side_effect=next_poll):
            recording.watch(None, optical)
        recording.flush()
        recording.pending.put(None)
        recording.upload_loop()

        timelines = [call.args[1] for call in service.request.call_args_list
                     if urlsplit(call.args[0]).path.endswith("/timeline")]
        self.assertGreaterEqual(len(timelines), 2)
        self.assertEqual(timelines[0]["start_ms"], 0)
        self.assertGreaterEqual(timelines[-1]["start_ms"], 61000)

    def test_modern_check_toggles_cleanly(self):
        import gc
        import tkinter as tk

        root = tk.Tk()
        root.withdraw()
        try:
            var = tk.BooleanVar(root, value=True)
            chk = self.client.ModernCheck(root, "音频开关", var)
            chk.pack()
            root.update_idletasks()
            self.assertTrue(var.get())
            chk._toggle()
            self.assertFalse(var.get())
            chk._toggle()
            self.assertTrue(var.get())
        finally:
            root.destroy()
            gc.collect()

    def test_clock_roi_picker_uses_three_second_hover_countdown(self):
        import gc
        import tkinter as tk

        root = tk.Tk()
        root.withdraw()
        app = None
        try:
            with patch.object(self.client.Companion, "_boot_embedded_server", lambda _s: None):
                app = self.client.Companion(root)
            app.windows = {"哔哩哔哩  (100)": 100}
            app.window_name.set("哔哩哔哩  (100)")
            scheduled = []

            def fake_after(delay, fn):
                scheduled.append((delay, fn))
                return "after-id"

            with patch.object(root, "after", side_effect=fake_after), \
                    patch.object(app.capture, "image", return_value=Image.new("RGB", (160, 90), "black")), \
                    patch.object(self.client, "choose_box") as chooser:
                app.pick("clock_roi")
                self.assertTrue(app._picking_clock)
                self.assertIn("3 秒", app.status.get())
                # Step through 3 -> 2 -> 1 -> 0 -> show_preview
                while scheduled:
                    _delay, fn = scheduled.pop(0)
                    fn()
                self.assertFalse(app._picking_clock)
                chooser.assert_called_once()
        finally:
            if app is not None:
                app.closing = True
                app.pool.shutdown(wait=True, cancel_futures=True)
            root.destroy()
            app = None
            gc.collect()

import asyncio
import ctypes
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from windows_companion.windows_capture import MediaClock, WindowCapture
from test_loopback_audio import load_watch_client


class WindowCaptureTests(unittest.TestCase):
    def make_capture(self):
        capture = WindowCapture.__new__(WindowCapture)
        titles = {101: "哔哩哔哩", 102: "抖音", 103: "Chrome 课程", 104: "Program Manager", 105: "PotPlayer"}
        stems = {101: "bilibili", 102: "douyin", 103: "msedge", 104: "explorer", 105: "potplayer"}
        pids = {handle: handle + 1000 for handle in titles}
        user32 = Mock()
        user32.EnumWindows.side_effect = lambda callback, unused: [callback(handle, 0) for handle in titles]
        user32.GetWindowTextLengthW.side_effect = lambda handle: len(titles[handle])
        user32.GetWindowTextW.side_effect = lambda handle, buffer, length: setattr(buffer, "value", titles[handle])
        user32.IsWindowVisible.return_value = True
        def set_pid(handle, target):
            ctypes.cast(target, ctypes.POINTER(ctypes.c_ulong)).contents.value = pids[handle]
            return 1
        user32.GetWindowThreadProcessId.side_effect = set_pid
        def set_rect(handle, target):
            rect = ctypes.cast(target, ctypes.POINTER(ctypes.wintypes.RECT)).contents
            rect.right, rect.bottom = 900, 600
            return 1
        user32.GetClientRect.side_effect = set_rect
        capture.user32 = user32
        kernel32 = Mock()
        kernel32.OpenProcess.side_effect = lambda access, inherit, pid: pid
        kernel32.QueryFullProcessImageNameW.side_effect = lambda process, flags, buffer, size: (setattr(buffer, "value", stems[process - 1000] + ".exe"), 1)[-1]
        kernel32.CloseHandle.return_value = None
        capture.kernel32 = kernel32
        return capture

    def test_priority_and_all_window_lists(self):
        capture = self.make_capture()
        self.assertEqual([handle for handle, _ in capture.available()], [101, 102])
        rows = capture.available(include_all=True, exclude_handles=(103,))
        self.assertEqual([handle for handle, _ in rows], [101, 102, 105])
        self.assertEqual(capture.app_info(102)["keywords"], ("douyin", "抖音", "aweme"))


class MediaClockTests(unittest.TestCase):
    def test_explicit_empty_keywords_do_not_even_enumerate_background_sessions(self):
        manager = Mock()
        manager.get_sessions.return_value = [self.session("Bilibili.Client", 12)]
        with patch.object(MediaClock, "open", new=AsyncMock(return_value=manager)):
            clock = MediaClock(())
        self.addCleanup(clock.close)
        self.assertIsNone(clock.read())
        self.assertEqual((clock.title, clock.duration_ms), ("", None))
        manager.get_sessions.assert_not_called()

    def session(self, source, position):
        timeline = SimpleNamespace(start_time=SimpleNamespace(total_seconds=lambda: 0),
                                   position=SimpleNamespace(total_seconds=lambda: position),
                                   end_time=SimpleNamespace(total_seconds=lambda: 100),
                                   last_updated_time=position)
        async def properties():
            return SimpleNamespace(title=source)
        return SimpleNamespace(source_app_user_model_id=source,
                               try_get_media_properties_async=properties,
                               get_playback_info=lambda: SimpleNamespace(playback_rate=1, playback_status=SimpleNamespace(name="PAUSED")),
                               get_timeline_properties=lambda: timeline)

    def test_selected_application_cannot_read_other_session(self):
        clock = MediaClock.__new__(MediaClock)
        clock.loop = asyncio.new_event_loop()
        clock.manager = SimpleNamespace(get_sessions=lambda: [self.session("Bilibili.Client", 12), self.session("Douyin.App", 34)])
        clock.app_keywords = ("douyin", "抖音", "aweme")
        clock.previous_raw = clock.previous_update = None
        clock.previous_change = 0
        clock.duration_ms = None
        clock.title = ""
        try:
            self.assertEqual(clock.read()[0], 34000)
            clock.app_keywords = ("bilibili", "哔哩哔哩")
            self.assertEqual(clock.read()[0], 12000)
        finally:
            clock.close()


class CompanionWindowSelectionTests(unittest.TestCase):
    def test_refresh_switches_between_priority_and_all_windows(self):
        client = load_watch_client()
        app = client.Companion.__new__(client.Companion)
        app.root = SimpleNamespace(winfo_id=lambda: 900)
        app.capture = Mock()
        app.capture.user32.GetAncestor.return_value = 900
        app.capture.available.side_effect = lambda include_all=False, exclude_handles=(): (
            [(101, "哔哩哔哩"), (102, "抖音")] if not include_all else
            [(101, "哔哩哔哩"), (102, "抖音"), (103, "Chrome")])
        app.capture.app_info.side_effect = lambda handle: {"keywords": ("douyin",)} if handle == 102 else {"keywords": ("bilibili",)}
        app.show_all_windows = SimpleNamespace(get=lambda: False)
        app.window_name = SimpleNamespace(get=lambda: "missing", set=Mock())
        app.window_box = Mock()
        app.window_changed = Mock()
        app.refresh_windows()
        self.assertEqual(app.windows, {"哔哩哔哩  (101)": 101, "抖音  (102)": 102})
        app.show_all_windows = SimpleNamespace(get=lambda: True)
        app.refresh_windows()
        self.assertEqual(list(app.windows.values()), [101, 102, 103])
        self.assertEqual(app.window_keywords[102], ("douyin",))

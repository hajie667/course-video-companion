"""Check that a limited image budget preserves instructional inserts and correction pairs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from watch_notes import generate_note, select_note_frames


class NoteFrameTests(unittest.TestCase):
    def test_brief_insert_without_corresponding_speech(self):
        events = [{"trigger_ms": 2000 * i, "kind": "classroom_board"} for i in range(100)]
        events[50]["kind"] = "classroom_projection"
        events[51]["kind"] = "classroom_slide"
        selected = select_note_frames(events, [], limit=12)
        times = [e["trigger_ms"] for e, _ in selected]
        self.assertEqual(times, sorted(set(times)))
        self.assertEqual(len(times), 12)
        self.assertTrue({100000, 102000} <= set(times))

    def test_both_sides_of_a_spoken_correction(self):
        events = [{"trigger_ms": 1000 * i, "kind": "content"} for i in range(50)]
        selected = select_note_frames(events, [{"start_ms": 19500, "text": "这里写错了"}], limit=4)
        self.assertTrue({19000, 20000} <= {e["trigger_ms"] for e, _ in selected})

    def test_small_capture_keeps_all_images(self):
        events = [{"trigger_ms": n, "kind": "content"} for n in (14000, 5000)]
        self.assertEqual([e["trigger_ms"] for e, _ in select_note_frames(events, [])], [5000, 14000])
        self.assertEqual(select_note_frames([], []), [])

    def test_note_receives_cleaned_board_with_source_and_uncertainty(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "课件.md"
            (root / "board.png").write_bytes(b"ink")
            (root / "recovered.png").write_bytes(b"restored color board")
            (root / "result.json").write_text(json.dumps({
                "title": "课堂", "ocr": {"source": "test"}, "watched_intervals_ms": [[0, 3000]],
                "subtitles": [{"start_ms": 0, "end_ms": 3000, "text": "一段讲解"}],
                "events": [{"trigger_ms": 2500, "kind": "classroom_board",
                            "frame": {"image": "raw.png"}, "board_content": {
                                "ink_image": "board.png", "unresolved_fraction": 0.08,
                                "recovered_image": "recovered.png",
                                "donors": [{"time_ms": 1500}], "formulas": [{"latex": "x=1"}]}}],
            }, ensure_ascii=False), encoding="utf-8")

            def runner(_, prompt):
                parsed = json.loads(prompt.rsplit("\n完整课程资料\n", 1)[1])["frames"][0]
                self.assertEqual(parsed["image"], "附件/课件/board.png")
                self.assertEqual(parsed["board_evidence"]["color_image"], "附件/课件/recovered.png")
                self.assertEqual(parsed["board_evidence"]["recovery_source_times_ms"], [1500])
                self.assertEqual(parsed["board_evidence"]["unverified_formula_drafts"], ["x=1"])
                self.assertEqual(parsed["board_evidence"]["unresolved_fraction"], 0.08)
                return "# 课堂\n![[附件/课件/board.png]]\n![[附件/课件/recovered.png]]"

            generate_note(root, target, runner=runner)

            self.assertEqual((root / "附件/课件/board.png").read_bytes(), b"ink")
            self.assertEqual((root / "附件/课件/recovered.png").read_bytes(), b"restored color board")

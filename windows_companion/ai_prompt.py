"""Inspect a local capture report and generate copyable Chinese instructions."""
import json
from pathlib import Path


PROMPT_STYLES = (("obsidian", "Obsidian 学术笔记（推荐）"),
                 ("markdown", "标准 Markdown 复习笔记"),
                 ("brief", "精简要点与公式勘误清单"))

_STYLE_INSTRUCTIONS = {
    "obsidian": r"按主题分节，使用 Obsidian 图片嵌入、双链与 LaTeX；正文按项目约定使用 $\qquad$ 行首缩进。",
    "markdown": "使用标准 Markdown 的标题、列表、公式和相对路径图片，不使用 Obsidian 专有语法。",
    "brief": "只列核心知识点、必要公式、易错术语及勘误/待核清单；逐项附上时间戳。",
}


def _timestamp(ms):
    minutes, seconds = divmod(ms // 1000, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def inspect_report_dir(report_dir):
    summary = dict(valid=False, error=None, report_dir=None, report_html=None, title=None, mode=None,
                   keyframe_count=0, board_count=0, ink_count=0, formula_draft_count=0,
                   subtitle_count=0, speech_count=0, missing_count=0, watched_summary="未记录观看区间")
    if not report_dir or (isinstance(report_dir, str) and not report_dir.strip()):
        return {**summary, "error": "请选择报告文件夹。"}
    try:
        root = Path(report_dir).expanduser().resolve()
        summary.update(report_dir=str(root), report_html=str(root / "report.html"))
        if not root.is_dir():
            raise ValueError("报告文件夹不存在。")
        required = ("result.json", "report.html", "subtitles.srt", "speech_transcript.srt")
        missing = [name for name in required if not (root / name).is_file()]
        if not (root / "frames").is_dir():
            missing.append("frames/")
        if missing:
            raise ValueError("缺少报告素材：" + "、".join(missing))
        result = json.loads((root / "result.json").read_text(encoding="utf-8-sig"))
        if not isinstance(result, dict) or not isinstance(result.get("events"), list):
            raise ValueError("result.json 不是有效的课程报告。")

        def rows(data, key):
            value = data.get(key, [])
            if not isinstance(value, list):
                raise ValueError(f"result.json 中的 {key} 应为列表。")
            return value

        events = result["events"]
        if any(not isinstance(event, dict) for event in events):
            raise ValueError("result.json 的关键帧记录格式错误。")
        boards = [event.get("board_content") or {} for event in events]
        if any(not isinstance(board, dict) for board in boards):
            raise ValueError("result.json 的板书记录格式错误。")
        intervals = rows(result, "watched_intervals_ms")
        if any(not isinstance(pair, list) or len(pair) != 2 or
               any(type(bound) is not int for bound in pair) or not 0 <= pair[0] < pair[1]
               for pair in intervals):
            raise ValueError("result.json 的观看区间格式错误。")
        delivery = result.get("capture_delivery") or {}
        if not isinstance(delivery, dict):
            raise ValueError("result.json 的采集交付记录格式错误。")
        if intervals:
            sample = "、".join(f"{_timestamp(start)}–{_timestamp(end)}" for start, end in intervals[:5])
            summary["watched_summary"] = f"{len(intervals)} 段：{sample}" + (" 等" if len(intervals) > 5 else "")
        summary.update(valid=True, title=result.get("title") or root.name,
                       mode=result.get("template") or result.get("mode"), keyframe_count=len(events),
                       board_count=sum(bool(event.get("board_image")) for event in events),
                       ink_count=sum(bool(board.get("ink_image")) for board in boards),
                       formula_draft_count=sum(len(rows(board, "formulas")) for board in boards),
                       subtitle_count=len(rows(result, "subtitles")),
                       speech_count=len(rows(result, "speech_transcript")),
                       missing_count=len(rows(delivery, "missing")))
    except (OSError, RuntimeError, ValueError, TypeError) as error:
        summary.update(valid=False, error=str(error))
    return summary


def build_ai_note_prompt(report_dir, note_output_path, style="obsidian", extra_instruction=""):
    if style not in _STYLE_INSTRUCTIONS:
        raise ValueError("不支持的笔记风格。")
    summary = inspect_report_dir(report_dir)
    if not summary["valid"]:
        raise ValueError(summary["error"])
    if note_output_path and str(note_output_path).strip():
        target = Path(note_output_path).expanduser().resolve()
        if target.suffix.casefold() != ".md" or target.is_dir():
            raise ValueError("请选择一个 .md 笔记文件路径。")
        destination = str(target)
        attachments = str(target.with_name(f"{target.stem}_assets"))
    else:
        destination = "<请先填写笔记文件的绝对路径，例如 D:\\Notes\\课程笔记.md>"
        attachments = "<笔记同级目录>/<笔记文件名去掉 .md>_assets/"
    prompt = f"""请根据本次课程报告制作中文学习笔记；不要修改报告或覆盖素材。

## 打开并读取这份本地报告
绝对路径：{summary['report_dir']}
- `result.json`：课程信息、关键帧、板书、公式草稿、采集缺失和观看区间；`report.html` 用于快速定位画面。
- `subtitles.srt` 是主字幕，`speech_transcript.srt` 是独立语音转写。请按时间戳对照，空轨不代表视频中没有说话。
- 在 `frames/` 中优先查看白底笔迹 `*-ink.png`，用补图 `*-recovered.png` 和原色板面 `*-board.jpg` 复核；某类图片缺失时按实际素材写。
- 若当前 AI 无法读取该本地路径，请说明限制并请我提供需要的文件，不要假称已读取。

## 保存位置与附件
- 笔记文件（绝对路径）：{destination}
- 将引用的图片复制到：{attachments}。在笔记中使用相对路径链接，不移动或覆盖原图。

## 排版与校对
- 风格：{dict(PROMPT_STYLES)[style]}。{_STYLE_INSTRUCTIONS[style]}
- 白底笔迹图的灰底区域没有画面证据，不能猜测补写。离线公式草稿不是标准答案；逐个对照白底笔迹和原色板面，存疑符号标为「待核」，禁止捏造。
- 对照板书和上下文纠正口播专业近音词；证据不足时保留原文并标为「待核」。保留关键时间戳和采集缺口，方便回看。
"""
    if extra_instruction and extra_instruction.strip():
        prompt += f"\n## 补充要求\n{extra_instruction.strip()}\n"
    return prompt

"""Normalize reader-facing text while retaining evidence for subtitle review."""
from opencc import OpenCC


def simplify_subtitle_output(result):
    converter = OpenCC("t2s")

    def simplify(row):
        language = str(row.get("language") or "").lower().replace("_", "-").removeprefix("ai-")
        if language.partition("-")[0] not in {"", "zh", "yue", "zho", "chi", "cmn", "und", "all", "auto"}:
            return row
        lines = row.get("language_lines")
        if lines and row["text"].splitlines() == [line["text"] for line in lines]:
            converted = [simplify(line) for line in lines]
            text = "\n".join(line["text"] for line in converted)
        else:
            text = converter.convert(row["text"])
            converted = None
        if text == row["text"]:
            return row
        updated = dict(row, text=text)
        updated.setdefault("raw_text", row["text"])
        if converted is not None:
            updated["language_lines"] = converted
        if "words" in updated:
            updated.setdefault("raw_words", updated.pop("words"))
        return updated

    for field in ("subtitles", "speech_transcript"):
        if field in result:
            result[field] = [simplify(row) for row in result[field]]
    if "roi_examples" in result["ocr"]:
        result["ocr"]["roi_examples"] = [simplify(row) for row in result["ocr"]["roi_examples"]]

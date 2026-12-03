"""Keep original caption tracks and speech on the same media timeline."""

from functools import lru_cache
import json
from math import isfinite
import os
from pathlib import Path
import re
from threading import Lock
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import av
import cv2
import numpy as np

from subtitles import SubtitleMerger, accepts_text, normalize, same_numbers, similarity
from video import save_image


OCR_SOURCE = "burned_in_easyocr"
BILIBILI_SOURCE = "bilibili_subtitle"
ASR_SOURCE = "qwen3_asr"
ASR_MODEL_FOLDER = "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25"
EMBEDDED_SOURCE = "embedded_subtitle"
SUBTITLE_PRIORITY = (OCR_SOURCE, EMBEDDED_SOURCE, BILIBILI_SOURCE, ASR_SOURCE)
SAMPLE_RATE = 16_000
_OCR_LOCK = Lock()
_ASR_LOCK = Lock()
_BVID_PATTERN = re.compile(r"BV[0-9A-Za-z]{10}")


def _cue(start, end, text, source, confidence=1.0, **fields):
    try:
        start, end, confidence = float(start), float(end), float(confidence)
    except (TypeError, ValueError, OverflowError):
        return None
    if (not all(isfinite(value) for value in (start, end, confidence))
            or not isinstance(text, str) or not text.strip()):
        return None
    start, end = max(0, round(start)), round(end)
    if end <= start:
        return None
    return {"start_ms": start, "end_ms": end, "text": text.strip(), "source": source,
            "confidence": min(max(confidence, 0.0), 1.0), "boxes": [], **fields}


def _merge_intervals(intervals):
    combined = []
    for start, end in sorted(intervals, key=lambda pair: (pair[0], pair[1])):
        if end <= start:
            continue
        if combined and start <= combined[-1][1]:
            combined[-1][1] = max(combined[-1][1], end)
        else:
            combined.append([start, end])
    return combined


def _uncovered(start, end, existing):
    cursor = start
    for first, last in existing:
        if last <= cursor:
            continue
        if first >= end:
            break
        if first > cursor:
            yield cursor, first
        cursor = max(cursor, last)
    if cursor < end:
        yield cursor, end


def language_code(language, text=""):
    """Normalize a declared language, or infer Chinese/Latin script when it is absent."""
    declared = str(language or "").strip().lower().replace("_", "-").removeprefix("ai-")
    root = declared.split("-", 1)[0]
    if root in {"chi", "zho", "cmn"}:
        return "zh"
    if root == "eng":
        return "en"
    if root and root not in {"und", "auto", "all"}:
        return root
    han = len(re.findall(r"[\u3400-\u9fff]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    if han >= 2 and han / max(1, han + latin) >= 0.20:
        return "zh"
    if latin >= 3:
        return "en"
    return None


def _tag_language(row):
    if row["source"] == OCR_SOURCE:
        lines = [{"text": text, "language": language_code(None, text)}
                 for text in row["text"].splitlines() if text.strip()]
        return dict(row, language=lines[0]["language"] if lines else None, language_lines=lines)
    return dict(row, language=language_code(row.get("language"), row["text"]))


def _part_of_cue(row, start, end):
    if start == row["start_ms"] and end == row["end_ms"]:
        return row
    if row.get("words"):
        # Use the midpoint so a word straddling a boundary is only assigned once.
        words = [word for word in row["words"] if start <= (word["start_ms"] + word["end_ms"]) / 2 < end]
        text = "".join(word["text"] for word in words).strip()
        if not text:
            return None
        start, end = max(start, words[0]["start_ms"]), min(end, words[-1]["end_ms"])
        if end <= start:
            return None
        return dict(row, start_ms=start, end_ms=end, text=text, words=words)
    if row["source"] == ASR_SOURCE and end - start < max(450, (row["end_ms"] - row["start_ms"]) * 0.45):
        return None
    return dict(row, start_ms=start, end_ms=end)


def _primary_cues(tracks):
    selected, occupied = [], []
    for source in SUBTITLE_PRIORITY:
        track = tracks.get(source, [])
        for row in track:
            for start, end in _uncovered(row["start_ms"], row["end_ms"], occupied):
                part = _part_of_cue(row, start, end)
                if part:
                    selected.append(part)
        occupied = _merge_intervals([(row["start_ms"], row["end_ms"]) for row in selected])
    return sorted(selected, key=lambda row: (row["start_ms"], row["end_ms"]))


def _restrict_cues(records, intervals):
    clipped = []
    for record in records:
        start, end = record["start_ms"], record["end_ms"]
        limits = [(start, end)] if intervals is None else intervals
        for interval_start, interval_end in limits:
            if interval_start >= end:
                break
            left, right = max(start, interval_start), min(end, interval_end)
            if right > left:
                bounded = _part_of_cue(record, left, right) if record.get("words") else dict(
                    record, start_ms=left, end_ms=right)
                if bounded:
                    clipped.append(bounded)
    result = []
    for row in sorted(clipped, key=lambda cue: (cue["start_ms"], cue["end_ms"])):
        previous = result[-1] if result else None
        if (previous and previous["source"] == row["source"]
                and previous["end_ms"] >= row["start_ms"]
                and not (previous.get("words") or row.get("words"))
                and previous.get("language") == row.get("language")
                and same_numbers(previous["text"], row["text"])
                and similarity(previous["text"], row["text"]) >= 0.90):
            right = max(row["end_ms"], previous["end_ms"])
            if row["confidence"] > previous["confidence"]:
                result[-1] = dict(row, start_ms=previous["start_ms"], end_ms=right)
            else:
                previous["end_ms"] = right
        else:
            result.append(row)
    return result


def _deduplicate_speech(rows):
    """Remove repeated recognitions of essentially the same speech over the same time."""
    result = []
    for row in sorted(rows, key=lambda cue: (cue["start_ms"], cue["end_ms"])):
        duplicate = None
        for index in range(len(result) - 1, max(-1, len(result) - 8), -1):
            previous = result[index]
            overlap = min(row["end_ms"], previous["end_ms"]) - max(row["start_ms"], previous["start_ms"])
            shorter = min(row["end_ms"] - row["start_ms"], previous["end_ms"] - previous["start_ms"])
            if (overlap > shorter * 0.60 and previous.get("language") == row.get("language")
                    and same_numbers(previous["text"], row["text"])
                    and similarity(previous["text"], row["text"]) >= 0.90):
                duplicate = index
                break
        if duplicate is None:
            result.append(row)
        elif row["confidence"] > result[duplicate]["confidence"]:
            result[duplicate] = row
    return sorted(result, key=lambda cue: (cue["start_ms"], cue["end_ms"]))


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_BILI_OPENER = build_opener(_NoRedirect())


def _read_bilibili_json(url, timeout):
    request = Request(url, headers={"Referer": "https://www.bilibili.com/",
                                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    with _BILI_OPENER.open(request, timeout=timeout) as response:
        raw = response.read(6_000_001)
        if len(raw) > 6_000_000:
            raise ValueError("B 站字幕响应过大")
        return json.loads(raw)


def _track_priority(track):
    language = str(track.get("lan", "")).lower().removeprefix("ai-")
    priority = (0 if language in {"zh-hans", "zh-cn", "zh", "cmn"}
                else 1 if language.startswith("zh") else 2 if language.startswith("en") else 3)
    return priority, str(track.get("lan")).startswith("ai-")


def detect_media_identity(path):
    """Infer Bilibili IDs from a cached video's metadata or its BVID filename."""
    path = Path(path)
    match = re.match(r"(BV[0-9A-Za-z]{10})(?:[_-][pP](\d+))?(?:$|[_-])", path.stem)
    bvid = match.group(1) if match else None
    part = int(match.group(2)) if match and match.group(2) else None
    cid = None
    for name in ("videoInfo.json", ".videoInfo"):
        metadata = path.parent / name
        if not metadata.is_file():
            continue
        try:
            data = json.loads(metadata.read_text(encoding="utf-8-sig"))
            if not isinstance(data, dict):
                continue
            metadata_bvid = data.get("bvid") or data.get("groupId")
            metadata_part = int(data.get("p") or 1)
            metadata_cid = str(data.get("cid") or data.get("itemId") or "")
        except (OSError, TypeError, ValueError, OverflowError):
            continue
        if not isinstance(metadata_bvid, str) or not _BVID_PATTERN.fullmatch(metadata_bvid):
            continue
        if (bvid and bvid != metadata_bvid) or (part is not None and part != metadata_part):
            continue
        if (not bvid and path.parent.name != metadata_cid and not path.stem.startswith(metadata_cid)
                and path.stem != data.get("title")):
            continue
        bvid, part = metadata_bvid, metadata_part
        cid = metadata_cid if metadata_cid.isdecimal() else None
        break
    if not cid and bvid:
        manifest = path.parent / "source_manifest.json"
        try:
            sources = json.loads(manifest.read_text(encoding="utf-8-sig"))
            matches = [item for item in sources if isinstance(item, dict) and item.get("bvid") == bvid
                       and (part is None or str(item.get("p")) == str(part))]
            if len(matches) == 1 and str(matches[0].get("cid")).isdecimal():
                cid = str(matches[0]["cid"])
                part = int(matches[0].get("p") or 1)
        except (OSError, TypeError, ValueError):
            pass
    return {"bvid": bvid, "cid": cid, "part": part}


def fetch_bilibili_subtitles(video_url=None, bvid=None, cid=None, part=None, *, timeout=8):
    """Read an ordinary Bilibili subtitle track, retaining the part's own CID."""
    parsed = urlsplit(video_url or "")
    platform_url = parsed.hostname in {"www.bilibili.com", "m.bilibili.com", "bilibili.com"}
    match = re.search(r"/video/(BV[0-9A-Za-z]{10})(?:/|$)", parsed.path) if platform_url else None
    if match:
        if bvid and bvid != match.group(1):
            raise ValueError("B 站视频地址里的 BV 号与指定 BV 号不同")
        bvid = match.group(1)
    if platform_url and (values := parse_qs(parsed.query).get("p")):
        url_part = int(values[0])
        if part is not None and int(part) != url_part:
            raise ValueError("B 站视频地址里的分集号与指定分集号不同")
        part = url_part
    if not bvid or not _BVID_PATTERN.fullmatch(bvid):
        return []
    if part is not None and int(part) < 1:
        raise ValueError("B 站分集号须从 1 开始")
    if cid is not None and not str(cid).isdecimal():
        raise ValueError("B 站 CID 应为数字")

    prefix = "https://api.bilibili.com"
    ids = {"bvid": bvid}
    if part is not None or cid is None:
        payload = _read_bilibili_json(f"{prefix}/x/web-interface/view?{urlencode(ids)}", timeout)
        if payload.get("code") != 0:
            raise RuntimeError(f"B 站视频信息请求失败（代码 {payload.get('code')}）")
        metadata = payload.get("data") or {}
        part = int(part or 1)
        pages = metadata.get("pages") or []
        selected = next((page for page in pages if page.get("page") == part), None)
        verified = selected.get("cid") if selected else metadata.get("cid") if not pages and part == 1 else None
        if verified is None or cid is not None and str(cid) != str(verified):
            raise ValueError(f"B 站分集 P{part} 和提供的 CID 无法核对")
        cid = verified
        if metadata.get("aid"):
            ids["aid"] = metadata["aid"]
    if not str(cid).isdecimal():
        return []

    ids["cid"] = cid
    try:
        payload = _read_bilibili_json(f"{prefix}/x/player/wbi/v2?{urlencode(ids)}", timeout)
    except HTTPError as exc:
        if exc.code not in {404, 405}:
            raise
        payload = _read_bilibili_json(f"{prefix}/x/player/v2?{urlencode(ids)}", timeout)
    if payload.get("code") not in {0, -101, -404}:
        raise RuntimeError(f"B 站字幕请求失败（代码 {payload.get('code')}）")
    tracks = ((payload.get("data") or {}).get("subtitle") or {}).get("subtitles") or []
    for track in sorted(tracks, key=_track_priority):
        address = track.get("subtitle_url") or ""
        address = "https:" + address if address.startswith("//") else address
        info = urlsplit(address)
        host = info.hostname or ""
        allowed = host.endswith((".bilibili.com", ".hdslb.com", ".bilivideo.com", ".biliapi.net"))
        if info.scheme != "https" or not allowed or info.username or info.password:
            continue
        records = []
        for line in _read_bilibili_json(address, timeout).get("body", []):
            if not isinstance(line, dict):
                continue
            try:
                start, end = float(line["from"]) * 1000, float(line["to"]) * 1000
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            row = _cue(start, end, line.get("content"), BILIBILI_SOURCE,
                       language=track.get("lan"), generated=str(track.get("lan")).startswith("ai-"))
            if row:
                records.append(row)
        if records:
            return records
    return []


def _embedded_subtitles(path, start_ms, end_ms, audio_offset_ms):
    """Read ordinary text subtitle streams such as MP4 mov_text and MKV SRT."""
    records = []
    with av.open(str(path)) as media:
        streams = [stream for stream in media.streams.subtitles
                   if stream.codec_context.name in {"mov_text", "srt", "subrip", "ass", "ssa", "webvtt", "text"}]
        if not streams:
            return records
        streams.sort(key=lambda stream: not str(stream.metadata.get("language", "")).lower().startswith(
            ("zh", "chi", "zho", "cmn")))
        stream = streams[0]
        origin = (media.streams.video[0].start_time or 0) * media.streams.video[0].time_base if media.streams.video else 0
        for packet in media.demux(stream):
            if packet.pts is None:
                continue
            start = round((float(packet.pts * stream.time_base) - float(origin)) * 1000) + audio_offset_ms
            if start >= end_ms:
                break
            end = start + round(float((packet.duration or 0) * stream.time_base) * 1000)
            if end <= start_ms or end <= start:
                continue
            for item in packet.decode():
                text = getattr(item, "dialogue", b"") or getattr(item, "text", b"")
                if not text:
                    ass = getattr(item, "ass", b"")
                    text = ass.split(b",", 8)[-1] if isinstance(ass, bytes) else str(ass).split(",", 8)[-1]
                if isinstance(text, bytes):
                    text = text.decode("utf-8", errors="replace")
                text = re.sub(r"\{\\[^}]+\}", "", text).replace(r"\N", "\n").replace(r"\n", "\n")
                row = _cue(max(start, start_ms), min(end, end_ms), text, EMBEDDED_SOURCE,
                           language=stream.metadata.get("language"))
                if row:
                    records.append(row)
    return records


def _audio_slice(path, start_s, end_s):
    """Decode just the requested interval to 16 kHz mono PCM, honoring PTS."""
    if end_s <= start_s:
        return np.empty(0, dtype=np.float32)
    audio = np.zeros(round((end_s - start_s) * SAMPLE_RATE), dtype=np.float32)
    with av.open(str(path)) as media:
        if not media.streams.audio:
            return np.empty(0, dtype=np.float32)
        stream = media.streams.audio[0]
        clock = media.streams.video[0] if media.streams.video else stream
        origin = float((clock.start_time or 0) * clock.time_base)
        if start_s > 0:
            try:
                media.seek(int((origin + max(0, start_s - 0.5)) / stream.time_base), stream=stream)
            except av.error.FFmpegError:
                media.seek(0)
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=SAMPLE_RATE)
        fallback_time = None
        position = 0

        def load(frames):
            nonlocal position, fallback_time
            for frame in frames:
                frame_time = float(frame.pts * frame.time_base) - origin if frame.pts is not None else fallback_time
                if frame_time is None:
                    continue
                samples = frame.to_ndarray().ravel()
                fallback_time = frame_time + len(samples) / SAMPLE_RATE
                index = round((frame_time - start_s) * SAMPLE_RATE)
                left, right = max(0, index), min(len(audio), index + len(samples))
                if right > left:
                    audio[left:right] = samples[left - index:right - index]
                    position = max(position, right)

        for frame in media.decode(stream):
            if frame.pts is not None and float(frame.pts * frame.time_base) - origin > end_s + 0.02:
                break
            load(resampler.resample(frame))
        load(resampler.resample(None))
    return audio[:position]


@lru_cache(maxsize=2)
def _qwen_asr_model(root):
    model_files = [root / name for name in ("conv_frontend.onnx", "encoder.int8.onnx", "decoder.int8.onnx")]
    tokenizer = root / "tokenizer"
    for path in [*model_files, tokenizer / "vocab.json", tokenizer / "merges.txt"]:
        if not path.is_file():
            raise FileNotFoundError(f"Qwen3-ASR 缺少 {path}。请按 README 安装本地模型。")

    from sherpa_onnx import OfflineRecognizer

    return OfflineRecognizer.from_qwen3_asr(
        *map(str, model_files), str(tokenizer), num_threads=min(5, os.cpu_count() or 1),
        max_total_len=1024, max_new_tokens=384)


def _speech_ranges(audio):
    """Use pauses between speech sounds to time short cues without word alignment."""
    frame_size = SAMPLE_RATE // 50  # 20 ms per frame
    complete = len(audio) // frame_size * frame_size
    if not complete:
        return
    frames = audio[:complete].reshape(-1, frame_size)
    energy = np.sqrt(np.mean(frames * frames, axis=1))
    threshold = np.clip(energy.max() * 0.12, 0.0003, 0.003)
    active = np.flatnonzero(energy >= threshold)
    if not active.size:
        return
    pauses = np.flatnonzero(np.diff(active) >= 20) + 1
    smoothed = np.convolve(energy, np.ones(5) / 5, mode="same") if len(energy) >= 5 else energy
    for group in np.split(active, pauses):
        first, last = max(0, group[0] - 5), min(len(energy), group[-1] + 6)
        while last - first > 450:
            search_start = first + 300
            cut = search_start + np.argmin(smoothed[search_start:first + 450])
            yield first * frame_size, cut * frame_size
            first = cut
        yield first * frame_size, min(len(audio), last * frame_size)


def transcribe_audio(path, start_ms, end_ms, audio_offset_ms=0, *, media_rate=1.0, model_dir=None, progress=None):
    """Map audio sample zero to audio_offset_ms and scale wall time by media_rate."""
    if not isfinite(media_rate) or media_rate <= 0:
        raise ValueError("播放倍速必须为正数")
    start_ms = max(start_ms, audio_offset_ms)
    if end_ms <= start_ms:
        return []
    progress = progress or (lambda message: None)
    root = (Path(model_dir) if model_dir is not None else Path(__file__).resolve().parent / ".models")
    root = root.resolve() / ASR_MODEL_FOLDER
    records = []
    window_ms = max(1, round(60_000 * media_rate))
    for left in range(round(start_ms), round(end_ms), window_ms):
        right = min(end_ms, left + window_ms)
        audio = _audio_slice(path, (left - audio_offset_ms) / (1000 * media_rate),
                            (right - audio_offset_ms) / (1000 * media_rate))
        ranges = list(_speech_ranges(audio))
        if not ranges:
            continue
        progress(f"Qwen3-ASR 本地语音转写 {left / 1000:.1f}–{right / 1000:.1f} 秒")
        for first, last in ranges:
            with _ASR_LOCK:
                engine = _qwen_asr_model(root)
                stream = engine.create_stream()
                stream.accept_waveform(SAMPLE_RATE, audio[first:last])
                engine.decode_stream(stream)
                transcript = stream.result.text
            start = left + first / SAMPLE_RATE * 1000 * media_rate
            end = min(right, left + last / SAMPLE_RATE * 1000 * media_rate)
            row = _cue(start, end, transcript, ASR_SOURCE, generated=True)
            if row:
                records.append(row)
    return records


@lru_cache(maxsize=2)
def _easyocr_reader(model_dir, download_enabled=True):
    import easyocr
    import torch

    return easyocr.Reader(["ch_sim", "en"], gpu=torch.cuda.is_available(),
                          model_storage_directory=str(model_dir), verbose=False,
                          download_enabled=download_enabled)


def _caption_candidates(result, width, height, offset, config):
    """Group horizontally adjacent words into centered caption lines."""
    lines = []
    for box, value, score in result:
        left, right = min(p[0] for p in box), max(p[0] for p in box)
        top, bottom = min(p[1] for p in box) + offset, max(p[1] for p in box) + offset
        text = normalize(value)
        if (score < config.get("min_confidence", 0.32) or not text
                or not height * 0.011 <= bottom - top <= height * 0.13):
            continue
        polygon = [[round(float(x)), round(float(y) + offset)] for x, y in box]
        lines.append((left, right, top, bottom, {"text": value, "confidence": float(score), "polygon": polygon}))
    rows = []
    for box in sorted(lines, key=lambda item: (item[2] + item[3]) / 2):
        center = (box[2] + box[3]) / 2
        if rows and abs(rows[-1][0] - center) < (box[3] - box[2]) * 0.58:
            rows[-1][1].append(box)
        else:
            rows.append((center, [box]))
    candidates = []
    for center_y, parts in rows:
        parts.sort(key=lambda part: part[0])
        for index, part in enumerate(parts):
            if index == 0 or part[0] - parts[index - 1][1] > width * 0.055:
                candidates.append([part])
            else:
                candidates[-1].append(part)
    result = []
    for parts in candidates:
        value = " ".join(part[4]["text"] for part in parts).strip()
        left, right = parts[0][0], parts[-1][1]
        center_x = (left + right) / (2 * width)
        span = right - left
        if (len(normalize(value)) < 3 or not any(character.isalpha() for character in value)
                or span < 0.035 * width or not 0.32 <= center_x <= 0.68
                or not accepts_text(value, config)):
            continue
        top, bottom = min(p[2] for p in parts), max(p[3] for p in parts)
        average = sum(p[4]["confidence"] for p in parts) / len(parts)
        score = (0.65 * average + 1.1 * (top + bottom) / (2 * height)
                 - 1.5 * abs(center_x - 0.5) + 0.30 * min(span / width, 0.5))
        result.append((score, int(top), int(bottom), [part[4] for part in parts]))
    return sorted(result, key=lambda row: row[0], reverse=True)


def _caption_region(bounds, width, height):
    left, top, right, bottom = bounds
    return [left / width, top / height, right / width, bottom / height]


def _same_caption_band(a, b):
    height_a, height_b = a[3] - a[1], b[3] - b[1]
    center_distance = abs(a[1] + a[3] - b[1] - b[3]) / 2
    return center_distance <= max(0.025, max(height_a, height_b) * 0.50)


def _restore_outlined_captions(crop_bgr):
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    dark = cv2.morphologyEx((gray <= 115).astype(np.uint8), cv2.MORPH_CLOSE,
                            np.ones((3, 3), np.uint8))
    filled = np.pad(dark, 1)
    cv2.floodFill(filled, None, (0, 0), 2)
    core = (filled[1:-1, 1:-1] != 2) & (gray > 115)
    return np.where(core, np.clip((255 - gray.astype(np.int16)) * 255 / 140, 0, 255), 255).astype(np.uint8)


def _outlined_band(image):
    height, width = image.shape[:2]
    start = round(height * 0.80)
    portion = image[start:]
    restored = _restore_outlined_captions(portion)
    core = (restored < 100).astype(np.uint8)
    gap = max(3, round(width * 0.055))
    connected = cv2.dilate(core, np.ones((max(3, gap // 2), gap), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(connected)
    for left, top, span, tall, _ in sorted(stats[1:], key=lambda row: -row[4]):
        if not (0.07 <= span / width <= 0.90 and 5 <= tall <= height * 0.12
                and 0.38 <= (left + span / 2) / width <= 0.62):
            continue
        section = core[top:top+tall, left:left+span]
        _, _, components, _ = cv2.connectedComponentsWithStats(section)
        pieces = components[1:]
        if (sum(pieces[:, 4] >= max(6, tall * 0.35)) < 3
                or section.mean() < 0.055 or section.mean() > 0.55):
            continue
        gray = cv2.cvtColor(portion[top:top+tall, left:left+span], cv2.COLOR_BGR2GRAY)
        if np.median(gray[section != 0]) <= np.median(gray[section == 0]) + 5:
            continue
        ys, xs = np.where(section)
        return restored, _caption_region((left+xs.min(), top+ys.min()+start,
                                          left+xs.max()+1, top+ys.max()+1+start), width, height)
    return None


def subtitle_regions(image):
    """Find wide runs of bright glyphs separated by dark pixels near the player bottom."""
    width = 640
    height = round(image.shape[0] * width / image.shape[1])
    if height < 50:
        return []
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    y_start, x_start, x_end = round(height * 0.79), round(width * 0.09), round(width * 0.91)
    portion = resized[y_start:, x_start:x_end]
    gray = cv2.cvtColor(portion, cv2.COLOR_BGR2GRAY)
    if np.median(gray) > 145:
        outlined = _outlined_band(image)
        return [outlined[1]] if outlined else []
    # An outlined subtitle can be white or yellow. Both are bright with dark pixels around the letter.
    minimum = cv2.erode(gray, np.ones((5, 5), np.uint8))
    bright = ((gray >= 136) & (minimum <= 78) & (gray.astype(np.int16) - minimum >= 80)).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(bright)
    glyphs = []
    for x, y, w, h, area in stats[1:count]:
        if 5 <= h <= height * 0.058 and 2 <= w <= 50 and area >= 8 and w / h <= 4.5:
            glyphs.append((x, y, w, h))
    lines = []
    for glyph in sorted(glyphs, key=lambda box: box[1] + box[3] / 2):
        center = glyph[1] + glyph[3] / 2
        if lines and abs(lines[-1][0] - center) <= max(3, height * 0.013):
            lines[-1][1].append(glyph)
        else:
            lines.append((center, [glyph]))
    regions = []
    for _, glyphs in lines:
        glyphs.sort()
        groups = []
        for glyph in glyphs:
            if not groups or glyph[0] - (groups[-1][-1][0] + groups[-1][-1][2]) > 25:
                groups.append([])
            groups[-1].append(glyph)
        for group in groups:
            if len(group) < 5:
                continue
            left = group[0][0] + x_start
            right = max(g[0] + g[2] for g in group) + x_start
            top = min(g[1] for g in group) + y_start
            bottom = max(g[1] + g[3] for g in group) + y_start
            if (right - left < width * 0.12 or not width * 0.42 <= (left + right) / 2 <= width * 0.58
                    or (top + bottom) / 2 < height * 0.83 or bottom - top > height * 0.09):
                continue
            margin = max(3, round(height * 0.010))
            regions.append(_caption_region([max(0, left - margin), max(0, top - margin),
                                           min(width, right + margin), min(height, bottom + margin)], width, height))
    return regions


class SubtitlePipeline:
    def __init__(self, config, model_dir, reader=None, progress=None, output=None):
        self.config = {"enabled": True, "language": "auto", "sample_hz": 2, "ocr_width": 1280,
                       "max_gap_sec": 1.0, "merge_similarity": 0.83, "search_top_fraction": 0.55,
                       "ocr_max_hold_sec": 16, **config}
        self.model_dir = Path(model_dir)
        self.reader = reader
        self.progress = progress or (lambda message: None)
        self.output = Path(output) if output is not None else None
        self.interval_ms = max(50, round(1000 / self.config["sample_hz"]))
        self.merger = SubtitleMerger(self.config, self.interval_ms / 1000)
        self.observations = []
        self.examples = []
        self.diagnostics = {}
        self.ocr_calls = 0
        self.crop_count = 0
        self.last_time = None
        self.signature = self.cached = None

    def break_segment(self):
        self.merger.finish()
        self.last_time = None
        self.signature = self.cached = None

    def _recognize(self, image, offset):
        if self.reader is None:
            self.progress("加载画面文字定位与 OCR 模型")
            self.reader = _easyocr_reader(str(self.model_dir), self.config.get("ocr_download_enabled", True))
        options = dict(detail=1, paragraph=False, min_size=8, text_threshold=0.56,
                       low_text=0.35, batch_size=8, workers=0)
        result = self.reader.readtext(image[offset:], **options)
        self.ocr_calls += 1
        height, width = image.shape[:2]
        candidates = _caption_candidates(result, width, height, offset, self.config)
        candidates = [item for item in candidates if (item[1] + item[2]) / (2 * height)
                      >= self.config.get("caption_center_min", 0.82)]
        if not candidates or max(box['confidence'] for row in candidates for box in row[3]) < 0.55:
            outlined = _outlined_band(image)
            if outlined:
                restored, band = outlined
                strip_start = round(height * 0.80)
                padding = max(3, round(height * 0.008))
                line_top = max(0, round(band[1] * height) - padding - strip_start)
                line_bottom = min(len(restored), round(band[3] * height) + padding - strip_start)
                line = restored[line_top:line_bottom]
                if len(line) >= 12:
                    best_restored = []
                    for target_height in (72, 80):
                        small = cv2.resize(line, (round(width * target_height / len(line)), target_height),
                                           interpolation=cv2.INTER_CUBIC)
                        result = self.reader.readtext(small, **options)
                        self.ocr_calls += 1
                        scale = (width / small.shape[1], len(line) / small.shape[0])
                        mapped = []
                        for box, value, confidence in result:
                            points = np.asarray(box, dtype=np.float32).copy()
                            points[:, 0] *= scale[0]
                            points[:, 1] = points[:, 1] * scale[1] + strip_start + line_top
                            mapped.append((points, value, confidence))
                        restored_rows = _caption_candidates(mapped, width, height, 0, self.config)
                        restored_rows = [row for row in restored_rows
                                         if band[1] <= (row[1]+row[2])/(2*height) <= band[3]]
                        if restored_rows and (not best_restored or restored_rows[0][0] > best_restored[0][0]):
                            best_restored = restored_rows
                        if (restored_rows and max(box['confidence'] for row in restored_rows for box in row[3])
                                >= 0.40):
                            break
                    if best_restored and (not candidates or best_restored[0][0] > candidates[0][0]):
                        candidates = best_restored
        if not candidates:
            return "", 0.0, [], None
        rank, top, bottom, boxes = candidates[0]
        rows = [(top, boxes)]
        for score, row_top, row_bottom, row_boxes in candidates[1:]:
            separation = max(row_top - bottom, top - row_bottom)
            center_distance = abs(row_top + row_bottom - top - bottom) / 2
            row_height = max(bottom - top, row_bottom - row_top)
            if (0.40 * row_height <= center_distance <= 1.3 * row_height
                    and separation <= row_height * 0.7 and score >= rank - 0.25):
                rows.append((row_top, row_boxes))
                break
        boxes = [box for _, line in sorted(rows) for box in line]
        text = "\n".join(" ".join(box["text"] for box in line) for _, line in sorted(rows))
        confidence = sum(box["confidence"] for box in boxes) / len(boxes)
        points = [point for box in boxes for point in box["polygon"]]
        x_values, y_values = zip(*points)
        padding = max(4, round(height * 0.008))
        crop = [max(0, min(x_values) - padding), max(0, min(y_values) - padding),
                min(width, max(x_values) + padding), min(height, max(y_values) + padding)]
        return text, confidence, boxes, crop

    def _add_observation(self, time_ms, text, confidence, boxes):
        active = self.merger.active
        time_sec = time_ms / 1000
        if active and text and time_sec - active["last_seen_sec"] <= self.config["max_gap_sec"]:
            old_lines, new_lines = active["text"].splitlines(), text.splitlines()
            if len(old_lines) != len(new_lines):
                single, multi = (old_lines, new_lines) if len(old_lines) == 1 else (new_lines, old_lines)
                if len(single) == 1 and any(same_numbers(single[0], line)
                                             and similarity(single[0], line) >= self.config["merge_similarity"]
                                             for line in multi):
                    if len(old_lines) == 1:
                        active.update(text=text, confidence=confidence, boxes=boxes)
                        active.pop("image", None)
                        active.pop("region", None)
                    else:
                        active["last_seen_sec"] = time_sec
                        active["end_ms"] = time_ms + self.interval_ms
                        active["observations"] += 1
                        return False
        self.merger.add(time_sec, text, confidence, boxes)
        return True

    def observe(self, time_ms, image):
        """Inspect a BGR frame when due, ordered within the current viewing segment."""
        if not self.config["enabled"] or "ocr_error" in self.diagnostics:
            return None
        time_ms = round(time_ms)
        if self.last_time is not None:
            if time_ms < self.last_time:
                self.break_segment()
            elif time_ms - self.last_time < self.interval_ms - 32:
                return None
            elif time_ms - self.last_time > max(self.interval_ms * 3, 1600):
                self.break_segment()
        self.last_time = time_ms
        height, width = image.shape[:2]
        maximum = self.config["ocr_width"]
        if width > maximum:
            image = cv2.resize(image, (maximum, round(height * maximum / width)), interpolation=cv2.INTER_AREA)
            height, width = image.shape[:2]
        offset = round(height * max(self.config["search_top_fraction"], 0.72))
        offset = min(max(offset, 0), height - 1)
        probe = cv2.resize(cv2.cvtColor(image[offset:], cv2.COLOR_BGR2GRAY), (320, 96),
                           interpolation=cv2.INTER_AREA)
        cached = (self.signature is not None
                  and float(cv2.absdiff(probe, self.signature).mean()) <= self.config.get("cache_pixel_delta", 0.65))
        if not cached:
            try:
                with _OCR_LOCK:
                    self.cached = self._recognize(image, offset)
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                self.diagnostics["ocr_error"] = str(exc)
                self.break_segment()
                return None
            self.signature = probe
        text, confidence, boxes, crop = self.cached
        complete = self._add_observation(time_ms, text, confidence, boxes)
        observation = {"time_ms": time_ms, "text": text, "confidence": confidence, "boxes": boxes,
                       "cached": cached, "region": crop, "rows": len(text.splitlines()),
                       "region_norm": _caption_region(crop, width, height) if crop else None}
        self.observations.append(observation)
        active = self.merger.active
        if active and crop and text and complete:
            active["region_norm"] = observation["region_norm"]
        if (self.output and crop and text and complete and active and active["observations"] >= 2
                and active["confidence"] >= self.config.get("reliable_confidence", 0.45)
                and confidence >= active["confidence"] - 0.05 and "image" not in active):
            left, top, right, bottom = crop
            self.crop_count += 1
            relative = f"subtitle_debug/cue_{self.crop_count:05d}_{active['start_ms']:09d}.jpg"
            save_image(self.output / relative, image[top:bottom, left:right])
            active.update(image=relative, region=crop)
        if (self.output and crop and len(self.examples) < 8 and not cached
                and all(similarity(example["text"], text) < self.config["merge_similarity"] for example in self.examples)):
            left, top, right, bottom = crop
            region = image[top:bottom, left:right]
            name = f"subtitle_debug/{len(self.examples) + 1:02d}_{time_ms:09d}"
            save_image(self.output / f"{name}_roi.jpg", region)
            save_image(self.output / f"{name}_edges.png", cv2.Canny(cv2.cvtColor(region, cv2.COLOR_BGR2GRAY), 40, 120))
            self.examples.append({"time_ms": time_ms, "text": text, "image": f"{name}_roi.jpg",
                                  "edges": f"{name}_edges.png"})
        return observation

    def snapshot(self, intervals=None):
        candidates = [*self.merger.records]
        if self.merger.active:
            candidates.append(self.merger.active)
        records = []
        for candidate in candidates:
            duration = candidate["end_ms"] - candidate["start_ms"]
            if (candidate["observations"] < 2 or duration > self.config["ocr_max_hold_sec"] * 1000
                    or candidate["confidence"] < self.config.get("reliable_confidence", 0.45)):
                continue
            row = {key: value for key, value in candidate.items() if key != "last_seen_sec"}
            row["source"] = OCR_SOURCE
            records.append(_tag_language(row))
        records = _restrict_cues(records, _merge_intervals(intervals) if intervals is not None else None)
        # Require nearby changing text in a consistent band. A slide footer persists, and isolated chalk is sparse.
        trusted = []
        for index, row in enumerate(records):
            region = row.get("region_norm")
            neighbor = next((other for other in records[max(index - 5, 0):index + 6]
                             if other is not row and other.get("region_norm")
                             and other["start_ms"] < row["end_ms"] + 6000
                             and other["end_ms"] > row["start_ms"] - 6000
                             and _same_caption_band(region, other["region_norm"])
                             and normalize(other["text"]) != normalize(row["text"])), None) if region else None
            if neighbor or (row["confidence"] >= 0.78 and row.get("language_lines") and len(row["language_lines"]) > 1):
                trusted.append(row)
        return trusted

    def finish(self, *, platform_cues=(), audio_sources=(), asr_cues=(), asr_intervals=(), video_url=None,
               bvid=None, cid=None, part=None, intervals=None, output=None):
        """Keep three original tracks and the independent speech track, then select primary cues."""
        self.merger.finish()
        if intervals is not None:
            intervals = _merge_intervals(intervals)
        if output is not None:
            self.output = Path(output)
        if self.output:
            self.output.mkdir(parents=True, exist_ok=True)
            (self.output / "subtitle_observations.json").write_text(
                json.dumps(self.observations, ensure_ascii=False, indent=2), encoding="utf-8")
        audio_sources = list(audio_sources)
        tracks = {source: [] for source in SUBTITLE_PRIORITY}
        if self.config["enabled"] and intervals != []:
            tracks[OCR_SOURCE] = self.snapshot(intervals)
            for path, start, end, offset, *_ in audio_sources:
                try:
                    tracks[EMBEDDED_SOURCE].extend(_embedded_subtitles(path, start, end, offset))
                except (OSError, av.error.FFmpegError, ValueError) as exc:
                    self.diagnostics["embedded_subtitle_error"] = str(exc)
            tracks[BILIBILI_SOURCE] = [row for data in platform_cues if isinstance(data, dict)
                                      if (row := _cue(data.get("start_ms"), data.get("end_ms"), data.get("text"),
                                                      BILIBILI_SOURCE, language=data.get("language"),
                                                      generated=data.get("generated", False))) is not None]
            if not tracks[BILIBILI_SOURCE] and self.config.get("bilibili_enabled", True):
                try:
                    tracks[BILIBILI_SOURCE] = fetch_bilibili_subtitles(video_url, bvid, cid, part)
                except (OSError, HTTPError, RuntimeError, ValueError) as exc:
                    self.diagnostics["bilibili_error"] = str(exc)
        asr_processed = _merge_intervals(asr_intervals)
        if intervals is not None:
            asr_processed = _merge_intervals([(max(start, left), min(end, right))
                                              for start, end in asr_processed for left, right in intervals])
        if self.config["enabled"] and intervals != [] and self.config.get("asr_enabled", True):
            speech = list(asr_cues)
            audios = []
            for path, start, end, offset, *rates in audio_sources:
                media_rate = rates[0] if rates else 1.0
                limits = intervals if intervals is not None else [(start, end)]
                for left, right in limits:
                    left, right = max(left, start, offset), min(right, end)
                    if right > left:
                        audios.append((left, right, path, offset, media_rate))
            for left, right, path, offset, rate in sorted(audios, key=lambda row: (row[0], -row[1])):
                for start, end in _uncovered(left, right, asr_processed):
                    try:
                        speech.extend(transcribe_audio(path, start, end, offset, media_rate=rate,
                                                       model_dir=self.model_dir, progress=self.progress))
                    except (ImportError, OSError, RuntimeError, ValueError) as exc:
                        self.diagnostics.setdefault("asr_errors", []).append(
                            {"start_ms": start, "end_ms": end, "message": str(exc)})
                    else:
                        asr_processed = _merge_intervals([*asr_processed, (start, end)])
            tracks[ASR_SOURCE] = speech
        tracks = {source: _restrict_cues([_tag_language(row) for row in track], intervals)
                  for source, track in tracks.items()}
        tracks[ASR_SOURCE] = _deduplicate_speech(tracks[ASR_SOURCE])
        records = _primary_cues(tracks)
        main_sources = [source for source in SUBTITLE_PRIORITY if any(row["source"] == source for row in records)]
        source = main_sources[0] if len(main_sources) == 1 else "mixed" if main_sources else None
        status = "completed" if records else "unavailable" if self.config["enabled"] else "disabled"
        engines = {OCR_SOURCE: "EasyOCR", BILIBILI_SOURCE: "Bilibili", ASR_SOURCE: "Qwen3-ASR 0.6B INT8",
                   EMBEDDED_SOURCE: "Media subtitle track"}
        details = {"status": status, "source": source, "sources": main_sources, "engine": engines.get(source),
                   "language": next((row["language"] for row in records if row.get("language")),
                                    self.config["language"]), "ocr_calls": self.ocr_calls,
                   "source_counts": {source: len(track) for source, track in tracks.items()},
                   "asr_processed_intervals_ms": asr_processed, "roi_examples": self.examples,
                   "sampling_interval_ms": self.interval_ms, "diagnostics": self.diagnostics}
        details["speech_transcript"] = tracks.pop(ASR_SOURCE)
        details["subtitle_tracks"] = tracks
        return records, details

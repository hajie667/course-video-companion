"""Canny/morphology locates text rows; pretrained OCR reads their original pixels."""

# SequenceMatcher 用于比较相邻采样点的字幕文字是否相似。
from difflib import SequenceMatcher
# json 用于保存每次字幕检测的详细观测记录。
import json
# Path 用于写出SRT等结果文件。
from pathlib import Path
# re 用于清理文字和统计中文、数字内容。
import re

# OpenCV 负责灰度化、模糊、边缘和形态学处理。
import cv2
# NumPy 用于数组运算、像素差和统计置信度。
import numpy as np

# save_image 用于保存字幕区域调试图。
from video import save_image


def normalize(text):
    # 去掉标点、空白和下划线，并统一为小写，减少格式差异的影响。
    return re.sub(r"[\W_]+", "", text, flags=re.UNICODE).lower()


def similarity(a, b):
    # 先对两段文字做归一化处理。
    a, b = normalize(a), normalize(b)
    # 只有两段文字都非空时才计算编辑相似度。
    return SequenceMatcher(None, a, b).ratio() if a and b else 0.0


def same_numbers(a, b):
    # 比较两段字幕中的数字序列，避免把不同时间、分数等内容误合并。
    return re.findall(r"\d+(?:\.\d+)?", a) == re.findall(r"\d+(?:\.\d+)?", b)


def accepts_text(value, config):
    # 非中文模式下直接接受OCR文字，允许中英文混合结果。
    if config["language"] != "zh":
        return True
    # 统计汉字和拉丁字母数量，用于中文字幕过滤。
    han = len(re.findall(r"[\u4e00-\u9fff]", value))
    latin = len(re.findall(r"[A-Za-z]", value))
    # 中文数量和中文占比都达到配置阈值时才保留。
    return (han >= config.get("min_han_chars", 2)
            and han / max(han + latin, 1) >= config.get("min_han_fraction", 0.35))


def centered(boxes, width, config):
    # 没有任何OCR框时，无法判断字幕是否位于中心区域。
    if not boxes:
        return False
    # 找出所有文字框的最左、最右坐标。
    left = min(point[0] for box in boxes for point in box["polygon"])
    right = max(point[0] for box in boxes for point in box["polygon"])
    # center_x_range 是允许字幕水平中心位置的归一化范围。
    low, high = config.get("center_x_range", [0, 1])
    # 判断文字整体中心是否落在允许范围内。
    center_ok = low <= (left + right) / (2 * width) <= high
    # 判断文字横向宽度是否达到最小比例，过滤零散误检。
    span_ok = (right - left) / width >= config.get("min_width_fraction", 0.0)
    # 同时满足中心位置和横向跨度条件才通过。
    return center_ok and span_ok


def text_rows(image, config):
    # 读取图像高度和宽度，用于把归一化ROI换算成像素坐标。
    h, w = image.shape[:2]
    # roi 格式为归一化的[x0,y0,x1,y1]。
    x0, y0, x1, y1 = config["roi"]
    # 计算ROI左上角像素坐标。
    origin = round(x0 * w), round(y0 * h)
    # 裁剪底部字幕候选区域。
    crop = image[origin[1]:round(y1 * h), origin[0]:round(x1 * w)]
    # 转灰度，减少颜色对边缘检测的影响。
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # 轻度高斯模糊，抑制噪声和压缩颗粒。
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    # Canny提取字幕笔画形成的强边缘。
    edges = cv2.Canny(gray, config["canny_low"], config["canny_high"])
    # 横向闭运算连接同一文字行中的断裂边缘。
    connected = cv2.morphologyEx(edges, cv2.MORPH_CLOSE,
                               cv2.getStructuringElement(cv2.MORPH_RECT, (config["join_width"], 3)))
    # 统计每一行的边缘像素数，达到阈值的行视为“活跃行”。
    active = np.count_nonzero(connected, axis=1) >= config["min_row_edge_pixels"]
    # groups 保存连续活跃行的上下边界；first 记录当前组起点。
    groups, first = [], None
    # 在末尾额外拼接一个False，确保最后一组能被关闭。
    for y, on in enumerate(np.r_[active, False]):
        # 活跃行组刚开始时记录起点。
        if on and first is None:
            first = y
        # 活跃状态结束时，根据最小高度保存一组字幕行。
        elif not on and first is not None:
            if y - first >= config["min_row_height"]:
                # 加padding扩大OCR输入区域，同时限制在ROI范围内。
                groups.append((max(0, first - config["padding"]),
                               min(crop.shape[0], y + config["padding"])))
            # 重置，等待下一组连续行。
            first = None
    # Join nearby fragments of a single line; keep Chinese and English rows separate.
    # 合并间距很小的相邻片段，减少同一字幕行被拆成多个框的情况。
    merged = []
    # 依次检查检测到的每一组行。
    for a, b in groups:
        # 与上一组距离足够近时扩展上一组的下边界。
        if merged and a <= merged[-1][1] + config["row_merge_gap"]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        # 否则创建新的字幕行区域。
        else:
            merged.append((a, b))
    # 返回ROI图、边缘图、行坐标和ROI在原图中的偏移量。
    return crop, edges, merged, origin


class SubtitleMerger:
    def __init__(self, config, interval):
        # 保存合并参数和采样间隔。
        self.config = config
        self.interval = interval
        # active 是当前正在持续显示的字幕记录。
        self.active = None
        # records 保存已经结束的字幕记录。
        self.records = []

    def finish(self):
        # 如果存在活动字幕，将其移入最终列表并清空活动状态。
        if self.active:
            self.records.append(self.active)
            self.active = None

    def add(self, time, text, confidence, boxes):
        # 没识别到字幕时，超过最大间隔就结束当前字幕。
        if not text:
            if self.active and time - self.active["last_seen_sec"] > self.config["max_gap_sec"]:
                self.finish()
            return
        # 文字相似、数字一致且间隔足够小时，视为同一条持续字幕。
        if self.active and (time - self.active["last_seen_sec"] <= self.config["max_gap_sec"]
                            and same_numbers(text, self.active["text"])
                            and similarity(text, self.active["text"]) >= self.config["merge_similarity"]):
            # 延长字幕结束时间到当前采样间隔之后。
            self.active["end_ms"] = round((time + self.interval) * 1000)
            # 更新最后一次看到该字幕的时间和观察次数。
            self.active["last_seen_sec"] = time
            self.active["observations"] += 1
            # 如果当前置信度更高，用当前文字和框替换旧结果。
            if confidence > self.active["confidence"]:
                self.active.update(text=text, confidence=confidence, boxes=boxes)
            return
        # 当前文字与活动字幕不匹配，先结束旧字幕。
        self.finish()
        # 新建一条字幕记录，初始结束时间覆盖一个采样间隔。
        self.active = {"start_ms": round(time * 1000), "end_ms": round((time + self.interval) * 1000),
                       "last_seen_sec": time, "text": text, "confidence": confidence,
                       "observations": 1, "boxes": boxes, "source": "burned_in_edge_roi_easyocr"}


def run_subtitles(video, start, end, config, output, model_dir, reader, progress):
    # 配置关闭字幕时直接返回状态，不加载OCR模型。
    if not config["enabled"]:
        return [], {"status": "disabled_no_confirmed_burned_in_subtitles", "ocr_calls": 0}
    # 没有传入OCR阅读器时，在首次运行时加载EasyOCR模型。
    if reader is None:
        # 延迟导入，允许只做关键帧时不依赖OCR环境。
        import easyocr
        import torch
        # 提示用户模型可能需要下载。
        progress("加载中英文 OCR 模型（首次运行会下载模型）")
        # 创建中英文识别器；有CUDA时使用GPU，否则使用CPU。
        reader = easyocr.Reader(["ch_sim", "en"], gpu=torch.cuda.is_available(),
                                model_storage_directory=str(model_dir), verbose=False)
    # 用采样间隔初始化字幕合并器。
    merger = SubtitleMerger(config, 1 / config["sample_hz"])
    # observations保存逐采样点结果；calls统计实际OCR调用次数。
    observations, calls, previous_signature, previous_result = [], 0, None, None
    # roi_examples收集少量调试图，供报告展示。
    roi_examples = []
    # 按字幕配置的采样频率读取视频，并使用ocr_width控制图像宽度。
    for index, (time, image) in enumerate(video.samples(start, end, config["sample_hz"], config["ocr_width"])):
        # 通过边缘和形态学定位当前图像中的字幕行。
        crop, edges, rows, origin = text_rows(image, config)
        # 将ROI灰度图缩小为固定尺寸，作为缓存判断用的图像签名。
        signature = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (320, 32), interpolation=cv2.INTER_AREA)
        # ROI变化很小时复用上一采样点OCR结果，减少模型调用。
        unchanged = (previous_signature is not None
                     and np.mean(cv2.absdiff(signature, previous_signature)) <= config["cache_pixel_delta"])
        # 初始化过滤后的文字框和全部原始框。
        boxes, raw_boxes = [], []
        # ROI未明显变化时直接使用缓存结果。
        if unchanged:
            text, confidence, boxes, raw_boxes = previous_result
        # ROI发生变化时，针对每个候选文字行调用OCR。
        else:
            # parts保存通过过滤的文字及其置信度。
            parts = []
            # 逐行识别字幕区域。
            for top, bottom in rows:
                # Recognition receives the unthresholded crop; edge masks only locate it.
                # OCR输入使用原始彩色裁剪图，边缘图只负责定位而不替代文字像素。
                results = reader.readtext(crop[top:bottom], detail=1, paragraph=False,
                                          min_size=5, text_threshold=0.5, low_text=0.3,
                                          contrast_ths=0.1, batch_size=8, workers=0)
                # 每调用一次OCR，计数加一。
                calls += 1
                # 识别结果按文字框左边缘排序，使拼接后的字幕保持阅读顺序。
                line = []
                for box, value, score in sorted(results, key=lambda row: min(p[0] for p in row[0])):
                    # 将ROI内坐标转换回输入图像坐标。
                    absolute = [[round(float(x) + origin[0]), round(float(y) + top + origin[1])]
                                for x, y in box]
                    # raw_boxes保留未经置信度和语言过滤的原始OCR结果。
                    raw_boxes.append({"text": value, "confidence": float(score), "polygon": absolute})
                    # 置信度过低的结果直接丢弃。
                    if score < config["min_confidence"]:
                        continue
                    # 中文模式下过滤中文数量或占比不足的结果。
                    if not accepts_text(value, config):
                        continue
                    # 保存通过过滤的文字框，并加入当前行文字列表。
                    boxes.append({"text": value, "confidence": float(score), "polygon": absolute})
                    line.append((value, float(score)))
                # 当前行存在有效文字时加入总文字片段。
                if line:
                    parts.extend(line)
            # 所有文字框必须位于配置的中心和宽度范围内，否则清空本次识别。
            if not centered(boxes, image.shape[1], config):
                parts, boxes = [], []
            # 按识别顺序拼接各行文字。
            text = " ".join(value for value, _ in parts).strip()
            # 用有效片段的平均值作为整条字幕置信度。
            confidence = float(np.mean([score for _, score in parts])) if parts else 0.0
            # 缓存当前签名和OCR结果，供下一采样点复用。
            previous_signature, previous_result = signature, (text, confidence, boxes, raw_boxes)
        # 将当前采样点的字幕加入跨帧合并器。
        merger.add(time, text, confidence, boxes)
        # 保存逐采样点的字幕文字、置信度、框和是否使用缓存。
        observations.append({"time_ms": round(time * 1000), "text": text, "confidence": confidence,
                             "cached": bool(unchanged), "rows": len(rows), "boxes": boxes,
                             "raw_ocr": raw_boxes if not unchanged else []})
        # 收集最多8个文字变化明显的字幕调试样例。
        if (len(roi_examples) < 8 and text and not unchanged
                and (not roi_examples or similarity(text, roi_examples[-1]["text"]) < config["merge_similarity"])):
            # 用时间戳命名该样例的文件夹前缀。
            name = f"subtitle_debug/{round(time * 1000):09d}"
            # 在ROI副本上绘制检测到的字幕行矩形框。
            overlay = crop.copy()
            for top, bottom in rows:
                cv2.rectangle(overlay, (0, top), (crop.shape[1] - 1, bottom - 1), (0, 170, 255), 2)
            # 保存带框ROI和边缘图，方便查看定位效果。
            save_image(output / f"{name}_roi.jpg", overlay)
            save_image(output / f"{name}_edges.png", edges)
            # 记录调试图片相对路径和识别文字。
            roi_examples.append({"time_ms": round(time * 1000), "image": f"{name}_roi.jpg",
                                 "edges": f"{name}_edges.png", "text": text})
        # 每60个采样点报告一次字幕处理进度。
        if index % 60 == 0:
            progress(f"字幕：{time:.1f}/{end:.1f} 秒，OCR 已调用 {calls} 次")
    # 视频范围结束后，把仍然活动的字幕写入结果列表。
    merger.finish()
    # 修正最后一条字幕的结束时间不超过分析范围，并删除内部字段。
    for record in merger.records:
        record["end_ms"] = min(record["end_ms"], round(end * 1000))
        del record["last_seen_sec"]
    # 保存逐采样点OCR观测，便于调试过滤和合并过程。
    (output / "subtitle_observations.json").write_text(json.dumps(observations, ensure_ascii=False, indent=2), encoding="utf-8")
    # 返回合并后的字幕，以及OCR引擎、调用次数和调试样例等摘要信息。
    return merger.records, {"status": "completed", "ocr_calls": calls, "engine": "EasyOCR",
                            "language": config["language"], "roi_examples": roi_examples,
                            "sampling_interval_ms": round(1000 / config["sample_hz"]),
                            "box_coordinate_space": f"decoded image resized to width <= {config['ocr_width']}"}


def write_srt(path, subtitles):
    # 将毫秒转换成SRT要求的“时:分:秒,毫秒”格式。
    def stamp(ms):
        # 依次拆分出秒、毫秒，再拆分分钟和小时。
        seconds, milliseconds = divmod(ms, 1000)
        minutes, seconds = divmod(seconds, 60)
        hours, minutes = divmod(minutes, 60)
        # 按两位时分秒、三位毫秒输出。
        return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"
    # lines保存每一条字幕的SRT文本块。
    lines = []
    # SRT序号从1开始。
    for index, row in enumerate(subtitles, 1):
        # 依次写入序号、时间范围和字幕内容。
        lines.append(f"{index}\n{stamp(row['start_ms'])} --> {stamp(row['end_ms'])}\n{row['text']}\n")
    # 用空行分隔字幕块并写入UTF-8文本文件。
    Path(path).write_text("\n".join(lines), encoding="utf-8")

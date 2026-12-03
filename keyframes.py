"""Fuse signals, accumulate slow changes, then choose before/after representatives."""

# deque 用于保存最近一小段时间内的采样帧，便于回看变化前的稳定画面。
from collections import deque
# csv 用于把每个采样点的检测分数写入调试表格。
import csv
# Path 用于构造跨平台的输出路径。
from pathlib import Path

# OpenCV 用来计算两张调试图之间的像素差。
import cv2

# describe 提取单帧特征，compare 比较两帧特征是否发生了明显变化。
from features import compare, describe
# save_image 负责保存图片，并兼容 Windows 中文路径。
from video import save_image


def run_keyframes(video, start, end, config, output, progress):
    # events 保存最终确认的关键帧事件；records 保存每个采样点的原始分数。
    events = []
    records = []
    # recent 保存变化发生前的短时间窗口，用来选择“变化前”代表帧。
    recent = deque()
    # anchor 是上一个已确认事件后的稳定锚点；previous 是上一采样帧；pending 是待确认事件。
    anchor = previous = pending = None
    # last_commit 记录上一次提交事件的时间，用于限制事件最小间隔。
    last_commit = start
    # interval 是相邻采样点理论上的时间间隔。
    interval = 1 / config["sample_hz"]
    # samples 统计实际处理过的采样帧数量。
    samples = 0

    def emit(before, after, trigger_time, metrics, selection):
        # 事件编号从 K0000 开始，便于文件名排序和后续引用。
        event_id = f"K{len(events):04d}"
        # images 保存变化前、变化后图片的元数据。
        images = {}
        # 分别处理变化前和变化后的代表帧。
        for label, sample in [("before", before), ("after", after)]:
            # 根据分析采样帧的时间重新读取原始分辨率截图。
            actual, original = video.snapshot(sample["time"])
            # 图片路径包含事件编号、前后标签和毫秒时间戳。
            relative = f"frames/{event_id}_{label}_{round(actual * 1000):09d}.jpg"
            # 保存原始分辨率图片，而不是分析阶段缩放后的图片。
            save_image(output / relative, original)
            # 记录实际截图时间、清晰度和相邻运动分数。
            images[label] = {"time_ms": round(actual * 1000), "image": relative,
                             "sharpness": round(sample["feature"].sharpness, 3),
                             "motion_score": round(sample["motion"], 4)}
        # 保存变化前后的边缘图，帮助检查边缘检测是否合理。
        save_image(output / f"debug/{event_id}_before_edges.png", before["feature"].edges)
        save_image(output / f"debug/{event_id}_after_edges.png", after["feature"].edges)
        # 保存两张灰度图的绝对差异图，直观显示变化区域。
        save_image(output / f"debug/{event_id}_difference.png",
                   cv2.absdiff(before["feature"].gray, after["feature"].gray))
        # 将检测时间、选择方式、分数和图片信息加入最终事件列表。
        events.append({"id": event_id, "trigger_ms": round(trigger_time * 1000),
                       "change_start_ms": round(before["time"] * 1000),
                       "change_end_ms": round(after["time"] * 1000),
                       "selection": selection, "metrics": metrics, **images})

    # 按指定频率读取[start, end]范围内的采样帧；analysis_width控制分析图宽度。
    for time, image in video.samples(start, end, config["sample_hz"], config["analysis_width"]):
        # 从当前图像计算灰度、颜色、边缘和清晰度等特征。
        feature = describe(image, config)
        # 每成功处理一帧，样本计数加一。
        samples += 1
        # 第一帧没有上一帧可比较，因此直接作为初始锚点和初始事件。
        if previous is None:
            # 初始帧的运动分数定义为0，表示没有可比较的前一帧。
            current = {"time": time, "feature": feature, "motion": 0.0}
            # 保存初始画面，便于后续结果中知道视频从什么画面开始。
            emit(current, current, time, {"score": 0, "signals": ["initial"]}, "initial")
            # 初始画面同时成为比较上一帧和长期锚点。
            anchor = previous = current
            # 将初始帧放入变化前候选窗口。
            recent.append(current)
            # 跳过本次循环后面的相邻帧比较逻辑。
            continue
        # 比较上一采样帧和当前帧，检测短期突变或运动。
        adjacent = compare(previous["feature"], feature, config)
        # 比较上一个稳定锚点和当前帧，检测累计的长期变化。
        accumulated = compare(anchor["feature"], feature, config)
        # 当前帧的motion使用相邻帧比较分数，用于挑选稳定代表帧。
        current = {"time": time, "feature": feature, "motion": adjacent["score"]}
        # 保存当前采样点的时间、边缘数、清晰度、各类分数和是否触发。
        record = {"time_ms": round(time * 1000), "edge_pixels": feature.edge_count,
                  "sharpness": feature.sharpness, "adjacent_score": adjacent["score"],
                  **{key: value for key, value in accumulated.items() if key not in ("signals", "trigger")},
                  "trigger": int(accumulated["trigger"] or adjacent["trigger"])}
        # 将这一行调试记录加入CSV数据列表。
        records.append(record)
        # 没有待确认事件且距离上次提交足够远时，才允许创建新的候选事件。
        if pending is None and time - last_commit >= config["min_event_gap_sec"]:
            # 累计比较或相邻比较任一触发，就认为可能发生了画面变化。
            if accumulated["trigger"] or adjacent["trigger"]:
                # Prefer recent low-motion images, rather than a mixed transition frame.
                # 在最近窗口里选择运动较小且清晰度较高的帧作为变化前画面。
                before = min(recent, key=lambda row: row["motion"] - min(row["feature"].sharpness / 1000, 0.15))
                # 使用分数较高的比较结果作为这次事件的指标来源。
                metrics = accumulated if accumulated["score"] >= adjacent["score"] else adjacent
                # 建立待确认事件，后续等待画面稳定或达到超时上限。
                pending = {"before": before, "time": time, "metrics": metrics, "candidates": [], "stable": 0}
        # 如果存在待确认事件，就把当前帧加入过渡候选列表。
        if pending is not None:
            # 保存当前帧，后面从候选帧中选变化后的代表帧。
            pending["candidates"].append(current)
            # 相邻分数低于稳定阈值时累计稳定帧，否则清零重新等待。
            pending["stable"] = pending["stable"] + 1 if adjacent["score"] <= config["stable_score"] else 0
            # 达到稳定帧数量后，认为过渡已经结束。
            settled = pending["stable"] >= config["stable_samples"]
            # 过渡持续超过最大时间时，即使未稳定也强制结束等待。
            timeout = time - pending["time"] >= config["max_transition_sec"]
            # 稳定或超时任一条件成立，就选择变化后的代表帧并验证。
            if settled or timeout:
                # 稳定时跳过触发点附近的帧，避免把过渡中的画面当成结果。
                eligible = [row for row in pending["candidates"]
                            if row["time"] >= pending["time"] + interval]
                # 稳定时取最新帧；超时时取窗口内运动最小且较清晰的帧。
                after = (current if settled else min(eligible or [current],
                         key=lambda row: row["motion"] - min(row["feature"].sharpness / 1000, 0.15)))
                # 再次将变化后帧与旧锚点比较，确认变化是持久的。
                retained = compare(anchor["feature"], after["feature"], config)
                # A transient cursor/flash returning to the old state is not a persistent change.
                # 只有持久变化仍然触发时，才真正写入关键帧事件。
                if retained["trigger"]:
                    # 保存事件，并标记代表帧的选择方式。
                    emit(pending["before"], after, pending["time"], pending["metrics"],
                         "stable" if settled else "least_motion_in_window")
                    # 新的变化后画面成为下一阶段的稳定锚点。
                    anchor = after
                    # 记录提交时间，限制连续事件的最小间隔。
                    last_commit = time
                # 无论是否保留，都结束当前待确认状态。
                pending = None
        # 当前帧加入最近窗口，供后续事件选择变化前代表帧。
        recent.append(current)
        # 删除超出变化前窗口时长的旧帧。
        while recent and time - recent[0]["time"] > config["before_window_sec"]:
            recent.popleft()
        # 当前帧成为下一次相邻比较的上一帧。
        previous = current
        # 每处理120帧向界面报告一次进度，避免频繁输出。
        if samples % 120 == 0:
            progress(f"关键帧：{time:.1f}/{end:.1f} 秒，已保留 {len(events)} 组")
    # 视频范围结束时，如果仍有待确认事件，用最后一帧做一次收尾确认。
    if pending and previous and compare(anchor["feature"], previous["feature"], config)["trigger"]:
        # 将未完成的末尾变化标记为end_of_range事件。
        emit(pending["before"], previous, pending["time"], pending["metrics"], "end_of_range")
    # 有采样记录时写出分数表，便于调参和排查误检。
    if records:
        # 使用UTF-8带BOM编码，方便Windows表格软件正确显示中文。
        with (output / "scores.csv").open("w", encoding="utf-8-sig", newline="") as file:
            # 表头使用第一条记录的字段顺序。
            writer = csv.DictWriter(file, fieldnames=list(records[0]))
            # 写入CSV表头。
            writer.writeheader()
            # 写入所有采样点的检测数据。
            writer.writerows(records)
    # 返回事件列表和采样数量，供主流程写入result.json。
    return events, samples

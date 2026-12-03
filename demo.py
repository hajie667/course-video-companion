"""Analyze a local course video using the same pipeline as live playback."""

# argparse 解析命令行参数，让用户选择模板、视频、时间范围和输出位置。
import argparse
# deepcopy 用于为每个模板复制一份独立配置，避免修改原配置对象。
from copy import deepcopy
# datetime 用于生成带时间的本次运行目录名。
from datetime import datetime
# json 用于读取配置并写出结果摘要。
import json
# Path 用于处理配置、视频和输出目录路径。
from pathlib import Path
# time 用于统计整次处理耗时。
import time

# OpenCV 用于设置全局线程数。
import cv2

# 调用关键帧检测主函数。
from keyframes import run_keyframes
# 生成HTML报告。
from report import write_report
# 调用字幕检测并写出SRT字幕文件。
from subtitles import run_subtitles, write_srt
from subtitle_text import simplify_subtitle_output
# Video 封装视频解码、采样、截图和视频信息读取。
from video import Video

# ROOT 是当前脚本所在的项目目录，用来定位默认配置和模型目录。
ROOT = Path(__file__).resolve().parent


def validate(config):
    # 取出关键帧和字幕两部分配置，后续分别检查。
    k, s = config["keyframes"], config["subtitles"]
    # 两种采样频率都必须为正数，否则无法按时间采样。
    if k["sample_hz"] <= 0 or s["sample_hz"] <= 0:
        raise ValueError("采样频率必须大于零。")
    # 高斯模糊核必须是大于等于1的奇数，才能以某个像素为中心对称。
    if k["blur_kernel"] < 1 or k["blur_kernel"] % 2 == 0:
        raise ValueError("blur_kernel 必须是正奇数。")
    # 所有关键帧检测阈值必须为正数。
    if any(value <= 0 for value in k["thresholds"].values()):
        raise ValueError("检测阈值必须大于零。")
    # 权重和阈值必须针对同一组信号，且权重总和不能为零。
    if set(k["weights"]) != set(k["thresholds"]) or sum(k["weights"].values()) <= 0:
        raise ValueError("权重和阈值必须包含相同信号，权重总和必须大于零。")
    # 不允许使用负权重，避免综合分数方向混乱。
    if any(value < 0 for value in k["weights"].values()):
        raise ValueError("权重不能为负数。")
    # 检查字幕ROI和关键帧忽略区域是否都是合法的归一化矩形。
    for region in [s["roi"], *k["ignore_regions"]]:
        # 区域格式是[x0,y0,x1,y1]。
        x0, y0, x1, y1 = region
        # 左上角必须在右下角之前，并且所有坐标位于0到1之间。
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError("区域必须是 [x0,y0,x1,y1]，坐标归一化到 0–1。")


def resolve_identity(config, detected, args):
    """Keep part numbers and CIDs together when a CLI override changes the source."""
    keys = ("bvid", "cid", "part")
    identity = {k:config.get(k) for k in keys}
    if all(not identity[k] or not detected.get(k) or str(identity[k]) == str(detected[k]) for k in keys):
        identity = {k: identity[k] or detected.get(k) for k in keys}
    if args.bvid and args.bvid != identity["bvid"]:
        identity = dict.fromkeys(keys)
    if args.part is not None and args.part != identity["part"]:
        identity["cid"] = None
    if args.cid and str(args.cid) != str(identity["cid"]):
        identity["part"] = None
    return {k: getattr(args, k) if getattr(args, k) is not None else identity[k] for k in keys}


def main():
    # 创建命令行解析器并描述程序用途。
    parser = argparse.ArgumentParser(description="课程视频关键帧、字幕和报告")
    # 选择PPT、动画或两个模板都处理。
    parser.add_argument("--template", choices=["ppt", "animation", "classroom", "both"], default="both")
    # 指定JSON配置文件，默认使用项目内模板配置。
    parser.add_argument("--config", type=Path, default=ROOT / "configs/templates.json")
    # 可用一个本地视频路径覆盖模板中原有的视频。
    parser.add_argument("--video", type=Path, help="覆盖一个模板的视频路径")
    # 指定分析起点，单位为秒。
    parser.add_argument("--start", type=float, help="全片媒体起点，单位秒")
    # 指定分析时长，单位为秒。
    parser.add_argument("--duration", type=float, help="分析长度，单位秒")
    # 设为True时从视频0秒分析到结尾。
    parser.add_argument("--full", action="store_true", help="分析完整视频")
    # 跳过OCR，只做关键帧提取。
    parser.add_argument("--skip-ocr", "--skip-subtitles", action="store_true", help="只提取关键帧")
    parser.add_argument("--legacy", action="store_true", help="用旧流程复现过去的实验")
    parser.add_argument("--bvid", help="本地视频对应的 B 站 BV 号")
    parser.add_argument("--cid", help="本地视频对应的分集 CID")
    parser.add_argument("--part", type=int, help="本地视频对应的分集序号")
    parser.add_argument("--board-roi", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                        help="课堂板书区域，可选，四个坐标均在 0–1 之间")
    # 覆盖配置中的字幕语言模式。
    parser.add_argument("--subtitle-language", choices=["zh", "all"], help="中文或双语")
    # 指定结果根目录，默认写入项目outputs目录。
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    # 解析命令行参数。
    args = parser.parse_args()
    if args.part is not None and args.part < 1:
        parser.error("分集序号必须从 1 开始。")
    if args.cid and not args.cid.isdecimal():
        parser.error("CID 必须是数字。")
    # 覆盖视频时必须明确选择一个模板，避免同一视频被错误套用两套配置。
    if args.video and args.template == "both":
        parser.error("覆盖视频路径时需要指定 ppt、animation 或 classroom 模板。")
    if args.template == "classroom" and args.legacy:
        parser.error("课堂模式只由新版流程提供。")
    if args.board_roi:
        from classroom import normalize_roi
        if args.template != "classroom":
            parser.error("板书区域只适用于课堂模式，且需提供有效的归一化坐标。")
        try:
            args.board_roi = normalize_roi(args.board_roi)
        except ValueError as error:
            parser.error(str(error))
    # --full 与手动起点或时长不能同时使用。
    if args.full and (args.start is not None or args.duration is not None):
        parser.error("--full 不能和 --start/--duration 同时使用。")
    # 起点不能是负数。
    if args.start is not None and args.start < 0:
        parser.error("起点不能为负数。")
    # 时长必须是正数。
    if args.duration is not None and args.duration <= 0:
        parser.error("时长必须大于零。")
    # 限制OpenCV线程数量，避免占用过多CPU。
    cv2.setNumThreads(4)
    # 如果安装了PyTorch，也限制其线程数量；未安装时继续运行。
    try:
        import torch
        torch.set_num_threads(4)
    except ImportError:
        pass
    # 从UTF-8配置文件读取两个视频模板。
    configs = json.loads(args.config.read_text(encoding="utf-8"))
    # 根据参数决定本次处理哪些模板。
    names = ["ppt", "animation"] if args.template == "both" else [args.template]
    # outputs 保存本次每个模板生成的报告路径。
    outputs = []
    # 逐个处理选中的模板。
    for name in names:
        # 深复制配置，保证当前模板的临时修改不影响其他模板。
        config = deepcopy(configs[name])
        # 如果用户提供本地视频，替换当前模板的视频及其标识信息。
        if args.video:
            config["video"] = str(args.video.resolve())
            config["title"] = args.video.stem
            config["bvid"] = None
            config["part"], config["cid"] = None, None
        if args.legacy:
            config.update(resolve_identity(config, {}, args))
        if args.board_roi:
            config["keyframes"]["board_roi"] = args.board_roi
        # --skip-ocr 会在运行前关闭字幕模块。
        if args.skip_ocr:
            config["subtitles"]["enabled"] = False
        # 如果指定语言，则覆盖模板中的字幕语言设置。
        if args.subtitle_language:
            config["subtitles"]["language"] = args.subtitle_language
        # 在打开视频前检查所有配置的基本合法性。
        validate(config)
        # 创建视频解码对象并读取媒体信息。
        video = Video(config["video"])
        # 确定分析起点：完整模式从0开始，否则使用参数或模板预览起点。
        start = 0 if args.full else (args.start if args.start is not None else config["preview_start_sec"])
        # 确定分析终点：完整模式到视频结尾，否则使用参数或模板预览时长。
        end = video.duration if args.full else min(video.duration, start + (
            args.duration if args.duration is not None else config["preview_duration_sec"]))
        # 起点不能超出视频有效范围。
        if start >= end:
            parser.error(f"起点 {start} 超出视频时长 {video.duration:.3f}。")
        # 使用微秒级时间戳创建本次运行目录，避免覆盖上一次结果。
        run_name = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + f"_{name}"
        # 输出目录按模板分开保存。
        output = args.output.resolve() / run_name
        # 创建输出目录及其父目录。
        output.mkdir(parents=True)
        # 定义传给两个处理模块的进度回调函数。
        def progress(message):
            print(f"[{name}] {message}", flush=True)
        # 报告本次实际分析的时间范围。
        progress(f"开始处理 {start:.3f}–{end:.3f} 秒")
        if not args.legacy:
            from capture_analysis import CaptureAnalysis
            from subtitle_pipeline import detect_media_identity

            config.update(resolve_identity(config, detect_media_identity(video.path), args))
            metadata = {"mode": name, "title": config["title"], "video": video.info,
                        "duration_ms": video.info["duration_ms"],
                        **{key: config[key] for key in ("bvid", "cid", "part")}}
            if config["bvid"]:
                metadata["video_url"] = f"https://www.bilibili.com/video/{config['bvid']}/"
                if config["part"]:
                    metadata["video_url"] += f"?p={config['part']}"
            if not args.skip_ocr:
                config["subtitles"]["enabled"] = True
            capture = CaptureAnalysis(metadata, config, output, ROOT / ".models", progress)
            begin_ms, end_ms = round(start * 1000), round(end * 1000)
            hz = max(config["keyframes"]["sample_hz"], config["subtitles"]["sample_hz"])
            width = (config["subtitles"]["ocr_width"] if config["subtitles"]["enabled"]
                     else max(960, config["keyframes"]["analysis_width"]))
            try:
                for seconds, image in video.samples(start, end, hz, width):
                    capture.observe(round(seconds * 1000), image, snapshot=video.snapshot)
                    if capture.sample_count % round(hz * 10) == 0:
                        progress(f"已读取到 {seconds:.1f} 秒，发现 {len(capture.candidates)} 张候选画面")
                result = capture.finish(intervals=[(begin_ms, end_ms)],
                                        audio_sources=[(video.path, begin_ms, end_ms, 0)],
                                        snapshot=video.snapshot)
            finally:
                video.close()
            progress(f"完成：{len(result['events'])} 张画面、{len(result['subtitles'])} 条字幕")
            print(str(output / "report.html"), flush=True)
            outputs.append({"template": name, "report": str(output / "report.html")})
            continue
        # 记录处理开始时间，用于最后计算耗时。
        began = time.perf_counter()
        try:
            # 第一阶段：按传统视觉特征检测并保存关键帧事件。
            events, samples = run_keyframes(video, start, end, config["keyframes"], output, progress)
            # 第二阶段：定位字幕区域、OCR识别并合并字幕时间段。
            subtitles, ocr = run_subtitles(video, start, end, config["subtitles"], output,
                                           ROOT / ".models", None, progress)
        finally:
            # 无论处理成功还是异常，都关闭视频解码资源。
            video.close()
        # 汇总本次运行的配置、视频信息、关键帧、字幕和限制说明。
        result = {"schema_version": 1, "title": config["title"], "template": name,
                  "bvid": config["bvid"], "part": config["part"], "cid": config["cid"],
                  "video": video.info, "range_ms": [round(start * 1000), round(end * 1000)],
                  "config": config, "sample_count": samples, "events": events,
                  "subtitles": subtitles, "ocr": ocr, "elapsed_sec": time.perf_counter() - began,
                  "limitations": ["视觉变化候选尚未进行语义判断", "事件边界与字幕时间受采样间隔限制",
                                   "连续动画不保证存在完全稳定的代表帧", "OCR可能漏字或误识别"]}
        # 写出完整机器可读结果，供后续模型或脚本继续处理。
        simplify_subtitle_output(result)
        subtitles = result["subtitles"]
        (output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        # 单独写出合并后的字幕JSON。
        (output / "subtitles.json").write_text(json.dumps(subtitles, ensure_ascii=False, indent=2), encoding="utf-8")
        # 写出播放器和字幕工具常用的SRT文件。
        write_srt(output / "subtitles.srt", subtitles)
        # 根据结果数据生成可浏览的HTML报告。
        write_report(output, result)
        # 输出本次处理的摘要信息。
        progress(f"完成：{len(events)} 组画面、{len(subtitles)} 条字幕，{result['elapsed_sec']:.1f} 秒")
        # 将报告路径打印到终端，便于用户打开查看。
        print(str(output / "report.html"), flush=True)
        # 保存当前模板的报告索引。
        outputs.append({"template": name, "report": str(output / "report.html")})
    # 确保总输出目录存在。
    args.output.mkdir(parents=True, exist_ok=True)
    # 写出最近一次运行的报告索引，方便程序或用户快速定位结果。
    (args.output / "latest.json").write_text(json.dumps(outputs, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    # 只有直接运行本文件时才进入命令行主流程；被导入时不会自动执行。
    main()

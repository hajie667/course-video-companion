"""视频解码和截图工具：时间统一使用视频帧自身的 PTS。"""

# Path 用于跨 Windows 路径安全地处理文件名。
from pathlib import Path

# PyAV 负责读取视频容器和解码视频帧。
import av
# OpenCV 负责把 NumPy 图像编码为 JPG/PNG 文件。
import cv2

# 该类封装输入视频并给出两种处理方式，一种是自己规定采样频率，逐帧（这里的帧是根据自己规定的采样频率得到的图片）处理，
# 另一种是自己设定一个要处理的时间点，将该时间点的图片截取出来
class Video:
    # Video 封装一个输入视频，并提供按媒体时间采样和截图的方法。
    def __init__(self, path):
        # 这里是创建该对象时需要传入的参数，self是类对象本身，path就是我们需要传入的参数
        # 把输入路径转换为绝对路径，避免工作目录变化导致找不到视频。
        self.path = Path(path).resolve()
        # 先打开一次视频，只读取流的元数据，不在这里解码全部帧。
        # with是管理资源的使用过程，with代码块开始打开资源，结束时关闭资源
        with av.open(str(self.path)) as container:
            # 取第一条视频流；本项目只分析视频画面。
            #.streams是PyAV工具打开的总体媒体流，包括视频流，音频流，字幕流等，这里是取出第一条视频流，一个MP4文件可以
            # 有一条或多条视频流，但通常只有一条
            stream = container.streams.video[0]
            # start_time 可能为空，因此空值时按 0 秒处理。
            # stream.time_base是视频流的时间单位，时间戳增加1相当于多少s
            self.origin = float((stream.start_time or 0) * stream.time_base)
            # 优先使用视频流时长；没有流时长时退回到容器时长。
            self.duration = (float(stream.duration * stream.time_base)
                             if stream.duration else float(container.duration / av.time_base))
            # 保存后续报告需要的基本视频信息。
            self.info = {"path": str(self.path), "width": stream.width,
                         "height": stream.height, "duration_ms": round(self.duration * 1000),
                         "time_base": str(stream.time_base), "timestamp_source": "decoded_video_pts"}
        # 延迟创建长期使用的解码容器，供 snapshot 重复截图。
        self.container = None
    # start和end表示的是想要分析视频的开始和结束，hz是采样频率，人为规定每一秒分析多少张画面
    # 这个方法是为了将需要分析的图像保存下来并继续向前推进
    def samples(self, start, end, hz, width=None):
        # 每次采样单独打开容器，保证从指定时间开始读取。
        with av.open(str(self.path)) as container:
            # 取视频流并允许 PyAV 自动选择解码线程策略。
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            # 按 PTS 把解码位置跳到分析起点。.seek是用于跳转的方法
            container.seek(int((start + self.origin) / stream.time_base), stream=stream)
            # next_time 是下一张允许输出的媒体时间。
            next_time = start
            # 逐帧解码，直到达到分析终点。
            for frame in container.decode(stream):
                # 没有 PTS 就无法可靠地把结果对应回视频时间。
                if frame.pts is None:
                    raise RuntimeError("视频帧缺少 PTS，不能可靠记录媒体时间。")
                # 把当前帧的 PTS 转换为从视频起点开始的秒数。
                time = float(frame.pts * frame.time_base) - self.origin
                # 超过终点后停止解码。
                if time >= end:
                    break
                # 跳过起点前的帧，以及还没到下一采样时间的帧。
                if time < start or time + 1e-6 < next_time:
                    continue
                # 分析阶段可缩小图像，减少计算量。
                # 这里的width是传入该函数的希望缩小图像的宽度，如果width传入None就不需要缩小
                if width and frame.width > width:
                    # 按原始宽高比计算缩小后的高度。
                    height = round(frame.height * width / frame.width)
                    # 转成 OpenCV 使用的 BGR NumPy 数组。
                    image = frame.reformat(width=width, height=height, format="bgr24").to_ndarray()
                else:
                    # 如果不需要缩小，直接转成 BGR NumPy 数组。
                    image = frame.to_ndarray(format="bgr24")
                # 把媒体时间和图像交给关键帧或字幕处理器。
                # yield的作用是交出结果并暂停函数，这里是把当前时间和也许缩小后的图片先交出去并暂停函数
                yield time, image
                # 根据采样频率计算下一次允许输出的时间。
                next_time = start + (int((time - start) * hz + 1e-6) + 1) / hz
    # 这个方法是用于截取特定时间点的图片，target是目标时间点
    def snapshot(self, target):
        # 第一次截图时创建可复用的解码容器。
        if self.container is None:
            self.container = av.open(str(self.path))
            self.stream = self.container.streams.video[0]
            self.stream.thread_type = "AUTO"
        # 把目标时间限制在视频有效范围内，避免 seek 到末尾之后。
        target = max(0.0, min(target, self.duration - 0.05))
        # 跳到最接近目标时间的位置。
        self.container.seek(int((target + self.origin) / self.stream.time_base), stream=self.stream)
        # 保存最后解码到的帧，处理目标时间附近没有更晚帧的情况。
        last = None
        # 从跳转位置继续解码，直到帧时间达到目标。
        for frame in self.container.decode(self.stream):
            # 截图也必须依赖有效 PTS。
            if frame.pts is None:
                raise RuntimeError("截图帧缺少 PTS。")
            # 记录当前帧的实际媒体时间和帧对象。
            time = float(frame.pts * frame.time_base) - self.origin
            last = time, frame
            # 找到目标时间之后的第一帧，就用它作为截图。
            if time + 1e-6 >= target:
                return time, frame.to_ndarray(format="bgr24")
        # 如果视频已经到末尾，返回最后一帧。
        if last:
            return last[0], last[1].to_ndarray(format="bgr24")
        # 完全没有解码到帧时报告错误。
        raise RuntimeError(f"无法解码 {target:.3f} 秒的截图。")

    def close(self):
        # 释放 snapshot 使用的解码容器。
        if self.container is not None:
            self.container.close()
            self.container = None


def save_image(path, image):
    """保存图像；imencode/tofile 支持包含中文字符的 Windows 路径。"""
    # 统一转换为 Path，并确保输出目录存在。
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # 先在内存中编码，避免 cv2.imwrite 对中文路径支持不稳定。
    ok, encoded = cv2.imencode(path.suffix, image)
    # 编码失败时立即抛出错误。
    if not ok:
        raise RuntimeError(f"无法编码图片：{path}")
    # 使用二进制写入目标文件。
    encoded.tofile(str(path))

"""可解释的传统视觉特征；本文件不使用语义模型。"""

# dataclass 用于把一帧的多个特征组织成一个对象。
from dataclasses import dataclass

# OpenCV 提供颜色空间、模糊、边缘、直方图等图像操作。
import cv2
# NumPy 用于数组运算和统计。
import numpy as np


@dataclass
class Feature:
    # 模糊后的灰度图，用于像素差和 SSIM。
    gray: np.ndarray
    # 模糊后的 HSV 图，用于颜色变化比较。
    hsv: np.ndarray
    # Canny 二值边缘图。
    edges: np.ndarray
    # 膨胀后的边缘图，用于允许少量位置误差的边缘比较。
    expanded_edges: np.ndarray
    # 归一化后的 HSV 颜色直方图。
    histogram: np.ndarray
    # 拉普拉斯方差，作为清晰度指标。
    sharpness: float
    # Canny 边缘像素数量。
    edge_count: int


def describe(image, config):
    # 复制输入，避免把屏蔽区域写回原始图像。
    work = image.copy()
    # 读取图像尺寸，后面把归一化区域转换为像素坐标。
    height, width = work.shape[:2]
    # 屏蔽不希望参与关键帧判断的区域，例如动画底部字幕。
    # 目前规定了
    for x0, y0, x1, y1 in config.get("ignore_regions", []):
        work[round(y0 * height):round(y1 * height), round(x0 * width):round(x1 * width)] = 0
    # 转灰度，供清晰度计算使用。
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    # 在画面内容、分辨率、对比度和噪声水平相近时，拉普拉斯响应的方差越大，通常表示画面越清晰。
    # 拉普拉斯响应本质上是二阶差分，可以理解为：观察相邻像素之间的亮度差有没有突然变大或变小。
    # 比如黑字和白底的交界，清晰时从黑到白切换得很突然；模糊后，中间会出现一段逐渐变亮的灰色过渡。
    # 清晰边界附近容易算出较大的正数和负数，这些值离平均值较远，
    # 而方差就是统计这些距离的平方，所以方差通常也会较大。
    # 较大的正负响应会让计算结果更分散，体现在数据上就是方差较大。
    # 因此，比较同一内容的不同画面时，可以用这个值辅助判断哪张图的边界更清楚。
    # 但噪声也会让像素亮度突然跳动，使方差变大，所以这个值大不一定代表画面真的更清晰。（因此需要在相同条件下比较）
    sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    # 先高斯模糊，降低压缩噪声和细小抖动对检测的影响。
    blurred = cv2.GaussianBlur(work, (config["blur_kernel"], config["blur_kernel"]), 0)
    # 得到用于后续比较的模糊灰度图。
    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
    # 转换到 HSV，使颜色和亮度变化可以分开统计。
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    # 用 Canny 提取结构边缘。
    edges = cv2.Canny(gray, config["canny_low"], config["canny_high"])
    # 膨胀边缘，比较位置时允许边缘发生少量像素位移。
    # dilate方法用于膨胀边缘，由于Canny的输出图像只有两种像素点，0和255，0黑255白
    # dilate就是将白色像素点（255）向周围扩充，第二个参数就是扩充的范围，将单个白色像素点扩展到周围3*3的范围
    expanded = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    # 统计 HSV 三个通道的联合直方图。
    histogram = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
    # 归一化直方图，使不同图像尺寸可以比较。
    histogram = cv2.normalize(histogram, None, alpha=1, norm_type=cv2.NORM_L1).reshape(-1)
    # 将本帧的所有中间结果打包，避免后面重复计算。
    return Feature(gray, hsv, edges, expanded, histogram, sharpness, int(np.count_nonzero(edges)))


#SSIM: Structral Similarity Index Measurement,结构性相似指数，用于评估两张图像的相似程度
def ssim_distance(a, b):
    # 将两张灰度图缩小，降低 SSIM 的计算量。
    a = cv2.resize(a, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
    b = cv2.resize(b, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
    # 计算局部均值。
    ma, mb = cv2.GaussianBlur(a, (7, 7), 1.5), cv2.GaussianBlur(b, (7, 7), 1.5)
    # 根据 E[x²]-E[x]² 计算局部方差。
    va = cv2.GaussianBlur(a * a, (7, 7), 1.5) - ma * ma
    vb = cv2.GaussianBlur(b * b, (7, 7), 1.5) - mb * mb
    # 根据 E[xy]-E[x]E[y] 计算局部协方差。
    cov = cv2.GaussianBlur(a * b, (7, 7), 1.5) - ma * mb
    # 使用标准 SSIM 形式；常数避免分母接近零。
    ssim = ((2 * ma * mb + 6.5025) * (2 * cov + 58.5225)
            / ((ma * ma + mb * mb + 6.5025) * (va + vb + 58.5225)))
    # 返回 1-SSIM，数值越大表示结构变化越大。
    return float(np.clip(1 - np.mean(ssim), 0, 2))


def compare(a, b, config):
    # 计算两帧灰度图的逐像素绝对差。
    # cv2.absdiff:|a-b|
    delta = cv2.absdiff(a.gray, b.gray)
    # 旧版：先计算色相误差，再用饱和度加权。保留原代码和原有说明供对照。
    # 计算色相差，并考虑 HSV 色相首尾相接的特点。
    # hue = np.abs(a.hsv[:, :, 0].astype(np.float32) - b.hsv[:, :, 0])
    # 色相是一个环形的圈，从0-180，红-黄-绿-青-蓝-紫-红，也就是说1和179看似离得很远，实际上几乎是同一个颜色
    # 因为我们要通过色相差来检测两张图片的差异度，因此对于1和179这样的情况我们要排除，最简单的方法就是
    # 比较hue和180-hue，取较小的即可，先做差再取较小值逻辑上相同，
    # 比如比较1和179的色相差距，其直接相减是178，但是在色相环上的真实距离为2，也可以用这种方法得到
    # hue = np.minimum(hue, 180 - hue) / 90
    # 以两帧中较大的饱和度作为色相差的权重。
    # 这里将两张图片中饱和度（S）中较大的像素取出来组成了一个新的归一化矩阵，饱和度取值为0-255。
    # 饱和度越大，颜色越鲜艳，对像素点色相的影响程度越大；饱和度越小，颜色越灰（黑白），对色相的影响越小
    # 这里引出一个问题，那就是当饱和度接近0时，其对色相影响不大，因此其变化可以等同视为噪声，
    # 不会对图片的显示效果产生特别大的影响，为了不让这种噪声影响我们对两张图片差异的变化，我们可以将归一化的饱和度作为
    # 权重来计算
    # saturation = np.maximum(a.hsv[:, :, 1], b.hsv[:, :, 1]).astype(np.float32) / 255
    # 综合色相、饱和度和亮度差，形成 HSV 变化信号。
    # hsv = (np.mean(hue * saturation)
    #        + np.mean(cv2.absdiff(a.hsv[:, :, 1], b.hsv[:, :, 1])) / 255
    #        + np.mean(cv2.absdiff(a.hsv[:, :, 2], b.hsv[:, :, 2])) / 255) / 3

    # 新版：H 决定圆盘上的角度，归一化的 S 决定半径，低饱和度像素靠近圆心。
    # OpenCV 8 位 H 的周期为 180，换算成弧度后，首尾相邻的颜色也具有相近坐标。
    angle_a = a.hsv[:, :, 0].astype(np.float32) * (2 * np.pi / 180)
    angle_b = b.hsv[:, :, 0].astype(np.float32) * (2 * np.pi / 180)
    saturation_a = a.hsv[:, :, 1].astype(np.float32) / 255
    saturation_b = b.hsv[:, :, 1].astype(np.float32) / 255
    # 将两帧对应像素分别转换成 (S*cos(H角度), S*sin(H角度)) 坐标。
    x_a, y_a = saturation_a * np.cos(angle_a), saturation_a * np.sin(angle_a)
    x_b, y_b = saturation_b * np.cos(angle_b), saturation_b * np.sin(angle_b)
    # hypot(dx,dy) 计算两点距离；半径最大为 1，最大距离为 2，除以 2 归一化。
    hs_distance = np.hypot(x_a - x_b, y_a - y_b) / 2
    # H、S 已联合计入距离，不再重复添加单独的 S 差；再与归一化 V 差等权平均。
    value_distance = cv2.absdiff(a.hsv[:, :, 2], b.hsv[:, :, 2]).astype(np.float32) / 255
    hsv = (np.mean(hs_distance) + np.mean(value_distance)) / 2
    # 统计两帧边缘在对方膨胀边缘中找不到的像素数量。
    edge_missing = (np.count_nonzero((a.edges > 0) & (b.expanded_edges == 0))
                    + np.count_nonzero((b.edges > 0) & (a.expanded_edges == 0)))
    # 设置边缘数量的下限，避免两帧都几乎没有边缘时被零除。
    edge_floor = a.gray.size * 0.005
    values = {
        # HSV 像素级变化。
        "hsv": float(hsv),
        # Bhattacharyya 距离；越大表示颜色分布越不同。
        "hist": float(cv2.compareHist(a.histogram, b.histogram, cv2.HISTCMP_BHATTACHARYYA)),
        # 灰度像素平均变化。
        "pixel": float(np.mean(delta) / 255),
        # Canny 边缘像素数量的相对变化。
        "edge_count": float(abs(a.edge_count - b.edge_count) / max(a.edge_count, b.edge_count, edge_floor)),
        # 边缘空间位置的变化。
        "edge_change": float(edge_missing / max(a.edge_count + b.edge_count, edge_floor)),
        # 灰度结构相似度的反向距离。
        "ssim": ssim_distance(a.gray, b.gray),
        # 灰度差达到 pixel_delta 的像素面积比例。
        "changed_area": float(np.mean(delta >= config["pixel_delta"]))}
    # 每个信号除以自身阈值，得到可比较的相对强度。
    ratios = {key: values[key] / threshold for key, threshold in config["thresholds"].items()}
    # 按配置权重累加；单个信号最多贡献 3 倍阈值，防止某一项完全支配结果。
    values["score"] = float(sum(min(ratios[key], 3) * weight
                                for key, weight in config["weights"].items()) / sum(config["weights"].values()))
    # 统计有多少个信号达到各自阈值。
    values["votes"] = sum(ratio >= 1 for ratio in ratios.values())
    # 记录达到阈值的信号名称，便于报告解释。
    values["signals"] = [key for key, ratio in ratios.items() if ratio >= 1]
    # 综合分数、投票数和变化面积同时满足时才触发候选事件。
    values["trigger"] = (values["score"] >= config["score_threshold"]
                         and values["votes"] >= config["min_votes"]
                         and values["changed_area"] >= config["min_changed_area"])
    # 返回全部中间指标，供关键帧判断和 scores.csv 使用。
    return values

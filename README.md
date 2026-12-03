# 教学视频伴侣（Course Video Companion）

> 面向 **Windows 10 / 11 (x64)** 的全离线教学视频关键帧提取、板书去遮挡补全、语音/画面字幕识别与 AI 笔记协作工作台。  
> 支持 **哔哩哔哩（B 站）桌面端、抖音桌面端、任意桌面课程窗口** 边看边录，也支持直接分析本地 MP4 视频。

![系统总架构](docs/assets/system_architecture.png)

## 界面预览

| 离线录课与报告主界面 | 置顶精简小卡片（自动避让播放区） |
| :---: | :---: |
| <img src="docs/assets/companion_main.png" alt="教学视频伴侣主界面" width="440" /> | <img src="docs/assets/companion_mini_card.png" alt="教学视频伴侣精简小卡片" width="260" /> |

---

## 核心特性

- **纯本地离线采集与报告生成**：画面抓取、系统音频内录（WASAPI Loopback）、关键帧去重、板书提取、Qwen3-ASR 语音转写与交互式 HTML 报告均在本地完成，不自动上传任何本地视频、音频或截图。
- **三类教学场景自适应**：
  - **传统课堂（`classroom`）**：自动定位黑板/投影区，使用 `PPHumanSeg` 人体分割 + 稠密光流对齐早期清晰帧补全被老师遮挡的公式，输出白底高清笔迹图与 `Pix2Text` LaTeX 公式草稿。
  - **PPT 与屏幕录制（`ppt`）**：多特征融合检测翻页与增量标注；内置 **描边字幕还原 + 持久字幕带屏蔽**，避免“画面未变仅字幕滚动”产生的重复关键帧。
  - **教学动画（`animation`）**：抗渐变过渡与底部字幕干扰的稳定态关键帧筛选。
- **轻量化桌面伴侣体验**：
  - **一体化免配置**：内置离线分析引擎（多开自动切换空闲端口），双击即用，无需手动开终端配对口令。
  - **窗口缩放与自动追踪**：完整窗口最小支持 `420×320` 并配有右侧竖向滚动条与自适应折行；录制过程中播放器窗口缩放时自动追踪 16:9 播放区（ROI），支持不中断续录与随时手动重选。
  - **精简悬浮小卡片**：顶部栏一键切换置顶小卡片，内置「开始记录 / 结束并生成 HTML / 倍速切换 / 重选区域 / 打开报告」，并自动停靠在播放区域之外避免遮挡视频；录制中平移播放器窗口时小卡片会自动重新避让，若被遮挡或全屏无处避让则自动跳过脏帧，防止小卡片入镜污染关键帧。
  - **零配置在线 AI 笔记助手**：录制完成后自动校验离线报告目录，一键生成结构化提示词（支持 Obsidian 学术笔记 / 标准 Markdown / 简洁要点与公式），直接粘贴给任意 AI 工具即可生成图文并茂的课程笔记。

---

## 系统要求

- **操作系统**：Windows 10 / 11（64 位）
  - 说明：核心视觉算法、语音转写与本地 MP4 分析为跨平台 Python 代码；桌面窗口采集（Win32）、系统音频内录（WASAPI Loopback）与便携版桌面伴侣针对 Windows 实现。欢迎提交 macOS / Linux 采集层 PR。
- **Python 环境**（源码运行）：Python `3.12`（64 位）
- **硬件建议**：8 GB 及以上内存；支持纯 CPU 运行，配备 NVIDIA CUDA 显卡时可加速 OCR 与推理。

---

## 快速上手

### 方式一：下载便携版（推荐普通用户，免配环境）

1. 前往本仓库的 **[Releases](../../releases)** 页面下载最新版 Windows 便携压缩包，并核对页面附带的 `SHA256`。
   - **若为分卷压缩包**（如 `BiliCourseCompanion_v*.zip` + `.z01` / `.z02` ...）：请将**全部分卷文件**下载到同一个文件夹内，使用 **Bandizip** 或 **7-Zip** 仅解压 **`.zip` 主文件**即可自动合并解压完整目录（Windows 自带解压不支持分卷 `.z01`）。
2. 解压到任意不含特殊权限限制的本地目录，直接双击 `BiliCourseCompanion.exe` 即可启动；也可双击目录内的 **`创建桌面快捷方式.bat`**，一键在桌面生成 **「教学视频伴侣」** 快捷方式（移动便携包位置后重新双击即可更新）。
3. 使用步骤：
   - 打开 B 站或抖音客户端（或勾选「显示全部桌面窗口」选择任意播放器），在伴侣中点 **「刷新窗口」** 并选中播放窗口；
   - 点击 **「框选 16:9 播放区域（必选）」** 拖动框选纯视频画面；
   - 点击顶部 **「⊟ 精简小卡」** 可切换为不遮挡播放区的置顶小卡片；
   - 点击 **「▶ 开始记录」** 边看边录，观看完毕点击 **「■ 结束并生成 HTML 报告」**，随后打开 `report.html` 或切换至 **「AI 笔记提示词」** 标签页一键复制提示词整理笔记。

### 方式二：从源码运行（开发者）

#### 1. 创建虚拟环境并安装依赖

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements_full.txt
```

> 提示：如需 GPU 加速，请按本机 CUDA 版本安装对应版本的 `torch` 与 `torchvision`。

#### 2. 准备离线模型（放至 `.models/` 目录）

1. **课堂人体遮挡分割 + 数学公式识别模型**（约 200 MB，含 SHA256 校验）：
   ```powershell
   .\install_board_models.ps1
   ```
2. **Qwen3-ASR 本地中文语音转写模型**（约 940 MB）：
   - 下载 [sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2)
   - 解压后将 `sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25` 文件夹直接放入 `.models/` 下（确保目录内直接包含 `conv_frontend.onnx`、`encoder.int8.onnx`、`decoder.int8.onnx` 与 `tokenizer/`）。
3. **EasyOCR 中英文模型**（`craft_mlt_25k.pth`、`zh_sim_g2.pth`）：源码首次运行 OCR 时会自动下载到 `.models/`。

#### 3. 启动桌面伴侣 / 本地视频分析

```powershell
# 启动一体化桌面伴侣（推荐，内置本地离线服务）
.\.venv\Scripts\python.exe -X utf8 windows_companion\companion_app.py

# 也可双击项目根目录的 创建桌面快捷方式.bat，在桌面生成「教学视频伴侣」快捷方式（自动调用 .venv\Scripts\pythonw.exe）

# 启动本地 MP4 图形化分析工具
.\.venv\Scripts\python.exe -X utf8 gui.py

# 命令行分析本地 MP4
.\.venv\Scripts\python.exe -X utf8 demo.py --template classroom --video path\to\lecture.mp4 --full
```

更多说明见：
- [Windows 桌面伴侣使用说明](windows_companion/README.md)
- [课堂板书补图与公式识读说明](docs/课堂板书使用.md)
- [算法参数与模板说明](configs/参数说明.md)
- [浏览器扩展说明（实验性）](browser_extension/README.md)

---

## 测试与打包便携版 EXE

### 运行全量单元测试

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s . -p "test_*.py" -v
```

### 打包 Windows 便携版 EXE

确保 `.models/` 下全部离线模型就绪，并安装 `requirements_full.txt` 中的 `pyinstaller`：

```powershell
.\build_companion_exe.ps1 -OutputDir "dist" -WorkDir "build"
```

打包完成后可通过内置冻结态自检验证运行链路（因 EXE 为 GUI 子系统程序，需使用 `Start-Process -Wait -PassThru` 等待退出）：

```powershell
$p = Start-Process -FilePath ".\dist\BiliCourseCompanion\BiliCourseCompanion.exe" `
    -ArgumentList @("--self-test", "`"$PWD\selftest.json`"") -Wait -PassThru
$p.ExitCode
Get-Content ".\selftest.json" -Raw -Encoding UTF8
```

---

## 目录结构

```text
.
├── windows_companion/         # Windows 一体化桌面伴侣、窗口采集、ROI 自动追踪、AI 提示词助手
├── browser_extension/         # 实验性 Chromium 网页采集扩展（可选）
├── configs/                   # 三类教学场景模板与参数说明
├── docs/                      # 板书使用文档、系统架构图与界面截图
├── capture_analysis.py        # 实时采集流分析、字幕带跟踪与关键帧去重
├── frame_filter.py            # 场景自适应关键帧筛选与候选去重
├── classroom.py               # 传统课堂黑板/投影定位与分区
├── board_content.py           # PPHumanSeg 遮挡识别、光流对齐补全与白底笔迹提取
├── formula_ocr.py             # Pix2Text 公式检测与 LaTeX 识读
├── subtitle_pipeline.py       # 描边字幕还原、EasyOCR 与 Qwen3-ASR 双路字幕融合
├── report.py                  # 离线交互式 HTML 报告生成器
├── watch_service.py           # 本地 HTTP 离线分析服务
├── demo.py / gui.py           # 本地 MP4 命令行与桌面分析入口
├── BiliCourseCompanion.spec   # PyInstaller 便携版打包配置
├── build_companion_exe.ps1    # 便携版一键打包脚本（自动附带桌面快捷方式脚本）
├── 创建桌面快捷方式.bat       # 一键在桌面创建「教学视频伴侣」快捷方式（便携版/源码版通用）
├── install_board_models.ps1   # 课堂遮挡与公式模型下载校验脚本
└── test_*.py                  # 90 项自动化单元测试
```

---

## 已知局限与 Roadmap

- **全屏独占场景**：当播放画面铺满整块屏幕且无留白时，精简小卡片会选择重叠面积最小的角落，无法做到绝对零遮挡；建议在窗口化或分屏模式下使用。
- **跨平台支持**：目前桌面端采集仅支持 Windows 10/11；欢迎社区贡献 macOS / Linux 采集后端或独立的跨平台 CLI 工具链。

---

## 开源协议与致谢

- 本项目源代码基于 [MIT License](LICENSE) 开源。
- 本项目在本地离线推理中集成了以下优秀开源项目与预训练模型（各模型权重遵循其原项目协议）：
  - [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) & Qwen3-ASR 0.6B INT8
  - [Pix2Text](https://github.com/breezedeus/Pix2Text)（公式检测与识别）
  - [OpenCV Zoo - PPHumanSeg](https://github.com/opencv/opencv_zoo)（课堂人物遮挡分割）
  - [EasyOCR](https://github.com/JaidedAI/EasyOCR) & [OpenCC](https://github.com/BYVoid/OpenCC)

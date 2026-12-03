import ctypes
import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs


project = Path(SPECPATH)
models = project / ".models"
required_models = [
    "craft_mlt_25k.pth", "zh_sim_g2.pth", "human_segmentation_pphumanseg_2023mar.onnx",
    "board-formula/generation_config.json", "board-formula/tokenizer.json",
    "board-formula/encoder_model.onnx", "board-formula/decoder_model.onnx",
    "board-formula/pix2text-mfd-1.5.onnx",
]
for asset in [project / "configs/templates.json", *(models / name for name in required_models)]:
    if not asset.is_file():
        raise FileNotFoundError(f"Missing offline bundle asset: {asset}")
asr = models / "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25"
for name in ("conv_frontend.onnx", "encoder.int8.onnx", "decoder.int8.onnx",
             "tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/tokenizer_config.json"):
    if not (asr / name).is_file():
        raise FileNotFoundError(f"Missing offline ASR asset: {asr / name}")

datas = [(str(project / "configs"), "configs")]
icon_file = project / "windows_companion/assets/app_icon.ico"
if icon_file.is_file():
    datas.append((str(icon_file), "windows_companion/assets"))
datas += [(str(path), f".models/{path.name}" if path.is_dir() else ".models")
          for path in models.iterdir() if path.name.casefold() != "whisper"]
opencc_data = collect_data_files("opencc", includes=["clib/share/opencc/**"])
if not opencc_data:
    raise RuntimeError("OpenCC dictionaries were not found; use the OpenCC version in requirements_full.txt.")
datas += opencc_data

binaries = []
for package in ("opencc", "sherpa_onnx", "pyaudiowpatch"):
    binaries += collect_dynamic_libs(package)

hiddenimports = [
    "watch_service", "capture_analysis", "classroom", "board_content", "formula_ocr", "subtitles",
    "subtitle_pipeline", "subtitle_text", "report", "keyframes", "features", "frame_filter", "video",
    "watch_notes", "windows_capture", "windows_companion.companion_app", "windows_companion.watch_client",
    "windows_companion.windows_capture", "windows_companion.ai_prompt", "windows_companion.roi_tracker",
    "av", "easyocr", "onnxruntime", "cv2", "PIL.ImageGrab", "PIL.ImageTk", "shapely", "pyclipper",
    "bidi", "bidi.bidi", "tokenizers", "torch", "torchvision", "sherpa_onnx", "sherpa_onnx.lib._sherpa_onnx",
    "pyaudiowpatch", "_portaudiowpatch",
]
# Exclude dev/notebook/plotting bloat and winrt (importing winrt.windows.media.control before
# onnxruntime.capi triggers Windows 0xC0000005; Bilibili desktop app does not publish GSMTC).
excludes = [
    "winrt",
    "IPython", "ipykernel", "ipywidgets", "jupyter", "jupyter_client", "jupyter_core",
    "nbformat", "notebook", "debugpy", "zmq", "tornado", "jedi", "parso",
    "prompt_toolkit", "pygments", "traitlets",
    "pandas", "matplotlib", "mpl_toolkits", "contourpy", "kiwisolver", "cycler", "fontTools",
    "pytest", "sphinx", "docutils", "bs4", "lxml", "openpyxl", "xlrd",
    "huggingface_hub", "tensorboard", "torch.utils.tensorboard",
    "PyQt5", "PyQt6", "PySide2", "PySide6",
]
a = Analysis([str(project / "windows_companion/companion_app.py")],
             pathex=[str(project), str(project / "windows_companion")],
             binaries=binaries, datas=datas, hiddenimports=hiddenimports,
             excludes=excludes,
             module_collection_mode={"torch": "py"},
             hooksconfig={"easyocr": {"lang_codes": ["ch_sim", "en"]}}, noarchive=False)

# Replace stale VC++ 2017/2019 runtime DLLs (e.g. 14.16 from conda/opencc) with verified
# modern VC++ 14.38+ DLLs from %SystemRoot%\System32 so onnxruntime.capi never hits 0xC0000005.
def _dll_file_version(path: Path):
    ver = ctypes.windll.version
    size = ver.GetFileVersionInfoSizeW(str(path), None)
    if not size:
        raise RuntimeError(f"Unable to query Windows file version for {path}")
    buf = ctypes.create_string_buffer(size)
    if not ver.GetFileVersionInfoW(str(path), 0, size, buf):
        raise RuntimeError(f"GetFileVersionInfoW failed for {path}")
    val_ptr = ctypes.c_void_p()
    val_len = ctypes.c_uint()
    if not ver.VerQueryValueW(buf, "\\", ctypes.byref(val_ptr), ctypes.byref(val_len)):
        raise RuntimeError(f"VerQueryValueW failed for {path}")
    class VS_FIXEDFILEINFO(ctypes.Structure):
        _fields_ = [
            ("dwSignature", ctypes.c_uint32), ("dwStrucVersion", ctypes.c_uint32),
            ("dwFileVersionMS", ctypes.c_uint32), ("dwFileVersionLS", ctypes.c_uint32),
        ]
    info = VS_FIXEDFILEINFO.from_address(val_ptr.value)
    return (info.dwFileVersionMS >> 16, info.dwFileVersionMS & 0xFFFF,
            info.dwFileVersionLS >> 16, info.dwFileVersionLS & 0xFFFF)

_vc_required = ("msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll", "vcruntime140_1.dll")
_vc_optional = ("msvcp140_2.dll", "concrt140.dll")
_vc_all = {name.casefold() for name in (*_vc_required, *_vc_optional)}
_sys32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
_vc_resolved = []
for _dll in _vc_required:
    _src = _sys32 / _dll
    if not _src.is_file():
        raise FileNotFoundError(f"Missing required VC++ runtime DLL in System32: {_src}")
    _ver = _dll_file_version(_src)
    if _ver[:2] < (14, 38):
        raise RuntimeError(f"VC++ runtime {_src} version {_ver} is older than required 14.38+")
    _vc_resolved.append((_dll, str(_src), "BINARY"))
for _dll in _vc_optional:
    _src = _sys32 / _dll
    if _src.is_file():
        _vc_resolved.append((_dll, str(_src), "BINARY"))

a.binaries = [item for item in a.binaries if Path(item[0]).name.casefold() not in _vc_all]
a.binaries.extend(_vc_resolved)

pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="BiliCourseCompanion",
          icon=str(icon_file) if icon_file.is_file() else None,
          debug=False, strip=False, upx=False, console=False)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="BiliCourseCompanion")

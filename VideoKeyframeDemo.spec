# PyInstaller build description for the desktop application.
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

project = Path(SPECPATH)
datas = [
    (str(project / "configs"), "configs"),
] + [(str(path), f".models/{path.name}" if path.is_dir() else ".models")
     for path in (project / ".models").iterdir() if path.name != "whisper"]
datas += collect_data_files("opencc", includes=["clib/share/opencc/**"])

a = Analysis(
    [str(project / "gui.py")],
    pathex=[str(project)],
    binaries=collect_dynamic_libs("sherpa_onnx"),
    datas=datas,
    hiddenimports=["av", "easyocr", "shapely", "pyclipper", "python_bidi"],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, a.binaries, a.datas, [],
    exclude_binaries=True,
    name="VideoKeyframeDemo",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name="VideoKeyframeDemo",
)

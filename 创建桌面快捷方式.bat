@echo off
setlocal DisableDelayedExpansion
set "COMPANION_BATCH=%~f0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $body=[IO.File]::ReadAllText($env:COMPANION_BATCH); & ([scriptblock]::Create(($body -split '(?m)^:POWERSHELL\r?$',2)[1]))"
set "code=%errorlevel%"
if /i not "%~1"=="--silent" pause
exit /b %code%
:POWERSHELL
$folder = Split-Path -LiteralPath $env:COMPANION_BATCH
$target = Join-Path $folder 'BiliCourseCompanion.exe'
$arguments = ''
if (!(Test-Path -LiteralPath $target -PathType Leaf)) {
    $target = Join-Path $folder '.venv\Scripts\pythonw.exe'
    $entry = Join-Path $folder 'windows_companion\companion_app.py'
    if (!(Test-Path -LiteralPath $target -PathType Leaf) -or !(Test-Path -LiteralPath $entry -PathType Leaf)) { throw '未找到便携版 EXE 或源码版启动环境。' }
    $arguments = '"' + $entry + '"'
}
$desktop = [Environment]::GetFolderPath('DesktopDirectory')
if ($env:COMPANION_SHORTCUT_DIR) { $desktop = $env:COMPANION_SHORTCUT_DIR }
$path = Join-Path $desktop '教学视频伴侣.lnk'
$shortcut = (New-Object -ComObject WScript.Shell).CreateShortcut($path)
$shortcut.TargetPath = $target
$shortcut.Arguments = $arguments
$shortcut.WorkingDirectory = $folder
$icoCandidates = @(
    (Join-Path $folder '_internal\windows_companion\assets\app_icon.ico'),
    (Join-Path $folder 'windows_companion\assets\app_icon.ico')
)
$chosenIcon = $icoCandidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if ($chosenIcon) {
    $shortcut.IconLocation = $chosenIcon + ',0'
} else {
    $shortcut.IconLocation = $target + ',0'
}
$shortcut.Description = '教学视频伴侣 · 离线关键帧与 AI 笔记工作台'
$shortcut.Save()
Write-Host "已创建快捷方式：$path"

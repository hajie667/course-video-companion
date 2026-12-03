[CmdletBinding()]
param(
    [switch]$Clean,
    [string]$OutputDir = '',
    [string]$WorkDir = ''
)

$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw '找不到 .venv\Scripts\python.exe。请先离线准备 requirements_full.txt 中的依赖。'
}

$toolArgs = @('-m', 'PyInstaller', '--noconfirm')
$destination = Join-Path $PSScriptRoot 'dist'
if ($Clean) { $toolArgs += '--clean' }
if ($OutputDir) {
    $destination = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDir)
    $toolArgs += @('--distpath', $destination)
}
if ($WorkDir) {
    $workPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($WorkDir)
    $toolArgs += @('--workpath', $workPath)
}
$toolArgs += 'BiliCourseCompanion.spec'

Push-Location -LiteralPath $PSScriptRoot
try {
    & $python @toolArgs
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller 构建失败，退出码：$LASTEXITCODE" }
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot '创建桌面快捷方式.bat') -Destination (Join-Path $destination 'BiliCourseCompanion\创建桌面快捷方式.bat') -Force
} finally {
    Pop-Location
}

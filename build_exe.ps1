param([switch]$Clean, [string]$OutputDir = '', [string]$WorkDir = '')
$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python)) { throw 'Demo 环境不存在，请先按 README 准备 .venv。' }
& $python -c "import importlib.util,sys; sys.exit(importlib.util.find_spec('PyInstaller') is None)"
if ($LASTEXITCODE -ne 0) { throw '缺少 PyInstaller，请先离线准备 requirements_full.txt 中的依赖。' }
$toolArgs = @('-m', 'PyInstaller', '--noconfirm')
if ($Clean) { $toolArgs += '--clean' }
if ($OutputDir) { $toolArgs += @('--distpath', $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDir)) }
if ($WorkDir) { $toolArgs += @('--workpath', $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($WorkDir)) }
Push-Location -LiteralPath $PSScriptRoot
try {
    & $python @toolArgs VideoKeyframeDemo.spec
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller 构建失败，退出码：$LASTEXITCODE" }
} finally { Pop-Location }

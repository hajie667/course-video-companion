param(
    [ValidateSet('ppt', 'animation', 'classroom', 'both')][string]$Template = 'both',
    [switch]$Full,
    [switch]$SkipOcr,
    [double]$Start = -1,
    [double]$Duration = -1
)
$ErrorActionPreference = 'Stop'
$demoPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $demoPython)) {
    throw 'Demo 环境不存在，请按 README 中的安装步骤准备。'
}
$demoArgs = @('-X', 'utf8', (Join-Path $PSScriptRoot 'demo.py'), '--template', $Template)
if ($Full) { $demoArgs += '--full' }
if ($SkipOcr) { $demoArgs += '--skip-ocr' }
if ($Start -ge 0) { $demoArgs += @('--start', $Start.ToString([System.Globalization.CultureInfo]::InvariantCulture)) }
if ($Duration -ge 0) { $demoArgs += @('--duration', $Duration.ToString([System.Globalization.CultureInfo]::InvariantCulture)) }
& $demoPython @demoArgs
exit $LASTEXITCODE

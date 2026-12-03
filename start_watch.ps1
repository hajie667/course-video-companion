param([switch]$Client, [switch]$Install)
$ErrorActionPreference = 'Stop'
$watchPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $watchPython)) {
    throw '请先按 README 建立 .venv。'
}
if ($Install) {
    & $watchPython -m pip install --index-url https://pypi.org/simple -r (Join-Path $PSScriptRoot 'requirements.txt')
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
if ($Client) {
    if ($Install) {
        & $watchPython -m pip install --index-url https://pypi.org/simple -r (Join-Path $PSScriptRoot 'windows_companion\requirements.txt')
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    & $watchPython -X utf8 (Join-Path $PSScriptRoot 'windows_companion\watch_client.py')
} else {
    & $watchPython -X utf8 (Join-Path $PSScriptRoot 'watch_service.py')
}
exit $LASTEXITCODE

param([string]$ModelDir = (Join-Path $PSScriptRoot '.models'))

$ErrorActionPreference = 'Stop'
$formulaDir = Join-Path $ModelDir 'board-formula'
New-Item -ItemType Directory -Force -Path $formulaDir | Out-Null

function Get-BoardWeight($Url, $Destination, $Sha256) {
    if ((Test-Path -LiteralPath $Destination) -and
        (Get-FileHash -LiteralPath $Destination -Algorithm SHA256).Hash -eq $Sha256) { return }
    $temporary = "$Destination.$([guid]::NewGuid()).download"
    try {
        curl.exe --fail --location --silent --show-error --retry 2 --output $temporary $Url
        if ($LASTEXITCODE -ne 0) { throw "下载失败 $Url" }
        if ((Get-FileHash -LiteralPath $temporary -Algorithm SHA256).Hash -ne $Sha256) {
            throw "文件校验失败 $Url"
        }
        Move-Item -LiteralPath $temporary -Destination $Destination -Force
    } finally {
        if (Test-Path -LiteralPath $temporary) { Remove-Item -LiteralPath $temporary }
    }
}

$mfr = 'https://huggingface.co/breezedeus/pix2text-mfr-1.5/resolve/1cef9f0bdcd6a4c63df7de1311fb0894593340cc'
Get-BoardWeight "$mfr/encoder_model.onnx" (Join-Path $formulaDir 'encoder_model.onnx') '080A3F660F08BC9EBCACDD96E34BE6B6400F8C7E62D7CD0DD8251BADC37F610B'
Get-BoardWeight "$mfr/decoder_model.onnx" (Join-Path $formulaDir 'decoder_model.onnx') '917DEB98E91A0453C5F234F58A0F32F9FB037DE8527C7EB4ED394DAF9E692F2A'
Get-BoardWeight "$mfr/tokenizer.json" (Join-Path $formulaDir 'tokenizer.json') '4FFBEB2143E6A38324BB6111B7A8109530D38A076A8439AA5777535F0A32758A'
Get-BoardWeight "$mfr/generation_config.json" (Join-Path $formulaDir 'generation_config.json') '7363C031C6142D35A276815B0E285CC289DFB9F51D0B7C63DE8F3ED65CC8D8AD'
$mfd = 'https://huggingface.co/breezedeus/pix2text-mfd-1.5/resolve/f470a885e0fca1d3d2bfa2a54991db7ae01f1861'
Get-BoardWeight "$mfd/pix2text-mfd-1.5.onnx" (Join-Path $formulaDir 'pix2text-mfd-1.5.onnx') '40D4FC852D99BCBF25A9478897D2F49FBBB8F7FDD6569C088CD1C31386293BD7'
$personFile = 'human_segmentation_pphumanseg_2023mar.onnx'
$person = 'https://media.githubusercontent.com/media/opencv/opencv_zoo/25f423d0e04c31a17254620e58febd7386da523b/models/human_segmentation_pphumanseg'
Get-BoardWeight "$person/$personFile" (Join-Path $ModelDir $personFile) '552D8A984054E59B5D773D24B9B12022B22046CEB2BBC4C9AAEACEB36A9DDF24'
Write-Output '课堂遮挡与公式识读模型已就绪。'

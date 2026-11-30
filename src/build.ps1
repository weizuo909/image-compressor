param(
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$SourceRoot = [System.IO.Path]::GetFullPath($PSScriptRoot)
$ProductRoot = [System.IO.Path]::GetFullPath((Split-Path -Parent $SourceRoot))
$Config = Get-Content -LiteralPath (Join-Path $SourceRoot "product.json") -Raw -Encoding UTF8 | ConvertFrom-Json
$BuildRoot = Join-Path $SourceRoot "build"
$DistRoot = Join-Path $SourceRoot "dist"
$SpecRoot = Join-Path $SourceRoot "spec"
$Icon = Join-Path $ProductRoot ($Config.name + ".ico")
$AssetIcon = Join-Path $SourceRoot ("zt_practice_workbench\assets\toolbox_icons\" + $Config.icon_name)
$Worker = Join-Path $SourceRoot "zt_practice_workbench\core\image_orientation_worker.py"

& $Python -m PyInstaller `
    --noconfirm --clean --onedir --windowed `
    --name $Config.name `
    --paths $SourceRoot `
    --distpath $DistRoot `
    --workpath $BuildRoot `
    --specpath $SpecRoot `
    --collect-all customtkinter `
    --collect-all tkinterdnd2 `
    --exclude-module PySide6 `
    --exclude-module paddle `
    --exclude-module paddleocr `
    --exclude-module paddlex `
    --exclude-module pandas `
    --exclude-module scipy `
    --exclude-module torch `
    --exclude-module tensorflow `
    --exclude-module matplotlib `
    --exclude-module pytest `
    --exclude-module IPython `
    --exclude-module cv2 `
    --icon $Icon `
    --add-data ($AssetIcon + ";assets") `
    --add-data ((Join-Path $SourceRoot "product.json") + ";.") `
    --add-data ($Worker + ";zt_practice_workbench/core") `
    (Join-Path $SourceRoot "main.py")

if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller 构建失败，退出码：$LASTEXITCODE"
}

$BuiltProduct = Join-Path $DistRoot $Config.name
$BuiltExe = Join-Path $BuiltProduct ($Config.name + ".exe")
$StampConfig = Join-Path $ProductRoot ($Config.name + ".zhstamp.json")
# 已打版权钢印时：只更新 .zhcore.exe，绝不能覆盖小体积启动器 压缩图片.exe
if (Test-Path -LiteralPath $StampConfig) {
    $stamp = Get-Content -LiteralPath $StampConfig -Raw -Encoding UTF8 | ConvertFrom-Json
    $coreName = if ($stamp.core) { [string]$stamp.core } else { $Config.name + ".zhcore.exe" }
    $TargetExe = Join-Path $ProductRoot $coreName
    Write-Host "检测到钢印配置，部署目标：$coreName"
} else {
    $TargetExe = Join-Path $ProductRoot ($Config.name + ".exe")
}
$TargetInternal = Join-Path $ProductRoot "_internal"
if (([System.IO.Path]::GetFullPath((Split-Path -Parent $TargetInternal))) -ne $ProductRoot) {
    throw "拒绝清理产品目录以外的路径：$TargetInternal"
}
if (Test-Path -LiteralPath $TargetInternal) {
    Remove-Item -LiteralPath $TargetInternal -Recurse -Force
}
Copy-Item -LiteralPath $BuiltExe -Destination $TargetExe -Force
Copy-Item -LiteralPath (Join-Path $BuiltProduct "_internal") -Destination $TargetInternal -Recurse -Force
# 放到产品根目录，便于版权钢印改名后仍可按 product.json 识别工具
Copy-Item -LiteralPath (Join-Path $SourceRoot "product.json") -Destination (Join-Path $ProductRoot "product.json") -Force
Write-Host "构建完成：$TargetExe"

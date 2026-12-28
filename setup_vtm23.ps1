<#
.SYNOPSIS
    Tu dong clone va build VVCSoftware_VTM (tag VTM-23.0) o che do Release x64 tren Windows (Visual Studio).
.EXAMPLE
    .\setup_vtm23.ps1
    .\setup_vtm23.ps1 -TargetDir "E:\VVCSoftware_VTM" -Tag "VTM-23.0"
#>
param(
    [string]$TargetDir = "D:\VVCSoftware_VTM",
    [string]$Tag = "VTM-23.0",
    [string]$RepoUrl = "https://vcgit.hhi.fraunhofer.de/jvet/VVCSoftware_VTM.git",
    [string]$Generator = ""
)

$ErrorActionPreference = "Stop"

function Require-Command {
    param([string]$Name)
    if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
        Write-Error "Khong tim thay lenh '$Name'. Vui long cai dat va them vao PATH."
        exit 1
    }
}

Write-Host "=== [1/5] Kiem tra git va cmake ===" -ForegroundColor Cyan
Require-Command "git"
Require-Command "cmake"
git --version
cmake --version

Write-Host "=== [2/5] Clone / Cap nhat repository VVCSoftware_VTM ===" -ForegroundColor Cyan
if (-not (Test-Path $TargetDir)) {
    git clone $RepoUrl $TargetDir
    if ($LASTEXITCODE -ne 0) {
        Write-Error "git clone that bai (ma loi $LASTEXITCODE)."
        exit $LASTEXITCODE
    }
} else {
    Write-Host "Thu muc da ton tai: $TargetDir" -ForegroundColor Yellow
}

Write-Host "=== [3/5] Checkout dung tag $Tag va ghi commit hash ===" -ForegroundColor Cyan
git -C $TargetDir fetch --tags --force
if ($LASTEXITCODE -ne 0) {
    Write-Error "git fetch --tags that bai (ma loi $LASTEXITCODE)."
    exit $LASTEXITCODE
}

git -C $TargetDir checkout $Tag
if ($LASTEXITCODE -ne 0) {
    Write-Error "git checkout $Tag that bai (ma loi $LASTEXITCODE)."
    exit $LASTEXITCODE
}

$CommitHash = (git -C $TargetDir rev-parse HEAD).Trim()
$Describe = (git -C $TargetDir describe --tags --always).Trim()
$Timestamp = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss zzz")

$VersionInfo = @(
    "Repository: $RepoUrl",
    "Requested Tag: $Tag",
    "Describe: $Describe",
    "Commit Hash: $CommitHash",
    "Build Config: Release x64",
    "Recorded At: $Timestamp"
) -join "`r`n"

$VersionInfoPath = Join-Path $TargetDir "vtm_version_info.txt"
Set-Content -Path $VersionInfoPath -Value $VersionInfo -Encoding UTF8
Write-Host "Da ghi thong tin phien ban vao: $VersionInfoPath" -ForegroundColor Green
Write-Host $VersionInfo

Write-Host "=== [4/5] Cau hinh va build VTM Release x64 ===" -ForegroundColor Cyan
$BuildDir = Join-Path $TargetDir "build"
$CmakeArgs = @("-S", $TargetDir, "-B", $BuildDir, "-A", "x64")
if ($Generator -ne "") {
    $CmakeArgs = @("-S", $TargetDir, "-B", $BuildDir, "-G", $Generator, "-A", "x64")
}

& cmake @CmakeArgs
if ($LASTEXITCODE -ne 0) {
    Write-Error "CMake configure that bai (ma loi $LASTEXITCODE). Kiem tra Visual Studio Desktop C++ workload."
    exit $LASTEXITCODE
}

& cmake --build $BuildDir --config Release --parallel
if ($LASTEXITCODE -ne 0) {
    Write-Error "CMake build Release x64 that bai (ma loi $LASTEXITCODE)."
    exit $LASTEXITCODE
}

Write-Host "=== [5/5] Tim va kiem tra EncoderApp.exe / DecoderApp.exe ===" -ForegroundColor Cyan
$BinRoot = Join-Path $TargetDir "bin"
$EncoderExe = Get-ChildItem -Path $BinRoot -Recurse -Filter "EncoderApp.exe" -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -match "release" } |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1
$DecoderExe = Get-ChildItem -Path $BinRoot -Recurse -Filter "DecoderApp.exe" -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -match "release" } |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1

if (-not $EncoderExe) {
    Write-Error "Khong tim thay EncoderApp.exe trong $BinRoot"
    exit 1
}

Write-Host "EncoderApp.exe: $($EncoderExe.FullName)" -ForegroundColor Green
if ($DecoderExe) {
    Write-Host "DecoderApp.exe: $($DecoderExe.FullName)" -ForegroundColor Green
} else {
    Write-Warning "Khong tim thay DecoderApp.exe (khong bat buoc neu use_decoder_app: false)."
}

Write-Host "Kiem tra EncoderApp.exe --help (10 dong dau):" -ForegroundColor Cyan
& $EncoderExe.FullName --help 2>&1 | Select-Object -First 10

Write-Host "`nHOAN TAT BUILD $Tag! Cap nhat vtm_dir trong config.yaml thanh: $TargetDir" -ForegroundColor Green

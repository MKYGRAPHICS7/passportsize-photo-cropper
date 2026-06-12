$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    python -m venv (Join-Path $ProjectRoot ".venv")
}

& $Python -m pip install --upgrade pip
& $Python -m pip install -r (Join-Path $ProjectRoot "requirements.txt")

$CascadeDir = & $Python -c "import cv2; print(cv2.data.haarcascades)"
$CascadeDir = $CascadeDir.Trim()

$AddData = @(
    "$CascadeDir\haarcascade_frontalface_default.xml;cv2data",
    "$CascadeDir\haarcascade_frontalface_alt2.xml;cv2data",
    "$CascadeDir\haarcascade_profileface.xml;cv2data",
    "$CascadeDir\haarcascade_eye_tree_eyeglasses.xml;cv2data",
    "$CascadeDir\haarcascade_eye.xml;cv2data"
)

Push-Location $ProjectRoot
try {
    & $Python -m PyInstaller `
        --noconfirm `
        --clean `
        --onefile `
        --windowed `
        --name "MKY Passport Photo Cropper Eye Centered" `
        --add-data $AddData[0] `
        --add-data $AddData[1] `
        --add-data $AddData[2] `
        --add-data $AddData[3] `
        --add-data $AddData[4] `
        "passport_cropper.py"
}
finally {
    Pop-Location
}

Write-Host ""
Write-Host "Built EXE:"
Write-Host (Join-Path $ProjectRoot "dist\MKY Passport Photo Cropper Eye Centered.exe")

# MKY Passport Photo Cropper

Windows desktop tool for bulk cropping human photos to passport size.

## What It Does

- Crops photos to 3.5 x 4.5 cm.
- Uses 300 DPI by default, producing 413 x 531 pixel output.
- Detects the face automatically and crops like a passport photo.
- Uses an eye-centered crop with a wider default so hair and shoulders are less likely to be cut.
- Keeps the crop inside the source image so it does not add white padding or borders.
- Saves cropped files with the same filename inside an output subfolder.
- Can process only the selected folder or include subfolders.
- Uses a center crop fallback when no face is detected, or can skip no-face files.

Credit shown in the app:

```text
MKY Graphics | www.mkygraphics.in
```

## Run From Source

```powershell
.\.venv\Scripts\python.exe .\passport_cropper.py
```

Or double-click:

```text
run.bat
```

## Build Windows EXE

```powershell
powershell -ExecutionPolicy Bypass -File .\build.ps1
```

The executable is created at:

```text
dist\MKY Passport Photo Cropper Eye Centered.exe
```

## CLI Use

```powershell
.\.venv\Scripts\python.exe .\passport_cropper.py "D:\Photos" --output passport_output --recursive
```

Supported input formats: JPG, JPEG, PNG, BMP, WEBP, TIF, TIFF.

from __future__ import annotations

import argparse
import ctypes
import os
import queue
import sys
import threading
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk


APP_NAME = "MKY Passport Photo Cropper"
BRAND_LINE = "MKY Graphics | www.mkygraphics.in"
OUTPUT_CM = (3.5, 4.5)
OUTPUT_ASPECT = OUTPUT_CM[0] / OUTPUT_CM[1]
DEFAULT_DPI = 300
DEFAULT_HEAD_PERCENT = 32
EYE_TARGET_Y_RATIO = 0.40
DEFAULT_OUTPUT_DIR = "passport_output"
SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
}


@dataclass(frozen=True)
class FaceBox:
    x: int
    y: int
    w: int
    h: int


@dataclass(frozen=True)
class EyeAnchor:
    x: float
    y: float
    detected: bool


@dataclass(frozen=True)
class CropSettings:
    dpi: int = DEFAULT_DPI
    head_percent: int = DEFAULT_HEAD_PERCENT
    jpeg_quality: int = 95
    skip_no_face: bool = False


@dataclass(frozen=True)
class ProcessResult:
    source: Path
    destination: Path | None
    status: str
    used_face: bool
    message: str


def make_windows_dpi_aware() -> None:
    if os.name != "nt":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def resource_path(*parts: str) -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base.joinpath(*parts)


def cascade_file(name: str) -> Path:
    bundled = resource_path("cv2data", name)
    if bundled.exists():
        return bundled

    cv2_path = Path(cv2.data.haarcascades) / name
    if cv2_path.exists():
        return cv2_path

    raise FileNotFoundError(f"OpenCV face cascade not found: {name}")


def load_cascades() -> list[tuple[str, cv2.CascadeClassifier]]:
    names = [
        "haarcascade_frontalface_default.xml",
        "haarcascade_frontalface_alt2.xml",
        "haarcascade_profileface.xml",
    ]
    cascades: list[tuple[str, cv2.CascadeClassifier]] = []
    for name in names:
        path = cascade_file(name)
        cascade = cv2.CascadeClassifier(str(path))
        if cascade.empty():
            raise RuntimeError(f"Could not load face detector: {path}")
        cascades.append((name, cascade))
    return cascades


_CASCADES: list[tuple[str, cv2.CascadeClassifier]] | None = None
_EYE_CASCADES: list[tuple[str, cv2.CascadeClassifier]] | None = None


def get_cascades() -> list[tuple[str, cv2.CascadeClassifier]]:
    global _CASCADES
    if _CASCADES is None:
        _CASCADES = load_cascades()
    return _CASCADES


def load_eye_cascades() -> list[tuple[str, cv2.CascadeClassifier]]:
    names = [
        "haarcascade_eye_tree_eyeglasses.xml",
        "haarcascade_eye.xml",
    ]
    cascades: list[tuple[str, cv2.CascadeClassifier]] = []
    for name in names:
        path = cascade_file(name)
        cascade = cv2.CascadeClassifier(str(path))
        if cascade.empty():
            raise RuntimeError(f"Could not load eye detector: {path}")
        cascades.append((name, cascade))
    return cascades


def get_eye_cascades() -> list[tuple[str, cv2.CascadeClassifier]]:
    global _EYE_CASCADES
    if _EYE_CASCADES is None:
        _EYE_CASCADES = load_eye_cascades()
    return _EYE_CASCADES


def target_pixels(dpi: int) -> tuple[int, int]:
    width_px = round((OUTPUT_CM[0] / 2.54) * dpi)
    height_px = round((OUTPUT_CM[1] / 2.54) * dpi)
    return width_px, height_px


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def detect_faces(image: Image.Image) -> list[FaceBox]:
    rgb = np.asarray(image.convert("RGB"))
    height, width = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)
    min_face = max(36, min(width, height) // 14)

    faces: list[FaceBox] = []
    for name, cascade in get_cascades():
        scan_images = [(gray, False)]
        if "profile" in name:
            scan_images.append((cv2.flip(gray, 1), True))

        for scan_gray, mirrored in scan_images:
            detected = cascade.detectMultiScale(
                scan_gray,
                scaleFactor=1.08,
                minNeighbors=5,
                minSize=(min_face, min_face),
                flags=cv2.CASCADE_SCALE_IMAGE,
            )
            for x, y, w, h in detected:
                if mirrored:
                    x = width - x - w
                faces.append(FaceBox(int(x), int(y), int(w), int(h)))
    return faces


def choose_best_face(faces: Iterable[FaceBox], image_size: tuple[int, int]) -> FaceBox | None:
    faces = list(faces)
    if not faces:
        return None

    image_w, image_h = image_size
    center_x = image_w / 2
    center_y = image_h / 2
    diag = max(1.0, (image_w**2 + image_h**2) ** 0.5)

    def score(face: FaceBox) -> float:
        area = face.w * face.h
        face_cx = face.x + face.w / 2
        face_cy = face.y + face.h / 2
        distance_penalty = (((face_cx - center_x) ** 2 + (face_cy - center_y) ** 2) ** 0.5) / diag
        return area * (1.0 - 0.25 * distance_penalty)

    return max(faces, key=score)


def dedupe_eye_boxes(eyes: list[tuple[float, float, float, float]]) -> list[tuple[float, float, float, float]]:
    unique: list[tuple[float, float, float, float]] = []
    for candidate in sorted(eyes, key=lambda eye: eye[2] * eye[3], reverse=True):
        cx = candidate[0] + candidate[2] / 2
        cy = candidate[1] + candidate[3] / 2
        duplicate = False
        for existing in unique:
            ex = existing[0] + existing[2] / 2
            ey = existing[1] + existing[3] / 2
            if abs(cx - ex) < max(candidate[2], existing[2]) * 0.65 and abs(cy - ey) < max(candidate[3], existing[3]) * 0.65:
                duplicate = True
                break
        if not duplicate:
            unique.append(candidate)
    return unique


def detect_eye_anchor(image: Image.Image, face: FaceBox) -> EyeAnchor:
    rgb = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)

    image_w, image_h = image.size
    x0 = max(0, face.x)
    y0 = max(0, face.y)
    x1 = min(image_w, face.x + face.w)
    y1 = min(image_h, face.y + int(face.h * 0.65))
    if x1 <= x0 or y1 <= y0:
        return EyeAnchor(face.x + face.w / 2, face.y + face.h * 0.40, False)

    roi = gray[y0:y1, x0:x1]
    min_eye = max(8, face.w // 14)
    max_eye = max(min_eye + 1, face.w // 3)

    eyes: list[tuple[float, float, float, float]] = []
    for _name, cascade in get_eye_cascades():
        detected = cascade.detectMultiScale(
            roi,
            scaleFactor=1.07,
            minNeighbors=4,
            minSize=(min_eye, min_eye),
            maxSize=(max_eye, max_eye),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        for ex, ey, ew, eh in detected:
            cx = x0 + ex + ew / 2
            cy = y0 + ey + eh / 2
            rel_y = (cy - face.y) / max(1, face.h)
            if 0.12 <= rel_y <= 0.58:
                eyes.append((float(x0 + ex), float(y0 + ey), float(ew), float(eh)))

    eyes = dedupe_eye_boxes(eyes)
    face_center_x = face.x + face.w / 2

    best_pair: tuple[tuple[float, float, float, float], tuple[float, float, float, float]] | None = None
    best_score = float("-inf")
    for left_index, first in enumerate(eyes):
        for second in eyes[left_index + 1 :]:
            first_cx = first[0] + first[2] / 2
            first_cy = first[1] + first[3] / 2
            second_cx = second[0] + second[2] / 2
            second_cy = second[1] + second[3] / 2
            gap = abs(first_cx - second_cx)
            y_diff = abs(first_cy - second_cy)
            pair_center_x = (first_cx + second_cx) / 2

            if gap < face.w * 0.18 or gap > face.w * 0.78:
                continue
            if y_diff > face.h * 0.16:
                continue

            score = gap - y_diff * 1.7 - abs(pair_center_x - face_center_x) * 0.35
            if score > best_score:
                best_pair = (first, second)
                best_score = score

    if best_pair is not None:
        first, second = best_pair
        first_cx = first[0] + first[2] / 2
        first_cy = first[1] + first[3] / 2
        second_cx = second[0] + second[2] / 2
        second_cy = second[1] + second[3] / 2
        return EyeAnchor((first_cx + second_cx) / 2, (first_cy + second_cy) / 2, True)

    return EyeAnchor(face_center_x, face.y + face.h * 0.40, False)


def compute_face_crop_box(
    image_size: tuple[int, int],
    face: FaceBox,
    head_percent: int,
    eye_anchor: EyeAnchor | None = None,
) -> tuple[float, float, float, float]:
    image_w, image_h = image_size
    head_ratio = clamp(head_percent / 100.0, 0.28, 0.70)

    crop_h = face.h / head_ratio
    crop_w = crop_h * OUTPUT_ASPECT

    min_crop_w = face.w * 1.55
    if crop_w < min_crop_w:
        crop_w = min_crop_w
        crop_h = crop_w / OUTPUT_ASPECT

    fit_scale = min(1.0, image_w / max(1.0, crop_w), image_h / max(1.0, crop_h))
    crop_w *= fit_scale
    crop_h *= fit_scale

    anchor = eye_anchor or EyeAnchor(face.x + face.w / 2, face.y + face.h * 0.40, False)
    left = anchor.x - crop_w / 2
    top = anchor.y - crop_h * EYE_TARGET_Y_RATIO

    left = clamp(left, 0, max(0, image_w - crop_w))
    top = clamp(top, 0, max(0, image_h - crop_h))

    return left, top, left + crop_w, top + crop_h


def compute_center_crop_box(image_size: tuple[int, int]) -> tuple[float, float, float, float]:
    image_w, image_h = image_size
    if image_w / image_h > OUTPUT_ASPECT:
        crop_h = image_h
        crop_w = image_h * OUTPUT_ASPECT
    else:
        crop_w = image_w
        crop_h = image_w / OUTPUT_ASPECT

    left = (image_w - crop_w) / 2
    top = (image_h - crop_h) / 2
    return left, top, left + crop_w, top + crop_h


def crop_with_padding(
    image: Image.Image,
    box: tuple[float, float, float, float],
    fill: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    left, top, right, bottom = box
    out_w = max(1, round(right - left))
    out_h = max(1, round(bottom - top))

    src_left = max(0, round(left))
    src_top = max(0, round(top))
    src_right = min(image.width, round(right))
    src_bottom = min(image.height, round(bottom))

    if src_right <= src_left or src_bottom <= src_top:
        return Image.new("RGB", (out_w, out_h), fill)

    crop = image.crop((src_left, src_top, src_right, src_bottom)).convert("RGB")
    canvas = Image.new("RGB", (out_w, out_h), fill)
    paste_x = max(0, round(src_left - left))
    paste_y = max(0, round(src_top - top))
    canvas.paste(crop, (paste_x, paste_y))
    return canvas


def save_output(image: Image.Image, destination: Path, dpi: int, jpeg_quality: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    suffix = destination.suffix.lower()

    save_kwargs: dict[str, object] = {"dpi": (dpi, dpi)}
    if suffix in {".jpg", ".jpeg"}:
        save_kwargs.update({"format": "JPEG", "quality": jpeg_quality, "optimize": True})
    elif suffix == ".png":
        save_kwargs.update({"format": "PNG", "optimize": True})
    elif suffix == ".webp":
        save_kwargs.update({"format": "WEBP", "quality": jpeg_quality, "method": 6})
    elif suffix in {".tif", ".tiff"}:
        save_kwargs.update({"format": "TIFF"})
    elif suffix == ".bmp":
        save_kwargs.update({"format": "BMP"})
    else:
        destination = destination.with_suffix(".jpg")
        save_kwargs.update({"format": "JPEG", "quality": jpeg_quality, "optimize": True})

    image.save(destination, **save_kwargs)


def crop_passport_photo(source: Path, destination: Path, settings: CropSettings) -> ProcessResult:
    try:
        with Image.open(source) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        return ProcessResult(source, None, "failed", False, f"Could not open image: {exc}")

    faces = detect_faces(image)
    face = choose_best_face(faces, image.size)

    if face is None:
        if settings.skip_no_face:
            return ProcessResult(source, None, "skipped", False, "No face detected")
        box = compute_center_crop_box(image.size)
        used_face = False
    else:
        eye_anchor = detect_eye_anchor(image, face)
        box = compute_face_crop_box(image.size, face, settings.head_percent, eye_anchor)
        used_face = True

    cropped = crop_with_padding(image, box)
    resized = cropped.resize(target_pixels(settings.dpi), Image.Resampling.LANCZOS)
    save_output(resized, destination, settings.dpi, settings.jpeg_quality)

    if used_face:
        message = "eye-centered face crop" if eye_anchor.detected else "face crop, estimated eye center"
    else:
        message = "center crop, no face detected"
    return ProcessResult(source, destination, "saved", used_face, message)


def collect_images(source_dir: Path, output_dir: Path, recursive: bool) -> list[Path]:
    iterator = source_dir.rglob("*") if recursive else source_dir.iterdir()
    images: list[Path] = []
    for path in iterator:
        if not path.is_file():
            continue
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        try:
            path.resolve().relative_to(output_dir.resolve())
            continue
        except ValueError:
            pass
        images.append(path)
    return sorted(images, key=lambda item: str(item).lower())


def process_folder(
    source_dir: Path,
    output_dir: Path,
    recursive: bool,
    settings: CropSettings,
    progress: Callable[[int, int, ProcessResult], None] | None = None,
) -> tuple[int, int, int, int]:
    images = collect_images(source_dir, output_dir, recursive)
    total = len(images)
    saved = skipped = failed = fallback = 0

    for index, source in enumerate(images, start=1):
        destination = output_dir / source.relative_to(source_dir)
        result = crop_passport_photo(source, destination, settings)
        if result.status == "saved":
            saved += 1
            if not result.used_face:
                fallback += 1
        elif result.status == "skipped":
            skipped += 1
        else:
            failed += 1

        if progress is not None:
            progress(index, total, result)

    return saved, skipped, failed, fallback


class PassportCropperApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title(APP_NAME)
        self.root.geometry("800x620")
        self.root.minsize(720, 560)

        self.folder_var = tk.StringVar()
        self.output_var = tk.StringVar(value=DEFAULT_OUTPUT_DIR)
        self.dpi_var = tk.IntVar(value=DEFAULT_DPI)
        self.head_var = tk.IntVar(value=DEFAULT_HEAD_PERCENT)
        self.quality_var = tk.IntVar(value=95)
        self.recursive_var = tk.BooleanVar(value=False)
        self.skip_no_face_var = tk.BooleanVar(value=False)
        self.status_var = tk.StringVar(value="Select a folder to begin.")
        self.output_path: Path | None = None
        self.worker: threading.Thread | None = None
        self.events: queue.Queue[tuple[str, object]] = queue.Queue()

        self.configure_style()
        self.build_ui()
        self.root.after(100, self.poll_events)

    def configure_style(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background="#f5f7fb")
        style.configure("Header.TFrame", background="#111827")
        style.configure("TLabel", background="#f5f7fb", foreground="#172033", font=("Segoe UI", 10))
        style.configure("Muted.TLabel", background="#f5f7fb", foreground="#5b6475", font=("Segoe UI", 9))
        style.configure("HeaderTitle.TLabel", background="#111827", foreground="#ffffff", font=("Segoe UI Semibold", 18))
        style.configure("HeaderSub.TLabel", background="#111827", foreground="#d4d8e2", font=("Segoe UI", 10))
        style.configure("TButton", font=("Segoe UI Semibold", 10), padding=(12, 7))
        style.configure("Accent.TButton", font=("Segoe UI Semibold", 10), padding=(14, 8))
        style.configure("TCheckbutton", background="#f5f7fb", foreground="#172033", font=("Segoe UI", 10))
        style.configure("TLabelframe", background="#f5f7fb", foreground="#172033")
        style.configure("TLabelframe.Label", background="#f5f7fb", foreground="#172033", font=("Segoe UI Semibold", 10))
        style.configure("Horizontal.TProgressbar", troughcolor="#e4e8f0", background="#2563eb")

    def build_ui(self) -> None:
        root_frame = ttk.Frame(self.root, padding=0)
        root_frame.pack(fill=tk.BOTH, expand=True)

        header = ttk.Frame(root_frame, style="Header.TFrame", padding=(22, 18))
        header.pack(fill=tk.X)
        ttk.Label(header, text="Passport Photo Cropper", style="HeaderTitle.TLabel").pack(anchor=tk.W)
        ttk.Label(
            header,
            text="Bulk crop human photos to 3.5 x 4.5 cm output with same filenames.",
            style="HeaderSub.TLabel",
        ).pack(anchor=tk.W, pady=(4, 0))

        content = ttk.Frame(root_frame, padding=(22, 18, 22, 12))
        content.pack(fill=tk.BOTH, expand=True)

        source_frame = ttk.LabelFrame(content, text="Folder")
        source_frame.pack(fill=tk.X)
        source_frame.columnconfigure(0, weight=1)

        self.folder_entry = ttk.Entry(source_frame, textvariable=self.folder_var)
        self.folder_entry.grid(row=0, column=0, sticky="ew", padx=(12, 8), pady=12)
        ttk.Button(source_frame, text="Browse", command=self.choose_folder).grid(row=0, column=1, padx=(0, 12), pady=12)

        settings_frame = ttk.LabelFrame(content, text="Output Settings")
        settings_frame.pack(fill=tk.X, pady=(14, 0))
        for col in range(4):
            settings_frame.columnconfigure(col, weight=1)

        ttk.Label(settings_frame, text="Output subfolder").grid(row=0, column=0, sticky=tk.W, padx=12, pady=(12, 4))
        ttk.Entry(settings_frame, textvariable=self.output_var).grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 12))

        ttk.Label(settings_frame, text="DPI").grid(row=0, column=1, sticky=tk.W, padx=12, pady=(12, 4))
        ttk.Spinbox(settings_frame, from_=72, to=1200, increment=25, textvariable=self.dpi_var, width=8).grid(
            row=1, column=1, sticky="ew", padx=12, pady=(0, 12)
        )

        ttk.Label(settings_frame, text="Face size %").grid(row=0, column=2, sticky=tk.W, padx=12, pady=(12, 4))
        head_frame = ttk.Frame(settings_frame)
        head_frame.grid(row=1, column=2, sticky="ew", padx=12, pady=(0, 12))
        head_frame.columnconfigure(0, weight=1)
        ttk.Scale(
            head_frame,
            from_=28,
            to=70,
            variable=self.head_var,
            command=lambda _value: self.head_label.config(text=f"{self.head_var.get()}%"),
        ).grid(row=0, column=0, sticky="ew")
        self.head_label = ttk.Label(head_frame, text=f"{self.head_var.get()}%", style="Muted.TLabel", width=5)
        self.head_label.grid(row=0, column=1, padx=(8, 0))
        ttk.Label(head_frame, text="Lower = wider crop, eyes stay centered", style="Muted.TLabel").grid(
            row=1,
            column=0,
            columnspan=2,
            sticky=tk.W,
        )

        ttk.Label(settings_frame, text="JPEG quality").grid(row=0, column=3, sticky=tk.W, padx=12, pady=(12, 4))
        ttk.Spinbox(settings_frame, from_=70, to=100, increment=1, textvariable=self.quality_var, width=8).grid(
            row=1, column=3, sticky="ew", padx=12, pady=(0, 12)
        )

        option_frame = ttk.Frame(content)
        option_frame.pack(fill=tk.X, pady=(12, 0))
        ttk.Checkbutton(option_frame, text="Include subfolders", variable=self.recursive_var).pack(side=tk.LEFT)
        ttk.Checkbutton(option_frame, text="Skip files when no face is detected", variable=self.skip_no_face_var).pack(
            side=tk.LEFT, padx=(24, 0)
        )

        action_frame = ttk.Frame(content)
        action_frame.pack(fill=tk.X, pady=(14, 0))
        self.start_button = ttk.Button(action_frame, text="Start Bulk Crop", style="Accent.TButton", command=self.start_processing)
        self.start_button.pack(side=tk.LEFT)
        self.open_button = ttk.Button(action_frame, text="Open Output Folder", command=self.open_output_folder, state=tk.DISABLED)
        self.open_button.pack(side=tk.LEFT, padx=(10, 0))
        ttk.Label(action_frame, textvariable=self.status_var, style="Muted.TLabel").pack(side=tk.LEFT, padx=(16, 0))

        self.progress = ttk.Progressbar(content, orient=tk.HORIZONTAL, mode="determinate")
        self.progress.pack(fill=tk.X, pady=(14, 0))

        log_frame = ttk.LabelFrame(content, text="Log")
        log_frame.pack(fill=tk.BOTH, expand=True, pady=(14, 0))
        self.log_text = scrolledtext.ScrolledText(
            log_frame,
            height=12,
            wrap=tk.WORD,
            font=("Consolas", 9),
            background="#ffffff",
            foreground="#1f2937",
            relief=tk.FLAT,
        )
        self.log_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.log("Ready. Output size is 3.5 x 4.5 cm. Default 300 DPI gives 413 x 531 pixels.")

        footer = ttk.Frame(root_frame, padding=(22, 0, 22, 14))
        footer.pack(fill=tk.X)
        ttk.Label(footer, text=BRAND_LINE, style="Muted.TLabel").pack(anchor=tk.W)

    def log(self, text: str) -> None:
        self.log_text.insert(tk.END, text.rstrip() + "\n")
        self.log_text.see(tk.END)

    def choose_folder(self) -> None:
        selected = filedialog.askdirectory(title="Select folder with photos")
        if selected:
            self.folder_var.set(selected)

    def validate_inputs(self) -> tuple[Path, Path, CropSettings] | None:
        folder = Path(self.folder_var.get().strip())
        if not folder.exists() or not folder.is_dir():
            messagebox.showerror(APP_NAME, "Please select a valid photo folder.")
            return None

        output_name = self.output_var.get().strip()
        if not output_name:
            messagebox.showerror(APP_NAME, "Please enter an output subfolder name.")
            return None
        if any(char in output_name for char in '<>:"/\\|?*'):
            messagebox.showerror(APP_NAME, "Use a simple output folder name without special path characters.")
            return None

        try:
            dpi = int(self.dpi_var.get())
            head_percent = int(self.head_var.get())
            quality = int(self.quality_var.get())
        except (tk.TclError, ValueError):
            messagebox.showerror(APP_NAME, "DPI, face size and quality must be numbers.")
            return None

        dpi = int(clamp(dpi, 72, 1200))
        head_percent = int(clamp(head_percent, 28, 70))
        quality = int(clamp(quality, 70, 100))

        output_dir = folder / output_name
        settings = CropSettings(
            dpi=dpi,
            head_percent=head_percent,
            jpeg_quality=quality,
            skip_no_face=bool(self.skip_no_face_var.get()),
        )
        return folder, output_dir, settings

    def start_processing(self) -> None:
        if self.worker and self.worker.is_alive():
            return

        values = self.validate_inputs()
        if values is None:
            return

        folder, output_dir, settings = values
        recursive = bool(self.recursive_var.get())
        image_count = len(collect_images(folder, output_dir, recursive))
        if image_count == 0:
            messagebox.showinfo(APP_NAME, "No supported image files found in this folder.")
            return

        self.output_path = output_dir
        self.progress.configure(value=0, maximum=image_count)
        self.start_button.configure(state=tk.DISABLED)
        self.open_button.configure(state=tk.DISABLED)
        self.status_var.set(f"Processing 0 of {image_count} images...")
        self.log("")
        self.log(f"Input: {folder}")
        self.log(f"Output: {output_dir}")
        self.log(f"Found {image_count} image(s).")

        self.worker = threading.Thread(
            target=self.run_processing,
            args=(folder, output_dir, recursive, settings),
            daemon=True,
        )
        self.worker.start()

    def run_processing(self, folder: Path, output_dir: Path, recursive: bool, settings: CropSettings) -> None:
        try:
            output_dir.mkdir(parents=True, exist_ok=True)

            def report(index: int, total: int, result: ProcessResult) -> None:
                self.events.put(("progress", (index, total, result)))

            stats = process_folder(folder, output_dir, recursive, settings, report)
            self.events.put(("done", stats))
        except Exception as exc:
            self.events.put(("error", f"{exc}\n{traceback.format_exc()}"))

    def poll_events(self) -> None:
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "progress":
                    index, total, result = payload  # type: ignore[misc]
                    self.progress.configure(value=index)
                    self.status_var.set(f"Processing {index} of {total} images...")
                    if result.status == "saved":
                        destination = result.destination if result.destination is not None else ""
                        self.log(f"OK      {result.source.name} -> {destination} ({result.message})")
                    elif result.status == "skipped":
                        self.log(f"SKIP    {result.source.name} ({result.message})")
                    else:
                        self.log(f"FAILED  {result.source.name} ({result.message})")
                elif kind == "done":
                    saved, skipped, failed, fallback = payload  # type: ignore[misc]
                    self.start_button.configure(state=tk.NORMAL)
                    if self.output_path and self.output_path.exists():
                        self.open_button.configure(state=tk.NORMAL)
                    self.status_var.set(f"Done. Saved {saved}, skipped {skipped}, failed {failed}.")
                    self.log(
                        f"Done. Saved: {saved}. Center fallback: {fallback}. Skipped: {skipped}. Failed: {failed}."
                    )
                    if failed:
                        messagebox.showwarning(APP_NAME, "Finished with some failed files. Check the log for details.")
                    else:
                        messagebox.showinfo(APP_NAME, "Passport photo crop completed.")
                elif kind == "error":
                    self.start_button.configure(state=tk.NORMAL)
                    self.status_var.set("Stopped because of an error.")
                    self.log(str(payload))
                    messagebox.showerror(APP_NAME, "Processing stopped. Check the log for details.")
        except queue.Empty:
            pass
        self.root.after(100, self.poll_events)

    def open_output_folder(self) -> None:
        if self.output_path and self.output_path.exists():
            os.startfile(self.output_path)


def run_cli(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Bulk crop photos to 3.5 x 4.5 cm passport size.")
    parser.add_argument("folder", type=Path, help="Input folder containing photos")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_DIR, help="Output subfolder name")
    parser.add_argument("--recursive", action="store_true", help="Include subfolders")
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI, help="Output DPI")
    parser.add_argument(
        "--head-percent",
        type=int,
        default=DEFAULT_HEAD_PERCENT,
        help="Detected face height as output percentage",
    )
    parser.add_argument("--quality", type=int, default=95, help="JPEG/WebP quality")
    parser.add_argument("--skip-no-face", action="store_true", help="Skip files where no face is detected")
    args = parser.parse_args(argv)

    folder = args.folder.resolve()
    if not folder.is_dir():
        print(f"Input folder does not exist: {folder}", file=sys.stderr)
        return 2

    output_name = str(args.output).strip()
    if not output_name or any(char in output_name for char in '<>:"/\\|?*'):
        print("Use a simple output subfolder name.", file=sys.stderr)
        return 2

    output_dir = folder / output_name
    settings = CropSettings(
        dpi=int(clamp(args.dpi, 72, 1200)),
        head_percent=int(clamp(args.head_percent, 28, 70)),
        jpeg_quality=int(clamp(args.quality, 70, 100)),
        skip_no_face=bool(args.skip_no_face),
    )
    total = len(collect_images(folder, output_dir, args.recursive))
    print(f"Found {total} image(s). Output: {output_dir}")

    def report(index: int, total_count: int, result: ProcessResult) -> None:
        if result.status == "saved":
            print(f"[{index}/{total_count}] OK {result.source.name} ({result.message})")
        elif result.status == "skipped":
            print(f"[{index}/{total_count}] SKIP {result.source.name} ({result.message})")
        else:
            print(f"[{index}/{total_count}] FAILED {result.source.name} ({result.message})")

    saved, skipped, failed, fallback = process_folder(folder, output_dir, args.recursive, settings, report)
    print(f"Done. Saved={saved}, fallback={fallback}, skipped={skipped}, failed={failed}")
    return 1 if failed else 0


def main() -> int:
    make_windows_dpi_aware()
    if len(sys.argv) > 1:
        return run_cli(sys.argv[1:])

    root = tk.Tk()
    PassportCropperApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

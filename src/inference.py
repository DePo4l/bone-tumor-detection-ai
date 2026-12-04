"""Shared YOLO inference, clinical triage, and bounding-box visualization."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError
from ultralytics import YOLO

from src.prepare_data import CLASS_NAMES

DEFAULT_WEIGHTS_PATH = Path("runs/detect/bone_cancer/weights/best.pt")
CLASS_COLORS: dict[str, str] = {"malignant": "#E53935", "benign": "#FB8C00"}


@dataclass(frozen=True)
class Detection:
    """Single bounding-box prediction from YOLO."""

    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]


@dataclass(frozen=True)
class PredictionResult:
    """Image-level clinical triage result and box detections."""

    status: str
    max_confidence: float
    detections: list[Detection]


def load_model(weights_path: Path = DEFAULT_WEIGHTS_PATH) -> YOLO:
    """Load a trained Ultralytics YOLO model from weights_path."""
    path = Path(weights_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Model weights not found at {path}. Run src/train.py first to train the model."
        )
    return YOLO(str(path))


def _scale_high_bit_depth_to_uint8(img: Image.Image) -> Image.Image:
    """Normalize 16-bit/32-bit/float single-channel images safely into uint8 [0, 255]."""
    arr = np.nan_to_num(np.asarray(img, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    min_val = float(arr.min())
    max_val = float(arr.max())

    if max_val > min_val:
        scaled = np.clip((arr - min_val) / (max_val - min_val) * 255.0, 0.0, 255.0).astype(
            np.uint8
        )
    elif max_val <= 0.0:
        scaled = np.zeros(arr.shape, dtype=np.uint8)
    elif img.mode.startswith("I;16"):
        fill_val = max(1, min(255, round(max_val * 255.0 / 65535.0)))
        scaled = np.full(arr.shape, fill_val, dtype=np.uint8)
    elif img.mode == "F" and max_val <= 1.0:
        fill_val = max(1, min(255, round(max_val * 255.0)))
        scaled = np.full(arr.shape, fill_val, dtype=np.uint8)
    else:
        fill_val = max(1, min(255, round(max_val)))
        scaled = np.full(arr.shape, fill_val, dtype=np.uint8)

    return Image.fromarray(scaled, mode="L")


def open_rgb_image(source: Image.Image | Path | str | bytes) -> Image.Image:
    """Decode and normalize an X-ray image (grayscale, RGBA, 16-bit, path, or bytes) to RGB."""
    try:
        if isinstance(source, Image.Image):
            img = source
            img.load()
        elif isinstance(source, (Path, str)):
            with Image.open(source) as opened:
                opened.load()
                img = opened.copy()
        elif isinstance(source, (bytes, bytearray)):
            with Image.open(BytesIO(source)) as opened:
                opened.load()
                img = opened.copy()
        else:
            raise TypeError(f"Unsupported image source type: {type(source).__name__}")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Invalid or corrupted image: {exc}") from exc

    if img.mode.startswith("I;16") or img.mode in {"I", "F"}:
        img = _scale_high_bit_depth_to_uint8(img)

    return img.copy() if img.mode == "RGB" else img.convert("RGB")


def classify_detections(detections: list[Detection]) -> tuple[str, float]:
    """Apply clinical safety triage priority (malignant > benign > normal)."""
    if not detections:
        return ("normal", 0.0)

    malignant_confs = [d.confidence for d in detections if d.class_name == "malignant"]
    if malignant_confs:
        return ("malignant", float(max(malignant_confs)))

    benign_confs = [d.confidence for d in detections if d.class_name == "benign"]
    if benign_confs:
        return ("benign", float(max(benign_confs)))

    return ("normal", 0.0)


def predict_image(
    model: Any,
    image: Image.Image | Path | str | bytes,
    conf: float = 0.25,
    iou: float = 0.45,
    agnostic_nms: bool = True,
) -> PredictionResult:
    """Run YOLO inference on an image and return triaged image status plus detections."""
    rgb_image = open_rgb_image(image)
    results = model.predict(
        source=rgb_image, conf=conf, iou=iou, agnostic_nms=agnostic_nms, verbose=False
    )

    detections: list[Detection] = []
    if results and results[0].boxes is not None:
        boxes = results[0].boxes
        for raw_cls, raw_conf, raw_xyxy in zip(
            boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist()
        ):
            class_id = int(raw_cls)
            class_name = CLASS_NAMES.get(class_id, str(class_id))
            x1, y1, x2, y2 = (float(v) for v in raw_xyxy[:4])
            detections.append(
                Detection(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=float(raw_conf),
                    bbox=(x1, y1, x2, y2),
                )
            )

    status, max_confidence = classify_detections(detections)
    return PredictionResult(status=status, max_confidence=max_confidence, detections=detections)


def draw_detections(image: Image.Image, detections: list[Detection]) -> Image.Image:
    """Draw resolution-scaled bounding boxes and label banners onto a fresh RGB copy."""
    canvas = image.copy() if image.mode == "RGB" else image.convert("RGB")
    if not detections:
        return canvas

    draw = ImageDraw.Draw(canvas)
    short_side = min(canvas.width, canvas.height)
    stroke = max(3, round(short_side / 250))
    font_size = max(14, round(short_side / 36))
    font = ImageFont.load_default(size=font_size)
    pad_x, pad_y = max(6, font_size // 3), max(4, font_size // 5)

    for det in detections:
        color = CLASS_COLORS.get(det.class_name, "#FB8C00")
        x1, y1, x2, y2 = det.bbox
        draw.rectangle([x1, y1, x2, y2], outline=color, width=stroke)

        label = f"{det.class_name.title()} {det.confidence:.0%}"
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        banner_w = (right - left) + 2 * pad_x
        banner_h = (bottom - top) + 2 * pad_y

        banner_x1 = max(0.0, min(x1, max(0.0, canvas.width - banner_w)))
        banner_y1 = y1 - banner_h if y1 - banner_h >= 0.0 else max(0.0, y1)
        draw.rectangle(
            [banner_x1, banner_y1, banner_x1 + banner_w, banner_y1 + banner_h],
            fill=color,
        )
        draw.text(
            (banner_x1 + pad_x - left, banner_y1 + pad_y - top),
            label,
            fill="#FFFFFF",
            font=font,
        )

    return canvas

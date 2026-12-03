"""YOLO11s training pipeline tailored for BTXRD bone radiographs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from ultralytics import YOLO

DEFAULT_DATA_YAML = Path("data/yolo_btxrd/data.yaml")


def build_train_kwargs(
    data_yaml: Path,
    epochs: int = 60,
    batch: int = 16,
    imgsz: int = 640,
    patience: int = 15,
    workers: int = 4,
    seed: int = 42,
    project: Path = Path("runs/detect"),
    name: str = "bone_cancer",
    device: str | None = None,
) -> dict[str, Any]:
    """Build Ultralytics training configuration with grayscale-safe X-ray augmentations."""
    data_path = Path(data_yaml)
    if not data_path.is_file():
        raise FileNotFoundError(
            f"Dataset YAML not found at {data_path}. Run src/prepare_data.py first."
        )

    selected_device = device if device is not None else ("0" if torch.cuda.is_available() else "cpu")
    return {
        "data": str(data_path.resolve()),
        "epochs": epochs,
        "batch": batch,
        "imgsz": imgsz,
        "patience": patience,
        "workers": workers,
        "seed": seed,
        "project": str(Path(project).resolve()),
        "name": name,
        "exist_ok": True,
        "device": selected_device,
        "amp": True,
        "hsv_h": 0.0,
        "hsv_s": 0.0,
        "hsv_v": 0.2,
        "degrees": 10.0,
        "scale": 0.3,
        "fliplr": 0.5,
        "flipud": 0.0,
    }


def train_model(weights: str = "yolo11s.pt", **kwargs: Any) -> Path:
    """Train a YOLO model and return the path to best.pt."""
    model = YOLO(weights)
    results = model.train(**kwargs)
    trainer = getattr(model, "trainer", None)
    best = getattr(trainer, "best", None)
    if best is not None:
        return Path(best)
    save_dir = getattr(results, "save_dir", None)
    if save_dir is not None:
        return Path(save_dir) / "weights" / "best.pt"
    project = Path(kwargs.get("project", "runs/detect"))
    name = str(kwargs.get("name", "bone_cancer"))
    return project / name / "weights" / "best.pt"


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for training YOLO11s on the prepared BTXRD dataset."""
    parser = argparse.ArgumentParser(description="Train YOLO11s on BTXRD bone radiographs.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML, help="Path to data.yaml")
    parser.add_argument("--weights", type=str, default="yolo11s.pt", help="Pretrained YOLO weights")
    parser.add_argument("--epochs", type=int, default=60, help="Maximum training epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader worker processes")
    parser.add_argument("--device", type=str, default=None, help="CUDA device id or 'cpu'")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args(argv)

    kwargs = build_train_kwargs(
        data_yaml=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        patience=args.patience,
        workers=args.workers,
        seed=args.seed,
        device=args.device,
    )
    best_pt = train_model(weights=args.weights, **kwargs)
    print(f"Training complete. Best weights saved at: {best_pt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

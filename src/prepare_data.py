"""Prepare the BTXRD bone tumor dataset in Ultralytics YOLO format."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import openpyxl
import yaml
from sklearn.model_selection import train_test_split

CLASS_NAMES: dict[int, str] = {0: "benign", 1: "malignant"}

SUBTYPE_TO_CLASS_ID: dict[str, int] = {
    "osteochondroma": 0,
    "multiple osteochondromas": 0,
    "simple bone cyst": 0,
    "giant cell tumor": 0,
    "osteofibroma": 0,
    "synovial osteochondroma": 0,
    "other bt": 0,
    "osteosarcoma": 1,
    "other mt": 1,
}


def map_subtype_to_class_id(label: str) -> int:
    """Map a BTXRD subtype label to YOLO class ID (0: benign, 1: malignant)."""
    normalized = label.strip().lower()
    if normalized not in SUBTYPE_TO_CLASS_ID:
        raise ValueError(f"Unknown subtype label: {label!r}")
    return SUBTYPE_TO_CLASS_ID[normalized]


def labelme_rect_to_yolo(
    points: list[list[float]], width: int, height: int
) -> tuple[float, float, float, float] | None:
    """Convert LabelMe 2-point rectangle coordinates to normalized YOLO (xc, yc, bw, bh)."""
    if width <= 0 or height <= 0 or len(points) < 2:
        return None
    (x1, y1), (x2, y2) = points[0], points[1]
    x_min, x_max = sorted((float(x1), float(x2)))
    y_min, y_max = sorted((float(y1), float(y2)))

    x_min = max(0.0, min(x_min, float(width)))
    x_max = max(0.0, min(x_max, float(width)))
    y_min = max(0.0, min(y_min, float(height)))
    y_max = max(0.0, min(y_max, float(height)))

    bw = (x_max - x_min) / width
    bh = (y_max - y_min) / height
    if bw <= 0.0 or bh <= 0.0:
        return None

    xc = ((x_min + x_max) / 2.0) / width
    yc = ((y_min + y_max) / 2.0) / height
    return (xc, yc, bw, bh)


def parse_annotation_json(json_path: Path) -> list[tuple[int, float, float, float, float]]:
    """Parse rectangle annotations from a LabelMe JSON file into YOLO boxes."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    width = int(data["imageWidth"])
    height = int(data["imageHeight"])
    boxes: list[tuple[int, float, float, float, float]] = []

    for shape in data.get("shapes", []):
        if shape.get("shape_type") != "rectangle":
            continue
        class_id = map_subtype_to_class_id(shape["label"])
        yolo_box = labelme_rect_to_yolo(shape["points"], width=width, height=height)
        if yolo_box is not None:
            boxes.append((class_id, *yolo_box))

    return boxes


def load_btxrd_metadata(xlsx_path: Path) -> list[dict[str, str]]:
    """Load image IDs and 3-class image labels (normal/benign/malignant) from dataset.xlsx."""
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    try:
        ws = wb.active
        rows = ws.iter_rows(values_only=True)
        header = [str(col).strip() if col is not None else "" for col in next(rows)]
        idx = {name: i for i, name in enumerate(header)}
        required = ("image_id", "tumor", "benign", "malignant")
        missing = [col for col in required if col not in idx]
        if missing:
            raise ValueError(f"Missing required columns in {xlsx_path}: {missing}")

        records: list[dict[str, str]] = []
        for row in rows:
            image_id = row[idx["image_id"]]
            if image_id is None:
                continue
            is_malignant = int(row[idx["malignant"]] or 0) == 1
            is_benign = int(row[idx["benign"]] or 0) == 1
            is_tumor = int(row[idx["tumor"]] or 0) == 1

            if is_malignant:
                image_label = "malignant"
            elif is_benign:
                image_label = "benign"
            elif not is_tumor:
                image_label = "normal"
            else:
                raise ValueError(f"Ambiguous tumor label for {image_id!r}")

            records.append({"image_id": str(image_id).strip(), "image_label": image_label})
        return records
    finally:
        wb.close()


def stratified_split_records(
    records: list[dict[str, str]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[dict[str, str]]]:
    """Split records into stratified train/val/test subsets."""
    if not (0.0 < train_ratio < 1.0) or not (0.0 < val_ratio < 1.0 - train_ratio):
        raise ValueError(f"Invalid split ratios: train_ratio={train_ratio}, val_ratio={val_ratio}")

    labels = [r["image_label"] for r in records]
    train_recs, temp_recs = train_test_split(
        records,
        train_size=train_ratio,
        stratify=labels,
        random_state=seed,
    )
    temp_labels = [r["image_label"] for r in temp_recs]
    val_fraction_of_temp = val_ratio / (1.0 - train_ratio)
    val_recs, test_recs = train_test_split(
        temp_recs,
        train_size=val_fraction_of_temp,
        stratify=temp_labels,
        random_state=seed,
    )
    return {"train": list(train_recs), "val": list(val_recs), "test": list(test_recs)}


def _link_or_copy(src: Path, dst: Path) -> None:
    """Create an NTFS hardlink from src to dst, falling back to shutil.copy2."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def prepare_yolo_dataset(btxrd_dir: Path, output_dir: Path, seed: int = 42) -> Path:
    """Convert BTXRD metadata and LabelMe annotations into a stratified YOLO dataset."""
    btxrd_dir = Path(btxrd_dir)
    output_dir = Path(output_dir)

    records = load_btxrd_metadata(btxrd_dir / "dataset.xlsx")
    splits = stratified_split_records(records, train_ratio=0.70, val_ratio=0.15, seed=seed)

    for sub in ("images", "labels"):
        target = output_dir / sub
        if target.exists():
            shutil.rmtree(target)
        for split in ("train", "val", "test"):
            (target / split).mkdir(parents=True, exist_ok=True)

    images_dir = btxrd_dir / "images"
    annotations_dir = btxrd_dir / "Annotations"
    manifest_rows: list[dict[str, str | int]] = []

    for split in ("train", "val", "test"):
        for rec in splits[split]:
            image_id = rec["image_id"]
            src_img = images_dir / image_id
            if not src_img.is_file():
                raise FileNotFoundError(f"Missing BTXRD image: {src_img}")

            dst_img = output_dir / "images" / split / image_id
            _link_or_copy(src_img, dst_img)

            stem = Path(image_id).stem
            ann_path = annotations_dir / f"{stem}.json"
            boxes = parse_annotation_json(ann_path) if ann_path.is_file() else []

            label_path = output_dir / "labels" / split / f"{stem}.txt"
            if boxes:
                lines = [
                    f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"
                    for cls_id, xc, yc, bw, bh in boxes
                ]
                label_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            else:
                label_path.write_text("", encoding="utf-8")

            manifest_rows.append(
                {
                    "image_id": image_id,
                    "split": split,
                    "image_label": rec["image_label"],
                    "num_boxes": len(boxes),
                }
            )

    manifest_path = output_dir / "split_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "split", "image_label", "num_boxes"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    data_yaml_path = output_dir / "data.yaml"
    data_yaml = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": CLASS_NAMES,
    }
    data_yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    return data_yaml_path


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for BTXRD-to-YOLO dataset preparation."""
    parser = argparse.ArgumentParser(description="Prepare BTXRD dataset in YOLO format.")
    parser.add_argument(
        "--btxrd-dir",
        type=Path,
        default=Path("../Photo/BTXRD/BTXRD"),
        help="Path to raw BTXRD directory containing dataset.xlsx, images/, Annotations/",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/yolo_btxrd"),
        help="Output directory for prepared YOLO dataset",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for stratified split")
    args = parser.parse_args(argv)

    data_yaml = prepare_yolo_dataset(args.btxrd_dir, args.output_dir, seed=args.seed)
    manifest_path = args.output_dir / "split_manifest.csv"
    with manifest_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    split_counts = Counter(r["split"] for r in rows)
    label_counts = Counter(r["image_label"] for r in rows)
    total_boxes = sum(int(r["num_boxes"]) for r in rows)

    print(f"Prepared YOLO dataset: {data_yaml}")
    print(f"Manifest: {manifest_path}")
    print(
        f"Total images: {len(rows)} "
        f"(train={split_counts['train']}, val={split_counts['val']}, test={split_counts['test']})"
    )
    print(
        f"Class distribution: normal={label_counts['normal']}, "
        f"benign={label_counts['benign']}, malignant={label_counts['malignant']}"
    )
    print(f"Total bounding boxes: {total_boxes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

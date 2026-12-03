import json
from pathlib import Path
import pytest
from src.prepare_data import (
    labelme_rect_to_yolo,
    map_subtype_to_class_id,
    parse_annotation_json,
    stratified_split_records,
)


def test_map_subtype_to_class_id_valid_and_normalized():
    assert map_subtype_to_class_id("osteosarcoma") == 1
    assert map_subtype_to_class_id(" Other MT ") == 1
    assert map_subtype_to_class_id("osteochondroma") == 0
    assert map_subtype_to_class_id("giant cell tumor") == 0


def test_map_subtype_to_class_id_unknown_raises():
    with pytest.raises(ValueError, match="Unknown subtype"):
        map_subtype_to_class_id("unknown_lesion")


def test_labelme_rect_to_yolo_normal_inverted_clamped_and_degenerate():
    assert labelme_rect_to_yolo([[100, 50], [300, 150]], width=400, height=200) == pytest.approx(
        (0.5, 0.5, 0.5, 0.5)
    )
    # Inverted coordinates (x1 > x2, y1 > y2)
    assert labelme_rect_to_yolo([[300, 150], [100, 50]], width=400, height=200) == pytest.approx(
        (0.5, 0.5, 0.5, 0.5)
    )
    # Out-of-bounds clamping
    assert labelme_rect_to_yolo([[-20, -10], [450, 210]], width=400, height=200) == pytest.approx(
        (0.5, 0.5, 1.0, 1.0)
    )
    # Zero-area box returns None
    assert labelme_rect_to_yolo([[50, 50], [50, 100]], width=400, height=200) is None


def test_parse_annotation_json_reads_rectangles_only(tmp_path: Path):
    ann = {
        "imageWidth": 400,
        "imageHeight": 200,
        "shapes": [
            {"label": "osteosarcoma", "shape_type": "rectangle", "points": [[100, 50], [300, 150]]},
            {"label": "osteosarcoma", "shape_type": "polygon", "points": [[10, 10], [20, 20], [30, 10]]},
        ],
    }
    p = tmp_path / "sample.json"
    p.write_text(json.dumps(ann), encoding="utf-8")
    boxes = parse_annotation_json(p)
    assert len(boxes) == 1
    assert boxes[0][0] == 1
    assert boxes[0][1:] == pytest.approx((0.5, 0.5, 0.5, 0.5))


def test_stratified_split_preserves_counts_and_disjoint_ids():
    records = (
        [{"image_id": f"n{i}.jpg", "image_label": "normal"} for i in range(60)]
        + [{"image_id": f"b{i}.jpg", "image_label": "benign"} for i in range(40)]
        + [{"image_id": f"m{i}.jpg", "image_label": "malignant"} for i in range(20)]
    )
    splits = stratified_split_records(records, train_ratio=0.70, val_ratio=0.15, seed=42)
    assert set(splits.keys()) == {"train", "val", "test"}
    ids = [r["image_id"] for s in splits.values() for r in s]
    assert len(ids) == len(set(ids)) == 120
    for split_recs in splits.values():
        labels = {r["image_label"] for r in split_recs}
        assert labels == {"normal", "benign", "malignant"}

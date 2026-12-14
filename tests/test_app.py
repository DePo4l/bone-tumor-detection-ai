import json
from pathlib import Path

import pytest

from app import (
    format_detections_table,
    format_per_class_table,
    list_sample_images,
    load_default_threshold,
    load_eval_metrics,
)
from src.inference import Detection


def test_load_default_threshold_reads_metrics_or_falls_back(tmp_path: Path):
    assert load_default_threshold(tmp_path / "missing.json") == pytest.approx(0.25)

    p = tmp_path / "metrics.json"
    p.write_text(json.dumps({"optimal_conf_threshold": 0.35}), encoding="utf-8")
    assert load_default_threshold(p) == pytest.approx(0.35)

    bad = tmp_path / "bad.json"
    bad.write_text("{broken json", encoding="utf-8")
    assert load_default_threshold(bad) == pytest.approx(0.25)


def test_load_default_threshold_handles_invalid_values(tmp_path: Path):
    missing_key = tmp_path / "no_key.json"
    missing_key.write_text(json.dumps({"other": 0.5}), encoding="utf-8")
    assert load_default_threshold(missing_key) == pytest.approx(0.25)

    bad_type = tmp_path / "bad_type.json"
    bad_type.write_text(json.dumps({"optimal_conf_threshold": "high"}), encoding="utf-8")
    assert load_default_threshold(bad_type) == pytest.approx(0.25)

    bool_val = tmp_path / "bool.json"
    bool_val.write_text(json.dumps({"optimal_conf_threshold": True}), encoding="utf-8")
    assert load_default_threshold(bool_val) == pytest.approx(0.25)


def test_load_eval_metrics_returns_dict_or_none(tmp_path: Path):
    assert load_eval_metrics(tmp_path / "missing.json") is None

    invalid = tmp_path / "invalid.json"
    invalid.write_text("{broken", encoding="utf-8")
    assert load_eval_metrics(invalid) is None

    not_dict = tmp_path / "list.json"
    not_dict.write_text("[1, 2, 3]", encoding="utf-8")
    assert load_eval_metrics(not_dict) is None

    valid = tmp_path / "metrics.json"
    payload = {"optimal_conf_threshold": 0.1, "btxrd_classification": {"accuracy": 0.78}}
    valid.write_text(json.dumps(payload), encoding="utf-8")
    assert load_eval_metrics(valid) == payload


def test_format_detections_table_and_list_samples(tmp_path: Path):
    dets = [Detection(1, "malignant", 0.875, (10.2, 20.6, 100.4, 200.9))]
    rows = format_detections_table(dets)
    assert len(rows) == 1
    assert rows[0]["No"] == 1
    assert rows[0]["Kelas"] == "Malignant (Kanker Ganas)"
    assert rows[0]["Confidence"] == "87.5%"
    assert rows[0]["Bounding Box (x1, y1, x2, y2)"] == "(10, 21, 100, 201)"

    assert format_detections_table([]) == []
    benign_rows = format_detections_table([Detection(0, "benign", 0.5, (1.0, 2.0, 3.0, 4.0))])
    assert benign_rows[0]["Kelas"] == "Benign (Tumor Jinak)"

    assert list_sample_images(tmp_path / "none") == []
    for i in range(5):
        (tmp_path / f"img_{i}.jpeg").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")
    samples = list_sample_images(tmp_path, limit=3)
    assert len(samples) == 3
    assert [p.name for p in samples] == ["img_0.jpeg", "img_1.jpeg", "img_2.jpeg"]


def test_format_per_class_table_handles_valid_and_missing():
    assert format_per_class_table(None) == []
    sample = {
        "btxrd_classification": {
            "per_class": {
                "normal": {"precision": 0.813, "recall": 0.94, "f1": 0.872, "support": 282},
                "malignant": {"precision": 0.773, "recall": 0.654, "f1": 0.708, "support": 52},
            }
        }
    }
    rows = format_per_class_table(sample)
    assert len(rows) == 2
    assert rows[0]["Kelas"] == "Normal (Tulang Sehat)"
    assert rows[0]["Recall"] == "94.0%"
    assert rows[1]["Jumlah Uji"] == 52


def test_app_renders_minimal_ui_without_exceptions():
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=15).run()
    assert not at.exception
    assert len(at.title) == 1
    assert at.title[0].value == "Deteksi Tumor Tulang"

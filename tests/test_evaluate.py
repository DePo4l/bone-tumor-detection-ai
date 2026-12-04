import csv
import json
from pathlib import Path

import pytest
from PIL import Image

from src.evaluate import (
    LABELS_3CLASS,
    LABELS_ROBOFLOW,
    compute_classification_metrics,
    evaluate_roboflow_external,
    run_evaluation,
    save_confusion_matrix,
    select_optimal_threshold,
)
from src.inference import Detection


def test_select_optimal_threshold_respects_malignant_recall_floor():
    y_true = ["normal", "benign", "malignant", "malignant"]
    dets = [
        [Detection(0, "benign", 0.20, (0, 0, 10, 10))],  # false positive below 0.25
        [Detection(0, "benign", 0.60, (0, 0, 10, 10))],
        [Detection(1, "malignant", 0.50, (0, 0, 10, 10))],
        [Detection(1, "malignant", 0.40, (0, 0, 10, 10))],
    ]
    thr, info = select_optimal_threshold(y_true, dets, thresholds=[0.15, 0.30, 0.60])
    assert thr == pytest.approx(0.30)
    assert info["per_class"]["malignant"]["recall"] == pytest.approx(1.0)


def test_select_optimal_threshold_fallback_when_recall_floor_unmet():
    y_true = ["normal", "malignant", "malignant"]
    dets = [
        [],
        [Detection(1, "malignant", 0.20, (0, 0, 10, 10))],
        [],  # impossible to reach >= 0.80 recall (max is 0.50)
    ]
    thr, info = select_optimal_threshold(y_true, dets, thresholds=[0.15, 0.50])
    assert thr == pytest.approx(0.15)
    assert info["per_class"]["malignant"]["recall"] == pytest.approx(0.5)


def test_compute_classification_metrics_and_save_cm(tmp_path: Path):
    y_true = ["normal", "benign", "malignant"]
    y_pred = ["normal", "benign", "malignant"]
    m = compute_classification_metrics(y_true, y_pred, LABELS_3CLASS)
    assert m["accuracy"] == pytest.approx(1.0)
    assert m["macro_f1"] == pytest.approx(1.0)
    assert m["confusion_matrix"] == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]

    out_png = tmp_path / "cm.png"
    save_confusion_matrix(m["confusion_matrix"], LABELS_3CLASS, "Test CM", out_png)
    assert out_png.exists() and out_png.stat().st_size > 0


def _make_fake_model(pred_by_size: dict[tuple[int, int], list[tuple[int, float]]]):
    class FakeTensor:
        def __init__(self, data):
            self._data = data

        def tolist(self):
            return self._data

    class FakeBoxes:
        def __init__(self, preds):
            self.cls = FakeTensor([float(c) for c, _ in preds])
            self.conf = FakeTensor([float(s) for _, s in preds])
            self.xyxy = FakeTensor([[1.0, 1.0, 10.0, 10.0] for _ in preds])

    class FakeResult:
        def __init__(self, preds):
            self.boxes = FakeBoxes(preds) if preds else None

    class FakeBoxMetrics:
        mp = 0.72
        mr = 0.65
        map50 = 0.58
        map = 0.36

    class FakeValResult:
        box = FakeBoxMetrics()

    class FakeModel:
        def __init__(self):
            self.val_calls = []

        def predict(self, source, conf, iou, agnostic_nms=True, verbose=False):
            raw = pred_by_size.get(source.size, [])
            filtered = [(c, s) for c, s in raw if s >= conf]
            return [FakeResult(filtered)]

        def val(self, **kwargs):
            self.val_calls.append(kwargs)
            return FakeValResult()

    return FakeModel()


def test_evaluate_roboflow_external_strips_headers_and_maps_binary(tmp_path: Path):
    rf_dir = tmp_path / "roboflow_test"
    rf_dir.mkdir()
    # Use distinct image widths to drive deterministic fake predictions
    Image.new("L", (20, 20), color=100).save(rf_dir / "norm.jpg")
    Image.new("L", (21, 20), color=100).save(rf_dir / "ben.jpg")
    Image.new("L", (22, 20), color=100).save(rf_dir / "mal.jpg")

    with (rf_dir / "_classes.csv").open("w", encoding="utf-8", newline="") as f:
        # Deliberately include leading spaces in CSV headers just like Roboflow export
        f.write("filename, cancer, normal\n")
        f.write("norm.jpg, 0, 1\n")
        f.write("ben.jpg, 1, 0\n")
        f.write("mal.jpg, 1, 0\n")

    model = _make_fake_model(
        {
            (20, 20): [],
            (21, 20): [(0, 0.55)],  # benign detection maps to cancer
            (22, 20): [(1, 0.75)],  # malignant detection maps to cancer
        }
    )
    out_dir = tmp_path / "eval_out"
    metrics = evaluate_roboflow_external(model, rf_dir, conf=0.30, output_dir=out_dir)

    assert metrics["labels"] == LABELS_ROBOFLOW
    assert metrics["num_images"] == 3
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["macro_f1"] == pytest.approx(1.0)
    assert (out_dir / "confusion_matrix_roboflow.png").is_file()


def test_run_evaluation_end_to_end_saves_metrics_and_cms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    ds = tmp_path / "yolo_btxrd"
    (ds / "images" / "val").mkdir(parents=True)
    (ds / "images" / "test").mkdir(parents=True)
    (ds / "data.yaml").write_text("path: .\nnames:\n  0: benign\n  1: malignant\n", encoding="utf-8")

    rows = [
        ("val_norm.jpeg", "val", "normal", 0, (30, 30), []),
        ("val_ben.jpeg", "val", "benign", 1, (31, 30), [(0, 0.50)]),
        ("val_mal.jpeg", "val", "malignant", 1, (32, 30), [(1, 0.45)]),
        ("test_norm.jpeg", "test", "normal", 0, (40, 30), []),
        ("test_ben.jpeg", "test", "benign", 1, (41, 30), [(0, 0.60)]),
        ("test_mal.jpeg", "test", "malignant", 1, (42, 30), [(1, 0.55)]),
    ]
    pred_by_size = {size: preds for _, _, _, _, size, preds in rows}

    with (ds / "split_manifest.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "split", "image_label", "num_boxes"])
        for img_id, split, label, n_boxes, size, _ in rows:
            Image.new("L", size, color=120).save(ds / "images" / split / img_id)
            writer.writerow([img_id, split, label, n_boxes])

    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    fake_model = _make_fake_model(pred_by_size)
    monkeypatch.setattr("src.evaluate.load_model", lambda path: fake_model)

    out_dir = tmp_path / "runs_eval"
    summary = run_evaluation(weights, ds, out_dir, roboflow_test_dir=None)

    assert len(fake_model.val_calls) == 1
    assert fake_model.val_calls[0]["split"] == "test"
    assert fake_model.val_calls[0]["workers"] == 0
    assert fake_model.val_calls[0]["batch"] == 8

    assert summary["btxrd_detection"]["map50"] == pytest.approx(0.58)
    assert summary["btxrd_detection"]["map50_95"] == pytest.approx(0.36)
    assert summary["btxrd_classification"]["accuracy"] == pytest.approx(1.0)
    assert summary["btxrd_classification"]["macro_f1"] == pytest.approx(1.0)
    assert summary["roboflow_external"] is None

    metrics_file = out_dir / "metrics.json"
    assert metrics_file.is_file()
    loaded = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert loaded["optimal_conf_threshold"] == summary["optimal_conf_threshold"]
    assert (out_dir / "confusion_matrix_btxrd.png").is_file()

"""Evaluation pipeline for BTXRD (detection + 3-class triage) and Roboflow external test."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src.inference import (
    DEFAULT_WEIGHTS_PATH,
    Detection,
    classify_detections,
    load_model,
    predict_image,
)

LABELS_3CLASS = ["normal", "benign", "malignant"]
LABELS_ROBOFLOW = ["normal", "cancer"]
DEFAULT_DATASET_DIR = Path("data/yolo_btxrd")
DEFAULT_OUTPUT_DIR = Path("runs/eval")
CANDIDATE_THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(13)]
VAL_SCAN_CONF = 0.05


def compute_classification_metrics(
    y_true: list[str], y_pred: list[str], labels: list[str]
) -> dict[str, Any]:
    """Compute accuracy, Macro-F1, per-class precision/recall/F1, and confusion matrix."""
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty and of equal length.")

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    return {
        "labels": list(labels),
        "num_images": len(y_true),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class": {
            label: {
                "precision": float(report[label]["precision"]),
                "recall": float(report[label]["recall"]),
                "f1": float(report[label]["f1-score"]),
                "support": int(report[label]["support"]),
            }
            for label in labels
        },
        "confusion_matrix": cm.tolist(),
    }


def select_optimal_threshold(
    y_true: list[str],
    detections_per_image: list[list[Detection]],
    thresholds: list[float] | None = None,
    min_malignant_recall: float = 0.80,
) -> tuple[float, dict[str, Any]]:
    """Select the confidence threshold maximizing Macro-F1 subject to malignant recall floor."""
    if not y_true or len(y_true) != len(detections_per_image):
        raise ValueError("y_true and detections_per_image must be non-empty and of equal length.")

    candidate_list = CANDIDATE_THRESHOLDS if thresholds is None else list(thresholds)
    if not candidate_list:
        raise ValueError("thresholds must contain at least one candidate value.")

    evaluated: list[tuple[float, dict[str, Any]]] = []
    for raw_thr in candidate_list:
        thr = float(raw_thr)
        y_pred = [
            classify_detections([det for det in dets if det.confidence >= thr])[0]
            for dets in detections_per_image
        ]
        metrics = compute_classification_metrics(y_true, y_pred, LABELS_3CLASS)
        evaluated.append((thr, metrics))

    meeting_floor = [
        (thr, metrics)
        for thr, metrics in evaluated
        if metrics["per_class"]["malignant"]["recall"] >= min_malignant_recall
    ]

    if meeting_floor:
        best_thr, best_metrics = max(
            meeting_floor,
            key=lambda item: (
                item[1]["macro_f1"],
                item[1]["per_class"]["malignant"]["recall"],
                item[0],
            ),
        )
        recall_floor_met = True
    else:
        best_thr, best_metrics = max(
            evaluated,
            key=lambda item: (
                item[1]["per_class"]["malignant"]["recall"],
                item[1]["macro_f1"],
                item[0],
            ),
        )
        recall_floor_met = False

    info = {
        **best_metrics,
        "threshold": best_thr,
        "recall_floor_met": recall_floor_met,
        "min_malignant_recall": float(min_malignant_recall),
    }
    return best_thr, info


def save_confusion_matrix(
    cm: list[list[int]], labels: list[str], title: str, output_path: Path
) -> None:
    """Render and save a labeled confusion matrix PNG to output_path."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(cm, dtype=np.int64)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(arr, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(labels))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)

    threshold = arr.max() / 2.0 if arr.size else 0.0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            color = "white" if arr[i, j] > threshold else "black"
            ax.text(j, i, str(arr[i, j]), ha="center", va="center", color=color)

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _load_split_samples(dataset_dir: Path) -> dict[str, list[tuple[Path, str]]]:
    manifest_path = dataset_dir / "split_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Split manifest not found at {manifest_path}.")

    by_split: dict[str, list[tuple[Path, str]]] = {"train": [], "val": [], "test": []}
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for raw_row in reader:
            row = {k.strip(): v.strip() for k, v in raw_row.items() if k is not None}
            split = row["split"]
            if split not in by_split:
                by_split[split] = []
            img_path = dataset_dir / "images" / split / row["image_id"]
            by_split[split].append((img_path, row["image_label"]))
    return by_split


def evaluate_roboflow_external(
    model: Any, roboflow_test_dir: Path, conf: float, output_dir: Path
) -> dict[str, Any]:
    """Evaluate the trained detector on the binary Roboflow external test set."""
    rf_dir = Path(roboflow_test_dir)
    csv_path = rf_dir / "_classes.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Roboflow _classes.csv not found at {csv_path}.")

    y_true: list[str] = []
    y_pred: list[str] = []

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for raw_row in reader:
            row = {k.strip(): v.strip() for k, v in raw_row.items() if k is not None}
            is_cancer = row.get("cancer") == "1"
            is_normal = row.get("normal") == "1"
            if is_cancer == is_normal:
                raise ValueError(
                    f"Ambiguous Roboflow label in {csv_path} for {row.get('filename')}: {row}"
                )
            y_true.append("cancer" if is_cancer else "normal")
            res = predict_image(model, rf_dir / row["filename"], conf=conf)
            y_pred.append("cancer" if res.status != "normal" else "normal")

    metrics = compute_classification_metrics(y_true, y_pred, LABELS_ROBOFLOW)
    save_confusion_matrix(
        metrics["confusion_matrix"],
        LABELS_ROBOFLOW,
        f"Roboflow External Test (conf={conf:.2f})",
        Path(output_dir) / "confusion_matrix_roboflow.png",
    )
    return metrics


def run_evaluation(
    weights_path: Path,
    dataset_dir: Path,
    output_dir: Path,
    roboflow_test_dir: Path | None = None,
) -> dict[str, Any]:
    """Run threshold selection on val, detection + 3-class test eval, and optional Roboflow eval."""
    ds_dir = Path(dataset_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_yaml = ds_dir / "data.yaml"
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML not found at {data_yaml}.")

    samples_by_split = _load_split_samples(ds_dir)
    val_samples = samples_by_split.get("val", [])
    test_samples = samples_by_split.get("test", [])
    if not val_samples or not test_samples:
        raise ValueError("split_manifest.csv must contain both 'val' and 'test' samples.")

    model = load_model(Path(weights_path))

    # Collect validation detections once at low confidence, then sweep thresholds in memory.
    val_true = [label for _, label in val_samples]
    val_detections = [
        predict_image(model, img_path, conf=VAL_SCAN_CONF).detections
        for img_path, _ in val_samples
    ]
    optimal_thr, val_selection_info = select_optimal_threshold(val_true, val_detections)

    # Run Ultralytics box-level detection evaluation on the held-out test split.
    val_results = model.val(
        data=str(data_yaml.resolve()),
        split="test",
        workers=0,
        batch=8,
        verbose=False,
    )
    box_metrics = getattr(val_results, "box", val_results)
    btxrd_detection = {
        "map50": float(box_metrics.map50),
        "map50_95": float(box_metrics.map),
        "box_precision": float(box_metrics.mp),
        "box_recall": float(box_metrics.mr),
    }

    # Evaluate 3-class clinical triage on the held-out test split at optimal_thr.
    test_true = [label for _, label in test_samples]
    test_pred = [
        predict_image(model, img_path, conf=optimal_thr).status
        for img_path, _ in test_samples
    ]
    btxrd_classification = compute_classification_metrics(test_true, test_pred, LABELS_3CLASS)
    save_confusion_matrix(
        btxrd_classification["confusion_matrix"],
        LABELS_3CLASS,
        f"BTXRD Test 3-Class (conf={optimal_thr:.2f})",
        out_dir / "confusion_matrix_btxrd.png",
    )

    roboflow_metrics = (
        evaluate_roboflow_external(model, Path(roboflow_test_dir), optimal_thr, out_dir)
        if roboflow_test_dir is not None
        else None
    )

    summary = {
        "weights_path": str(weights_path),
        "optimal_conf_threshold": float(optimal_thr),
        "val_threshold_selection": val_selection_info,
        "btxrd_detection": btxrd_detection,
        "btxrd_classification": btxrd_classification,
        "roboflow_external": roboflow_metrics,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for evaluating the trained YOLO model."""
    parser = argparse.ArgumentParser(
        description="Evaluate YOLO11s on BTXRD test split and optional Roboflow benchmark."
    )
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS_PATH)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--roboflow-test", type=Path, default=None)
    args = parser.parse_args(argv)

    summary = run_evaluation(
        weights_path=args.weights,
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        roboflow_test_dir=args.roboflow_test,
    )

    det = summary["btxrd_detection"]
    cls = summary["btxrd_classification"]
    mal_recall = cls["per_class"]["malignant"]["recall"]
    print(f"Optimal confidence threshold (val): {summary['optimal_conf_threshold']:.2f}")
    print(
        f"BTXRD Detection — mAP@50: {det['map50']:.4f}, mAP@50-95: {det['map50_95']:.4f}, "
        f"Precision: {det['box_precision']:.4f}, Recall: {det['box_recall']:.4f}"
    )
    print(
        f"BTXRD 3-Class  — Accuracy: {cls['accuracy']:.4f}, Macro-F1: {cls['macro_f1']:.4f}, "
        f"Malignant Recall: {mal_recall:.4f}"
    )
    if summary["roboflow_external"] is not None:
        rf = summary["roboflow_external"]
        print(
            f"Roboflow Test  — Accuracy: {rf['accuracy']:.4f}, Macro-F1: {rf['macro_f1']:.4f}, "
            f"Cancer Recall: {rf['per_class']['cancer']['recall']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

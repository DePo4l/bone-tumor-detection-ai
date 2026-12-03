# Bone Cancer Detection AI (BTXRD + YOLO11) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a complete, tested, local GPU-accelerated bone cancer detection system (BTXRD data preparation, YOLO11s training, 3-class + external evaluation, and Streamlit web demo) inside `D:\KULIAH\AI\bone-cancer-ai\`.

**Architecture:** Single-model Ultralytics `yolo11s` object detector trained on BTXRD with 2 bounding-box classes (`0: benign`, `1: malignant`) and `normal` radiographs as background samples (empty `.txt` labels). A shared `src/inference.py` module enforces clinical safety triage (`malignant > benign > normal`) for both `src/evaluate.py` and `app.py`.

**Tech Stack:** Python 3.13 (`uv`), PyTorch (CUDA 12.8 for RTX 3050 6GB), `ultralytics`, `streamlit`, `scikit-learn`, `matplotlib`, `openpyxl`, `pillow`, `pytest`.

**Spec:** [2026-12-03-bone-cancer-ai-design.md](../specs/2026-12-03-bone-cancer-ai-design.md)

## Global Constraints

- All project files live strictly inside `D:\KULIAH\AI\bone-cancer-ai\` (sibling to `D:\KULIAH\AI\Photo\`); `D:\KULIAH\AI\Photo\` is read-only and never modified.
- Python 3.13 managed via `uv` (`pyproject.toml` + `.venv/`).
- YOLO class IDs are fixed: `0: benign`, `1: malignant`; normal images use empty `.txt` label files.
- Clinical safety priority in triage: any `malignant` detection overrides `benign` detections (`malignant > benign > normal`).
- Visual box colors are fixed: `#E53935` (red) for `malignant`, `#FB8C00` (orange) for `benign`.
- Every UI and README must clearly state that this tool is for education/research only, not clinical diagnosis.
- Windows PowerShell compatibility: use `pathlib.Path`, guard multiprocessing entrypoints with `if __name__ == "__main__":`, and fall back from `os.link` to `shutil.copy2` if hardlinking fails.

## Review Focus

- 16-bit grayscale (`I;16`) or RGBA X-ray uploads could break naive `.convert("RGB")` or turn black → normalize 16-bit arrays to uint8 before RGB conversion (tested in Task 2).
- Degenerate zero-area or out-of-bounds LabelMe rectangles could produce invalid YOLO labels (`bw <= 0` or `> 1`) → clamp to image bounds and return `None` for zero-area boxes (tested in Task 1).
- Whitespace/casing variations or unrecognized subtype labels in LabelMe JSON must not silently default to `benign` → normalize `strip().lower()` and raise `ValueError` on unknown labels (tested in Task 1).
- `select_optimal_threshold` when no threshold reaches `malignant recall >= 0.80` must not fail on an empty candidate list → fall back deterministically to highest `malignant recall`, tie-break highest Macro-F1 (tested in Task 4).
- Launching `app.py` before running `evaluate.py` or `train.py` must not crash with raw exceptions → default threshold falls back to `0.25` and missing `best.pt` surfaces a clear UI error (tested in Task 5).

---

### Task 1: Project Environment & BTXRD Data Preparation

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `src/__init__.py`
- Create: `src/prepare_data.py`
- Test: `tests/test_prepare_data.py`

**Interfaces:**
- Consumes: `../Photo/BTXRD/BTXRD/dataset.xlsx`, `../Photo/BTXRD/BTXRD/images/`, `../Photo/BTXRD/BTXRD/Annotations/*.json`
- Produces in `src/prepare_data.py`:
  - `CLASS_NAMES: dict[int, str] = {0: "benign", 1: "malignant"}`
  - `SUBTYPE_TO_CLASS_ID: dict[str, int]` (9 BTXRD subtypes mapped to `0` or `1`)
  - `map_subtype_to_class_id(label: str) -> int`
  - `labelme_rect_to_yolo(points: list[list[float]], width: int, height: int) -> tuple[float, float, float, float] | None`
  - `parse_annotation_json(json_path: Path) -> list[tuple[int, float, float, float, float]]`
  - `load_btxrd_metadata(xlsx_path: Path) -> list[dict[str, str]]` (keys: `image_id`, `image_label`)
  - `stratified_split_records(records: list[dict[str, str]], train_ratio: float = 0.70, val_ratio: float = 0.15, seed: int = 42) -> dict[str, list[dict[str, str]]]`
  - `prepare_yolo_dataset(btxrd_dir: Path, output_dir: Path, seed: int = 42) -> Path` (returns path to generated `data.yaml`; also writes `split_manifest.csv` with header `image_id,split,image_label,num_boxes`)

- [ ] **Step 1: Create `pyproject.toml`, `.gitignore`, and `src/__init__.py`, then sync the `uv` environment**

  - `pyproject.toml`: `requires-python = ">=3.13,<3.14"`, dependencies `torch`, `torchvision`, `ultralytics`, `streamlit`, `scikit-learn`, `matplotlib`, `openpyxl`, `pillow`, `pyyaml`, dev dependency `pytest`, with `[tool.uv.sources]` pinning `torch` and `torchvision` to the PyTorch CUDA 12.8 index (`https://download.pytorch.org/whl/cu128`). Configure `[tool.pytest.ini_options]` with `pythonpath = ["."]`.
  - `.gitignore`: ignore `.venv/`, `data/`, `runs/`, `__pycache__/`, `.pytest_cache/`, `*.pt`, `*.pyc`.
  - `src/__init__.py`: empty package marker.
  - Run: `uv sync --python 3.13` and verify CUDA: `uv run python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.__version__, torch.cuda.get_device_name(0))"`
  - Expected: Prints PyTorch version and `NVIDIA GeForce RTX 3050 6GB Laptop GPU`.

- [ ] **Step 2: Write failing tests in `tests/test_prepare_data.py`**

```python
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
```

- [ ] **Step 3: Run test to verify it fails**

  Run: `uv run pytest tests/test_prepare_data.py -v`
  Expected: FAIL (`ModuleNotFoundError: No module named 'src.prepare_data'`).

- [ ] **Step 4: Implement `src/prepare_data.py`**

  - Implement all functions listed in **Interfaces** above plus CLI `main(argv: list[str] | None = None)` with `--btxrd-dir` (default `../Photo/BTXRD/BTXRD`), `--output-dir` (default `data/yolo_btxrd`), and `--seed` (default `42`).
  - Use `openpyxl.load_workbook(..., read_only=True, data_only=True)` in `load_btxrd_metadata`, deriving `image_label` from columns `malignant`, `benign`, `tumor`.
  - Use `sklearn.model_selection.train_test_split(..., stratify=..., random_state=seed)` twice (train vs temp, then val vs test 50/50).
  - Clear/recreate `output_dir/{images,labels}` cleanly on re-run; link images via `os.link` with fallback to `shutil.copy2`.
  - Write `data.yaml` using `yaml.safe_dump` with absolute `path`, `train: images/train`, `val: images/val`, `test: images/test`, `names: {0: benign, 1: malignant}`.
  - Write `split_manifest.csv` (`image_id,split,image_label,num_boxes`).

- [ ] **Step 5: Run tests and prepare the real BTXRD dataset**

  - Run: `uv run pytest tests/test_prepare_data.py -v`
  - Expected: All 5 tests PASS.
  - Run: `uv run python src/prepare_data.py`
  - Expected: Completes cleanly with 3,746 total images (`train` ~2,622, `val` ~562, `test` ~562), `data/yolo_btxrd/data.yaml` and `data/yolo_btxrd/split_manifest.csv` created, and 0 missing images.

- [ ] **Step 6: Commit**

  ```bash
  rtk git add pyproject.toml uv.lock .gitignore src/__init__.py src/prepare_data.py tests/test_prepare_data.py
  rtk git commit -m "feat: scaffold uv environment and BTXRD-to-YOLO data pipeline"
  ```

---

### Task 2: Shared Inference & Visualization Module

**Files:**
- Create: `src/inference.py`
- Test: `tests/test_inference.py`

**Interfaces:**
- Consumes: `src.prepare_data.CLASS_NAMES`
- Produces in `src/inference.py`:
  - `DEFAULT_WEIGHTS_PATH = Path("runs/detect/bone_cancer/weights/best.pt")`
  - `CLASS_COLORS = {"malignant": "#E53935", "benign": "#FB8C00"}`
  - `@dataclass(frozen=True) class Detection`: `class_id: int`, `class_name: str`, `confidence: float`, `bbox: tuple[float, float, float, float]`
  - `@dataclass(frozen=True) class PredictionResult`: `status: str`, `max_confidence: float`, `detections: list[Detection]`
  - `load_model(weights_path: Path = DEFAULT_WEIGHTS_PATH) -> YOLO`
  - `open_rgb_image(source: Image.Image | Path | str | bytes) -> Image.Image`
  - `classify_detections(detections: list[Detection]) -> tuple[str, float]`
  - `predict_image(model: Any, image: Image.Image | Path | str | bytes, conf: float = 0.25, iou: float = 0.45) -> PredictionResult`
  - `draw_detections(image: Image.Image, detections: list[Detection]) -> Image.Image`

- [ ] **Step 1: Write failing tests in `tests/test_inference.py`**

```python
from io import BytesIO
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from src.inference import (
    Detection,
    classify_detections,
    draw_detections,
    load_model,
    open_rgb_image,
    predict_image,
)


def test_classify_detections_priority_rules():
    assert classify_detections([]) == ("normal", 0.0)
    benign = Detection(0, "benign", 0.82, (10.0, 10.0, 50.0, 50.0))
    malignant = Detection(1, "malignant", 0.61, (20.0, 20.0, 60.0, 60.0))
    assert classify_detections([benign]) == ("benign", pytest.approx(0.82))
    assert classify_detections([malignant]) == ("malignant", pytest.approx(0.61))
    # Malignant overrides higher-confidence benign (clinical safety priority)
    assert classify_detections([benign, malignant]) == ("malignant", pytest.approx(0.61))


def test_open_rgb_image_handles_grayscale_rgba_16bit_and_corrupt(tmp_path: Path):
    gray = Image.new("L", (32, 32), color=128)
    assert open_rgb_image(gray).mode == "RGB"

    rgba = Image.new("RGBA", (32, 32), color=(10, 20, 30, 255))
    assert open_rgb_image(rgba).mode == "RGB"

    arr16 = np.full((32, 32), 32768, dtype=np.uint16)
    img16 = Image.fromarray(arr16, mode="I;16")
    rgb16 = open_rgb_image(img16)
    assert rgb16.mode == "RGB"
    assert rgb16.getpixel((0, 0))[0] > 0

    bad = tmp_path / "corrupt.jpg"
    bad.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="Invalid or corrupted image"):
        open_rgb_image(bad)


def test_draw_detections_returns_rgb_copy_without_mutating_input():
    orig = Image.new("RGB", (100, 100), color=(0, 0, 0))
    det = Detection(1, "malignant", 0.91, (10.0, 10.0, 80.0, 80.0))
    out = draw_detections(orig, [det])
    assert out.size == orig.size
    assert out.mode == "RGB"
    assert out is not orig
    assert orig.getpixel((10, 10)) == (0, 0, 0)
    assert out.getpixel((10, 10)) != (0, 0, 0)


def test_load_model_missing_weights_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="train.py"):
        load_model(tmp_path / "missing.pt")


def test_predict_image_parses_ultralytics_like_result():
    class FakeTensor:
        def __init__(self, data):
            self._data = data
        def tolist(self):
            return self._data

    class FakeBoxes:
        cls = FakeTensor([0.0, 1.0])
        conf = FakeTensor([0.75, 0.55])
        xyxy = FakeTensor([[1.0, 2.0, 30.0, 40.0], [5.0, 6.0, 50.0, 60.0]])

    class FakeResult:
        boxes = FakeBoxes()

    class FakeModel:
        def predict(self, source, conf, iou, verbose):
            assert isinstance(source, Image.Image) and source.mode == "RGB"
            return [FakeResult()]

    buf = BytesIO()
    Image.new("L", (64, 64), color=100).save(buf, format="PNG")
    res = predict_image(FakeModel(), buf.getvalue(), conf=0.25)
    assert res.status == "malignant"
    assert res.max_confidence == pytest.approx(0.55)
    assert len(res.detections) == 2
```

- [ ] **Step 2: Run test to verify it fails**

  Run: `uv run pytest tests/test_inference.py -v`
  Expected: FAIL (`ModuleNotFoundError: No module named 'src.inference'`).

- [ ] **Step 3: Implement `src/inference.py`**

  - Implement all dataclasses and functions listed in **Interfaces**.
  - In `open_rgb_image`, support `Image.Image`, `Path`/`str`, and `bytes`; wrap Pillow opening/decoding errors (`UnidentifiedImageError`, `OSError`) into `ValueError("Invalid or corrupted image: ...")`; if mode is `I;16` / `I` / `F`, scale array safely to `uint8` (`[0, 255]`) before `.convert("RGB")`.
  - In `draw_detections`, draw a 3px rectangle + filled label banner (`f"{det.class_name.title()} {det.confidence:.0%}"`) using `CLASS_COLORS` on a `.copy()` of the RGB image.

- [ ] **Step 4: Run test to verify it passes**

  Run: `uv run pytest tests/test_inference.py -v`
  Expected: All 5 tests PASS.

- [ ] **Step 5: Commit**

  ```bash
  rtk git add src/inference.py tests/test_inference.py
  rtk git commit -m "feat: add shared inference, clinical triage, and box overlay module"
  ```

---

### Task 3: YOLO11s Training Pipeline & Model Training

**Files:**
- Create: `src/train.py`
- Test: `tests/test_train.py`

**Interfaces:**
- Consumes: `data/yolo_btxrd/data.yaml` (from Task 1)
- Produces in `src/train.py`:
  - `build_train_kwargs(data_yaml: Path, epochs: int = 60, batch: int = 16, imgsz: int = 640, patience: int = 15, workers: int = 4, seed: int = 42, project: Path = Path("runs/detect"), name: str = "bone_cancer", device: str | None = None) -> dict[str, Any]`
  - `train_model(weights: str = "yolo11s.pt", **kwargs) -> Path` (returns path to `best.pt`)
  - CLI `main(argv: list[str] | None = None)`

- [ ] **Step 1: Write failing tests in `tests/test_train.py`**

```python
from pathlib import Path
import pytest
from src.train import build_train_kwargs


def test_build_train_kwargs_xray_defaults(tmp_path: Path):
    yaml_path = tmp_path / "data.yaml"
    yaml_path.write_text("path: .\n", encoding="utf-8")
    cfg = build_train_kwargs(yaml_path, device="cpu")
    assert cfg["data"] == str(yaml_path.resolve())
    assert cfg["epochs"] == 60
    assert cfg["batch"] == 16
    assert cfg["imgsz"] == 640
    assert cfg["patience"] == 15
    assert cfg["amp"] is True
    assert cfg["hsv_h"] == 0.0
    assert cfg["hsv_s"] == 0.0
    assert cfg["hsv_v"] == 0.2
    assert cfg["degrees"] == 10.0
    assert cfg["scale"] == 0.3
    assert cfg["fliplr"] == 0.5
    assert cfg["flipud"] == 0.0
    assert cfg["seed"] == 42
    assert cfg["device"] == "cpu"


def test_build_train_kwargs_missing_yaml_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="prepare_data.py"):
        build_train_kwargs(tmp_path / "missing.yaml")
```

- [ ] **Step 2: Run test to verify it fails**

  Run: `uv run pytest tests/test_train.py -v`
  Expected: FAIL (`ModuleNotFoundError: No module named 'src.train'`).

- [ ] **Step 3: Implement `src/train.py`**

  - Implement `build_train_kwargs`, `train_model`, and `main` with `argparse` CLI flags (`--data`, `--weights`, `--epochs`, `--batch`, `--imgsz`, `--patience`, `--workers`, `--device`, `--seed`).
  - Auto-select `device = "0" if torch.cuda.is_available() else "cpu"` when `device is None`.
  - Guard CLI call with `if __name__ == "__main__": main()`.

- [ ] **Step 4: Run unit tests**

  Run: `uv run pytest tests/test_train.py -v`
  Expected: Both tests PASS.

- [ ] **Step 5: Train YOLO11s on RTX 3050 GPU**

  Run: `uv run python src/train.py`
  Expected: Training runs on CUDA (`RTX 3050`), finishes (or early-stops via `patience=15`), and writes `runs/detect/bone_cancer/weights/best.pt`.

- [ ] **Step 6: Commit**

  ```bash
  rtk git add src/train.py tests/test_train.py
  rtk git commit -m "feat: add YOLO11s X-ray training pipeline"
  ```

---

### Task 4: Evaluation Pipeline (BTXRD + External Roboflow Benchmark)

**Files:**
- Create: `src/evaluate.py`
- Test: `tests/test_evaluate.py`

**Interfaces:**
- Consumes: `src.inference` (`Detection`, `DEFAULT_WEIGHTS_PATH`, `load_model`, `classify_detections`, `predict_image`), `data/yolo_btxrd/split_manifest.csv`, `data/yolo_btxrd/data.yaml`, optional `../Photo/test/_classes.csv`
- Produces in `src/evaluate.py`:
  - `LABELS_3CLASS = ["normal", "benign", "malignant"]`
  - `LABELS_ROBOFLOW = ["normal", "cancer"]`
  - `select_optimal_threshold(y_true: list[str], detections_per_image: list[list[Detection]], thresholds: list[float] | None = None, min_malignant_recall: float = 0.80) -> tuple[float, dict[str, Any]]`
  - `compute_classification_metrics(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict[str, Any]`
  - `save_confusion_matrix(cm: list[list[int]], labels: list[str], title: str, output_path: Path) -> None`
  - `evaluate_roboflow_external(model: Any, roboflow_test_dir: Path, conf: float, output_dir: Path) -> dict[str, Any]`
  - `run_evaluation(weights_path: Path, dataset_dir: Path, output_dir: Path, roboflow_test_dir: Path | None = None) -> dict[str, Any]` (saves `metrics.json`, `confusion_matrix_btxrd.png`, and optional `confusion_matrix_roboflow.png`)

- [ ] **Step 1: Write failing tests in `tests/test_evaluate.py`**

```python
from pathlib import Path
import pytest
from src.evaluate import (
    LABELS_3CLASS,
    compute_classification_metrics,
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
```

- [ ] **Step 2: Run test to verify it fails**

  Run: `uv run pytest tests/test_evaluate.py -v`
  Expected: FAIL (`ModuleNotFoundError: No module named 'src.evaluate'`).

- [ ] **Step 3: Implement `src/evaluate.py`**

  - Implement all functions listed in **Interfaces** plus CLI `main(argv=None)` with `--weights`, `--dataset-dir` (default `data/yolo_btxrd`), `--output-dir` (default `runs/eval`), and `--roboflow-test` (optional path, e.g. `../Photo/test`).
  - Use `matplotlib.use("Agg")` so headless PNG saving works cleanly on Windows.
  - Collect `val` detections once at `conf=0.05` and filter in memory across candidate thresholds (`[round(0.10 + 0.05 * i, 2) for i in range(13)]`).
  - On `test`, run `model.val(data=str(data_yaml), split="test", verbose=False)` for `map50`, `map50_95`, `box_precision`, `box_recall`, plus image-level 3-class evaluation at `optimal_conf_threshold`.
  - Write `output_dir / "metrics.json"` with `optimal_conf_threshold`, `btxrd_detection`, `btxrd_classification`, and optional `roboflow_external`.

- [ ] **Step 4: Run unit tests and evaluate the trained model**

  - Run: `uv run pytest tests/test_evaluate.py -v`
  - Expected: All 3 tests PASS.
  - Run: `uv run python src/evaluate.py --roboflow-test ../Photo/test`
  - Expected: Prints threshold, mAP@50, mAP@50-95, 3-class Accuracy/Macro-F1/Malignant Recall, and Roboflow external metrics; creates `runs/eval/metrics.json`, `runs/eval/confusion_matrix_btxrd.png`, and `runs/eval/confusion_matrix_roboflow.png`.

- [ ] **Step 5: Commit**

  ```bash
  rtk git add src/evaluate.py tests/test_evaluate.py
  rtk git commit -m "feat: add BTXRD and Roboflow evaluation pipeline with threshold tuning"
  ```

---

### Task 5: Streamlit Demo Web UI & README

**Files:**
- Create: `app.py`
- Create: `README.md`
- Test: `tests/test_app.py`

**Interfaces:**
- Consumes: `src.inference` (`DEFAULT_WEIGHTS_PATH`, `Detection`, `load_model`, `open_rgb_image`, `predict_image`, `draw_detections`), optional `runs/eval/metrics.json`, optional `data/yolo_btxrd/images/test/`
- Produces in `app.py`:
  - `DEFAULT_METRICS_PATH = Path("runs/eval/metrics.json")`
  - `load_eval_metrics(metrics_path: Path = DEFAULT_METRICS_PATH) -> dict[str, Any] | None`
  - `load_default_threshold(metrics_path: Path = DEFAULT_METRICS_PATH) -> float` (returns `optimal_conf_threshold` from JSON or `0.25` when missing/invalid)
  - `format_detections_table(detections: list[Detection]) -> list[dict[str, Any]]`
  - `list_sample_images(test_dir: Path, limit: int = 12) -> list[Path]`
  - Streamlit app entrypoint rendering disclaimer, sidebar threshold slider + metrics summary, file uploader + optional sample image selector, status badge (green/orange/red), 2-column original vs overlay view, and detections table.

- [ ] **Step 1: Write failing tests in `tests/test_app.py`**

```python
import json
from pathlib import Path
import pytest
from app import format_detections_table, list_sample_images, load_default_threshold
from src.inference import Detection


def test_load_default_threshold_reads_metrics_or_falls_back(tmp_path: Path):
    assert load_default_threshold(tmp_path / "missing.json") == pytest.approx(0.25)

    p = tmp_path / "metrics.json"
    p.write_text(json.dumps({"optimal_conf_threshold": 0.35}), encoding="utf-8")
    assert load_default_threshold(p) == pytest.approx(0.35)

    bad = tmp_path / "bad.json"
    bad.write_text("{broken json", encoding="utf-8")
    assert load_default_threshold(bad) == pytest.approx(0.25)


def test_format_detections_table_and_list_samples(tmp_path: Path):
    dets = [Detection(1, "malignant", 0.875, (10.2, 20.6, 100.4, 200.9))]
    rows = format_detections_table(dets)
    assert len(rows) == 1
    assert rows[0]["No"] == 1
    assert rows[0]["Kelas"] == "Malignant (Kanker Ganas)"
    assert rows[0]["Confidence"] == "87.5%"
    assert rows[0]["Bounding Box (x1, y1, x2, y2)"] == "(10, 21, 100, 201)"

    assert list_sample_images(tmp_path / "none") == []
    for i in range(5):
        (tmp_path / f"img_{i}.jpeg").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")
    assert len(list_sample_images(tmp_path, limit=3)) == 3
```

- [ ] **Step 2: Run test to verify it fails**

  Run: `uv run pytest tests/test_app.py -v`
  Expected: FAIL (`ModuleNotFoundError: No module named 'app'`).

- [ ] **Step 3: Implement `app.py` and `README.md`**

  - Implement helper functions and Streamlit UI in `app.py`. Guard Streamlit rendering behind `render_app()` called when running as script (`if __name__ == "__main__":` or Streamlit execution check so importing helpers in `pytest` never executes Streamlit widgets).
  - Cache model loading via `@st.cache_resource`. Catch `FileNotFoundError` (missing `best.pt`) and `ValueError` (corrupt upload) with friendly `st.error(...)` messages.
  - Write concise `README.md` with project overview, folder layout (`bone-cancer-ai/` sibling to `Photo/`), quickstart commands (`uv sync`, `prepare_data.py`, `train.py`, `evaluate.py`, `streamlit run app.py`, `pytest`), recorded evaluation results summary, and medical disclaimer.

- [ ] **Step 4: Run full test suite & Streamlit smoke check**

  - Run: `uv run pytest -v`
  - Expected: All tests across `tests/test_prepare_data.py`, `tests/test_inference.py`, `tests/test_train.py`, `tests/test_evaluate.py`, and `tests/test_app.py` PASS.
  - Smoke-check Streamlit import/AST and headless startup: `uv run python -c "import app; print('app import ok')"`

- [ ] **Step 5: Commit**

  ```bash
  rtk git add app.py README.md tests/test_app.py
  rtk git commit -m "feat: add Streamlit web demo UI and project README"
  ```

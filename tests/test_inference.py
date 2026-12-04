from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.inference import (
    CLASS_COLORS,
    DEFAULT_WEIGHTS_PATH,
    Detection,
    PredictionResult,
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
    img16 = Image.fromarray(arr16)
    assert img16.mode == "I;16"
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
        def predict(self, source, conf, iou, agnostic_nms, verbose):
            assert isinstance(source, Image.Image) and source.mode == "RGB"
            assert agnostic_nms is True
            return [FakeResult()]

    buf = BytesIO()
    Image.new("L", (64, 64), color=100).save(buf, format="PNG")
    res = predict_image(FakeModel(), buf.getvalue(), conf=0.25)
    assert res.status == "malignant"
    assert res.max_confidence == pytest.approx(0.55)
    assert len(res.detections) == 2


def test_open_rgb_image_supports_path_str_float_and_int32_modes(tmp_path: Path):
    img_path = tmp_path / "sample.png"
    Image.new("L", (16, 16), color=200).save(img_path)
    assert open_rgb_image(img_path).mode == "RGB"
    assert open_rgb_image(str(img_path)).mode == "RGB"

    arr_f = np.linspace(0.0, 1.0, 16 * 16, dtype=np.float32).reshape((16, 16))
    rgb_f = open_rgb_image(Image.fromarray(arr_f, mode="F"))
    assert rgb_f.mode == "RGB"
    assert rgb_f.getpixel((0, 0))[0] == 0
    assert rgb_f.getpixel((15, 15))[0] == 255

    arr_i = np.linspace(0, 4095, 16 * 16, dtype=np.int32).reshape((16, 16))
    rgb_i = open_rgb_image(Image.fromarray(arr_i, mode="I"))
    assert rgb_i.mode == "RGB"
    assert rgb_i.getpixel((15, 15))[0] == 255


def test_predict_image_handles_empty_detections_and_defaults():
    class FakeResult:
        boxes = None

    class FakeModel:
        def predict(self, source, conf, iou, agnostic_nms, verbose):
            assert agnostic_nms is True
            return [FakeResult()]

    res = predict_image(FakeModel(), Image.new("RGB", (32, 32)))
    assert isinstance(res, PredictionResult)
    assert res.status == "normal"
    assert res.max_confidence == 0.0
    assert res.detections == []
    assert DEFAULT_WEIGHTS_PATH == Path("runs/detect/bone_cancer/weights/best.pt")
    assert CLASS_COLORS == {"malignant": "#E53935", "benign": "#FB8C00"}

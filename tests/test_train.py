from pathlib import Path
from types import SimpleNamespace
import pytest

import src.train as train_mod
from src.train import build_train_kwargs, train_model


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
    assert Path(cfg["project"]).is_absolute()


def test_build_train_kwargs_missing_yaml_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="prepare_data.py"):
        build_train_kwargs(tmp_path / "missing.yaml")


def test_build_train_kwargs_auto_device(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    yaml_path = tmp_path / "data.yaml"
    yaml_path.write_text("path: .\n", encoding="utf-8")

    monkeypatch.setattr(train_mod.torch.cuda, "is_available", lambda: True)
    assert build_train_kwargs(yaml_path)["device"] == "0"

    monkeypatch.setattr(train_mod.torch.cuda, "is_available", lambda: False)
    assert build_train_kwargs(yaml_path)["device"] == "cpu"


def test_train_model_returns_best_pt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    captured: dict[str, object] = {}

    class DummyYOLO:
        def __init__(self, weights: str):
            captured["weights"] = weights
            self.trainer = SimpleNamespace(best=tmp_path / "runs" / "weights" / "best.pt")

        def train(self, **kwargs):
            captured["kwargs"] = kwargs
            return SimpleNamespace(save_dir=tmp_path / "runs")

    monkeypatch.setattr(train_mod, "YOLO", DummyYOLO)
    best_pt = train_model(weights="yolo11s.pt", epochs=2, batch=8)
    assert captured["weights"] == "yolo11s.pt"
    assert captured["kwargs"] == {"epochs": 2, "batch": 8}
    assert best_pt == tmp_path / "runs" / "weights" / "best.pt"


def test_build_train_kwargs_finetune_overrides(tmp_path: Path):
    yaml_path = tmp_path / "data.yaml"
    yaml_path.write_text("path: .\n", encoding="utf-8")
    cfg = build_train_kwargs(
        yaml_path,
        epochs=30,
        batch=8,
        workers=0,
        name="bone_cancer_ft",
        scale=0.6,
        lr0=0.002,
        cos_lr=True,
        cache="disk",
        device="cpu",
    )
    assert cfg["epochs"] == 30
    assert cfg["name"] == "bone_cancer_ft"
    assert cfg["scale"] == 0.6
    assert cfg["lr0"] == 0.002
    assert cfg["cos_lr"] is True
    assert cfg["cache"] == "disk"

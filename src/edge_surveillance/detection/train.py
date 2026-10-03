"""Fine-tune a pretrained YOLO model into a single-class person detector."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from ..data.prepare import prepare_dataset
from ..hardware import detect_hardware, training_settings


def train(cfg: dict) -> Path:
    """Train, copy the best checkpoint to ``artifacts/model.pt`` and return that path."""
    from ultralytics import YOLO

    data_yaml = prepare_dataset(cfg)
    options = dict(cfg["train"])
    hardware = detect_hardware()
    settings = training_settings(hardware, options.pop("batch"), options.pop("workers"))
    print(f"Training on {hardware['gpu'] or hardware['cpu']} with {settings}")

    model = YOLO(cfg["model"]["weights"])
    start = time.perf_counter()
    model.train(
        data=str(data_yaml),
        imgsz=cfg["model"]["imgsz"],
        seed=cfg["seed"],
        deterministic=True,
        single_cls=True,
        project=str(Path(cfg["paths"]["runs"]).resolve()),
        name="train",
        exist_ok=True,
        **settings,
        **options,
    )
    minutes = (time.perf_counter() - start) / 60

    target = Path(cfg["paths"]["artifacts"]) / "model.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model.trainer.best, target)
    results = Path(cfg["paths"]["results"])
    results.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((data_yaml.parent / "manifest.json").read_text())
    record = {
        "weights": cfg["model"]["weights"],
        "imgsz": cfg["model"]["imgsz"],
        "minutes": round(minutes, 2),
        "settings": settings | options,
        "data": manifest["summary"],
        "hardware": hardware,
    }
    (results / "training.json").write_text(json.dumps(record, indent=2))
    curves = Path(model.trainer.save_dir) / "results.csv"
    if curves.exists():
        shutil.copy2(curves, results / "training_curves.csv")
    print(f"Best checkpoint: {target} ({minutes:.1f} min)")
    return target

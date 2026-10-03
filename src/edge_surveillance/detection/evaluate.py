"""Compare the fine-tuned detector with the pretrained starting point on unseen sequences."""

from __future__ import annotations

import json
from pathlib import Path

import cv2

from ..data.prepare import split_images
from ..inference.backends import TorchBackend
from ..inference.detector import Detector
from .metrics import detection_metrics, load_label


def evaluate_weights(cfg: dict, weights: Path, split: str = "test") -> dict:
    """Metrics for one PyTorch checkpoint, overall and per sequence."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    detector = Detector(
        TorchBackend(weights, device, "fp32"),
        cfg["model"]["imgsz"],
        cfg["eval"]["conf"],
        cfg["eval"]["iou"],
    )
    images = split_images(cfg, split)
    targets = [load_label(path) for path in images]
    predictions = []
    for path in images:
        found = detector(cv2.imread(str(path)))
        predictions.append((found.xyxy, found.conf))
    report = {"images": len(images), **detection_metrics(predictions, targets), "sequences": {}}
    names = [path.stem.rsplit("_", 1)[0] for path in images]
    for name in sorted(set(names)):
        rows = [i for i, other in enumerate(names) if other == name]
        report["sequences"][name] = detection_metrics(
            [predictions[i] for i in rows], [targets[i] for i in rows]
        )
    return report


def evaluate(cfg: dict) -> dict:
    """Evaluate baseline and fine-tuned weights; write ``results/detection.json``.

    The COCO baseline has 80 classes with ``person`` first, and post-processing reads only the
    first class row, so both models run through exactly the same code.
    """
    report = {
        "split": "test",
        "pretrained": evaluate_weights(cfg, Path(cfg["model"]["weights"])),
        "fine_tuned": evaluate_weights(cfg, Path(cfg["paths"]["artifacts"]) / "model.pt"),
    }
    target = Path(cfg["paths"]["results"]) / "detection.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2))
    for name in ("pretrained", "fine_tuned"):
        row = report[name]
        print(name, {k: round(row[k], 4) for k in ("map50", "map50_95", "precision", "recall")})
    return report

"""Score tracking and event counting on complete held-out sequences."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import yaml

from ..analytics.events import SceneAnalytics
from ..data.mot17 import ARCHIVE, PEDESTRIAN, MotSequence, clip_boxes
from ..inference.detector import Detector
from .bytetrack import ByteTracker
from .metrics import IGNORED_CLASSES, MotAccumulator


def _xyxy(rows: np.ndarray) -> np.ndarray:
    return np.hstack([rows[:, 2:4], rows[:, 2:4] + rows[:, 4:6]])


def ground_truth_analytics(sequence: MotSequence, scene: dict, frames: int) -> dict:
    """Run the same event logic on annotated tracks to obtain reference counts."""
    analytics = SceneAnalytics(scene)
    for frame in range(1, frames + 1):
        rows = sequence.gt[(sequence.gt[:, 0] == frame) & (sequence.gt[:, 7] == PEDESTRIAN)]
        boxes = _xyxy(rows)
        # Detected boxes end at the image border, so the reference boxes must as well.
        boxes = boxes.clip(0, (sequence.width, sequence.height) * 2)
        analytics.update(rows[:, 1], boxes, frame)
    return analytics.summary()


def evaluate_tracking(cfg: dict, max_frames: int | None = None) -> dict:
    """MOTA/IDF1 on every test sequence plus event counts for the demo scene."""
    archive = Path(cfg["paths"]["raw"]) / ARCHIVE
    device = "cuda" if torch.cuda.is_available() else "cpu"
    detector = Detector.from_config(cfg, "torch", "fp32", device)
    scene = yaml.safe_load(Path(cfg["demo"]["scene"]).read_text())
    report = {"sequences": {}}

    for number in cfg["data"]["splits"]["test"]:
        sequence = MotSequence(archive, number)
        frames = min(sequence.length, max_frames or sequence.length)
        tracker, scores = ByteTracker(cfg["tracker"], sequence.fps), MotAccumulator()
        analytics = SceneAnalytics(scene) if number == cfg["demo"]["sequence"] else None
        for frame, image in sequence.frames(frames):
            tracks = tracker.update(detector(image), image)
            rows = sequence.gt[sequence.gt[:, 0] == frame]
            people = rows[(rows[:, 7] == PEDESTRIAN) & (rows[:, 6] == 1)]
            ignored = rows[np.isin(rows[:, 7], IGNORED_CLASSES)]
            scores.update(
                people[:, 1],
                _xyxy(people),
                tracks.ids,
                tracks.xyxy,
                clip_boxes(ignored[:, 2:6], sequence.width, sequence.height),
            )
            if analytics:
                analytics.update(tracks.ids, tracks.xyxy, frame)
        result = {"frames": frames, **scores.summary()}
        report["sequences"][sequence.name] = result
        print(sequence.name, {k: round(v, 4) for k, v in result.items()})
        if analytics:
            report["analytics"] = {
                "sequence": sequence.name,
                "predicted": analytics.summary(),
                "ground_truth": ground_truth_analytics(sequence, scene, frames),
            }
            print(json.dumps(report["analytics"], indent=2))

    target = Path(cfg["paths"]["results"]) / "tracking.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2))
    return report

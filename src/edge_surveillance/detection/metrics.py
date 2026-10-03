"""mAP50, mAP50-95, precision and recall for saved predictions of any backend."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU of two xyxy arrays, shape (len(a), len(b))."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (bottom_right - top_left).clip(0).prod(axis=2)
    areas = [(x[:, 2:] - x[:, :2]).prod(axis=1) for x in (a, b)]
    return inter / (areas[0][:, None] + areas[1][None] - inter + 1e-9)


def match(iou: np.ndarray) -> np.ndarray:
    """True positives per IoU threshold for an IoU matrix of (predictions, targets).

    Predictions must be sorted by descending confidence. As in COCO, each one in turn takes the
    best still unmatched target, so a duplicate with lower confidence can never steal a target.
    """
    correct = np.zeros((iou.shape[0], len(IOU_THRESHOLDS)), dtype=bool)
    if not iou.size:
        return correct
    for column, threshold in enumerate(IOU_THRESHOLDS):
        free = np.ones(iou.shape[1], dtype=bool)
        for row in np.flatnonzero(iou.max(axis=1) >= threshold):
            candidates = np.where(free, iou[row], 0.0)
            best = candidates.argmax()
            if candidates[best] >= threshold:
                correct[row, column], free[best] = True, False
    return correct


def load_label(image_path: Path) -> np.ndarray:
    """Ground-truth xyxy pixel boxes belonging to a dataset image."""
    image_path = Path(image_path)
    label = image_path.parents[2] / "labels" / image_path.parent.name / f"{image_path.stem}.txt"
    text = label.read_text().split()
    height, width = cv2.imread(str(image_path)).shape[:2]
    _, cx, cy, w, h = np.array(text, dtype=float).reshape(-1, 5).T
    return np.stack(
        [(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height],
        axis=1,
    )


def detection_metrics(predictions: list, targets: list[np.ndarray]) -> dict[str, float]:
    """Compute metrics from ``(xyxy, conf)`` predictions and target boxes, one entry per image.

    Precision and recall are reported at the confidence that maximises F1.
    """
    from ultralytics.utils.metrics import ap_per_class

    correct, conf = [], []
    for (boxes, scores), target in zip(predictions, targets, strict=True):
        order = np.argsort(-scores, kind="stable")
        correct.append(match(box_iou(boxes[order], target)))
        conf.append(scores[order])
    conf = np.concatenate(conf)
    n_targets = sum(map(len, targets))
    if not len(conf) or not n_targets:
        return dict.fromkeys(("map50", "map50_95", "precision", "recall"), 0.0)
    result = ap_per_class(
        np.concatenate(correct), conf, np.zeros(len(conf)), np.zeros(n_targets), plot=False
    )
    precision, recall, ap = result[2], result[3], result[5]
    return {
        "map50": float(ap[:, 0].mean()),
        "map50_95": float(ap.mean()),
        "precision": float(precision.mean()),
        "recall": float(recall.mean()),
    }

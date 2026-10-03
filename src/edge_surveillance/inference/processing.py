"""Pre- and post-processing shared by every backend (NumPy and OpenCV only).

Keeping this identical for PyTorch, ONNX Runtime and OpenVINO is what makes the benchmark a
comparison of runtimes and precisions rather than of pipelines.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

MAX_CANDIDATES = 10_000


@dataclass
class Detections:
    """Boxes in original-image pixels: ``xyxy`` (N, 4) and ``conf`` (N,)."""

    xyxy: np.ndarray
    conf: np.ndarray

    def __len__(self) -> int:
        return len(self.conf)


@dataclass(frozen=True)
class Letterbox:
    """Geometry needed to map network coordinates back to the image."""

    scale: float
    left: int
    top: int
    shape: tuple[int, int]


def preprocess(image: np.ndarray, size: int) -> tuple[np.ndarray, Letterbox]:
    """Resize a BGR image with constant aspect ratio, pad to a square, return RGB NCHW [0, 1]."""
    height, width = image.shape[:2]
    scale = min(size / height, size / width)
    new_w, new_h = round(width * scale), round(height * scale)
    left, top = (size - new_w) // 2, (size - new_h) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[top : top + new_h, left : left + new_w] = cv2.resize(
        image, (new_w, new_h), interpolation=cv2.INTER_LINEAR
    )
    tensor = canvas[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(tensor), Letterbox(scale, left, top, (height, width))


def postprocess(
    output: np.ndarray, box: Letterbox, conf: float, iou: float, max_det: int = 300
) -> Detections:
    """Turn a raw single-class YOLO output (1, 5, anchors) into final detections."""
    prediction = output[0]
    scores = prediction[4]
    keep = np.flatnonzero(scores > conf)
    if len(keep) > MAX_CANDIDATES:
        keep = keep[np.argsort(-scores[keep])[:MAX_CANDIDATES]]
    scores = scores[keep].astype(np.float32)
    cx, cy, w, h = prediction[:4, keep].astype(np.float32)
    xywh = np.stack([cx - w / 2, cy - h / 2, w, h], axis=1)
    if len(keep):
        order = np.asarray(cv2.dnn.NMSBoxes(xywh, scores, conf, iou), dtype=int).reshape(-1)
        xywh, scores = xywh[order[:max_det]], scores[order[:max_det]]
    xyxy = np.concatenate([xywh[:, :2], xywh[:, :2] + xywh[:, 2:]], axis=1)
    xyxy = (xyxy - (box.left, box.top, box.left, box.top)) / box.scale
    height, width = box.shape
    xyxy = xyxy.clip(0, (width, height, width, height))
    return Detections(xyxy.astype(np.float32), scores)

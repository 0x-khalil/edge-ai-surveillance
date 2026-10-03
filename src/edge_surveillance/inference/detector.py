"""Image in, detections out, independent of the runtime underneath."""

from __future__ import annotations

import numpy as np

from .backends import Backend, load_backend
from .processing import Detections, postprocess, preprocess


class Detector:
    def __init__(self, backend: Backend, imgsz: int, conf: float, iou: float):
        self.backend, self.imgsz, self.conf, self.iou = backend, imgsz, conf, iou

    @classmethod
    def from_config(cls, cfg: dict, backend: str, precision: str, device: str) -> Detector:
        loaded = load_backend(cfg["paths"]["artifacts"], backend, precision, device)
        settings = cfg["inference"]
        return cls(loaded, cfg["model"]["imgsz"], settings["conf"], settings["iou"])

    def __call__(self, image: np.ndarray) -> Detections:
        batch, box = preprocess(image, self.imgsz)
        return postprocess(self.backend.infer(batch), box, self.conf, self.iou)

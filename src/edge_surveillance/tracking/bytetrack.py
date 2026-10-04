"""ByteTrack adapter: plain arrays in, ids and boxes out, for any detection backend."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from ..inference.processing import Detections


@dataclass
class Tracks:
    ids: np.ndarray
    xyxy: np.ndarray
    conf: np.ndarray

    def __len__(self) -> int:
        return len(self.ids)


class ByteTracker:
    """Wraps the Ultralytics ByteTrack implementation (Kalman filter + two-stage association)."""

    def __init__(self, settings: dict, fps: float = 30.0):
        from ultralytics.trackers.byte_tracker import BYTETracker

        # The buffer is defined at 30 fps; scale it so that it spans the same time at any rate.
        scaled = dict(settings, track_buffer=max(1, round(settings["track_buffer"] * fps / 30)))
        self._tracker = BYTETracker(SimpleNamespace(tracker_type="bytetrack", **scaled))
        self._tracker.reset_id()

    def update(self, detections: Detections, image: np.ndarray) -> Tracks:
        from ultralytics.engine.results import Boxes

        n = len(detections)
        data = np.zeros((n, 6), dtype=np.float32)
        data[:, :4], data[:, 4] = detections.xyxy, detections.conf
        rows = np.asarray(self._tracker.update(Boxes(data, image.shape[:2]), image))
        rows = rows.reshape(-1, rows.shape[-1] if rows.size else 8)
        # Columns: x1, y1, x2, y2, id, score, class, detection index
        return Tracks(rows[:, 4].astype(int), rows[:, :4], rows[:, 5])

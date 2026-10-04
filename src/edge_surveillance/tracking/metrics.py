"""CLEAR MOT and IDF1 metrics (compact NumPy/SciPy implementation).

Follows the MOTChallenge idea of ignoring predictions that match people who are not evaluated
(static people, people on vehicles, distractors, reflections). It is meant for comparing
configurations of this project; use TrackEval for official leaderboard numbers.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..detection.metrics import box_iou

IGNORED_CLASSES = (2, 7, 8, 12)


def _assign(iou: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    score = np.where(iou >= threshold, iou, 0.0)
    rows, cols = linear_sum_assignment(-score)
    return [(r, c) for r, c in zip(rows, cols, strict=True) if score[r, c] > 0]


class MotAccumulator:
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.gt = self.pred = self.tp = self.switches = 0
        self._last: dict[int, int] = {}
        self._gt_frames, self._pred_frames, self._overlap = Counter(), Counter(), Counter()

    def update(self, gt_ids, gt_boxes, pred_ids, pred_boxes, ignored_boxes=()) -> None:
        """Add one frame. All boxes are xyxy."""
        gt_ids, pred_ids = np.asarray(gt_ids, int), np.asarray(pred_ids, int)
        pred_boxes = np.asarray(pred_boxes, float).reshape(-1, 4)
        iou = box_iou(gt_boxes, pred_boxes)

        # Keep last frame's pairs while they still overlap, then assign the rest optimally.
        pairs, free_gt, free_pred = [], set(range(len(gt_ids))), set(range(len(pred_ids)))
        column = {track: i for i, track in enumerate(pred_ids)}
        for row, gt_id in enumerate(gt_ids):
            col = column.get(self._last.get(gt_id))
            if col in free_pred and iou[row, col] >= self.threshold:
                pairs.append((row, col))
                free_gt.discard(row)
                free_pred.discard(col)
        rows, cols = sorted(free_gt), sorted(free_pred)
        for r, c in _assign(iou[np.ix_(rows, cols)], self.threshold):
            pairs.append((rows[r], cols[c]))
            free_pred.discard(cols[c])

        # Unmatched predictions on ignored people are neither right nor wrong.
        rest = sorted(free_pred)
        if len(ignored_boxes) and rest:
            overlap = box_iou(ignored_boxes, pred_boxes[rest])
            free_pred -= {rest[c] for _, c in _assign(overlap, self.threshold)}

        self.gt += len(gt_ids)
        self.pred += len(pairs) + len(free_pred)
        self.tp += len(pairs)
        for row, col in pairs:
            gt_id, pred_id = int(gt_ids[row]), int(pred_ids[col])
            self.switches += self._last.get(gt_id, pred_id) != pred_id
            self._last[gt_id] = pred_id

        self._gt_frames.update(gt_ids.tolist())
        kept = {col for _, col in pairs} | free_pred
        self._pred_frames.update(int(pred_ids[c]) for c in kept)
        for row, col in zip(*np.nonzero(iou >= self.threshold), strict=True):
            if col in kept:
                self._overlap[(int(gt_ids[row]), int(pred_ids[col]))] += 1

    def summary(self) -> dict:
        gt_index = {track: i for i, track in enumerate(self._gt_frames)}
        pred_index = {track: i for i, track in enumerate(self._pred_frames)}
        overlap = np.zeros((len(gt_index), len(pred_index)))
        for (gt_id, pred_id), frames in self._overlap.items():
            overlap[gt_index[gt_id], pred_index[pred_id]] = frames
        rows, cols = linear_sum_assignment(-overlap)
        idtp = overlap[rows, cols].sum()
        fn, fp = self.gt - self.tp, self.pred - self.tp
        return {
            "mota": float(1 - (fn + fp + self.switches) / max(self.gt, 1)),
            "idf1": float(2 * idtp / max(self.gt + self.pred, 1)),
            "precision": self.tp / max(self.pred, 1),
            "recall": self.tp / max(self.gt, 1),
            "id_switches": int(self.switches),
            "gt_tracks": len(gt_index),
            "predicted_tracks": len(pred_index),
        }

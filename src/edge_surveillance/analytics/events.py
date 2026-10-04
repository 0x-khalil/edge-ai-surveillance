"""Line crossing, restricted zones and people counting on top of track positions.

Everything here is runtime-agnostic: input is a mapping of track id to the point where the
person touches the ground (bottom centre of the box), which is what lines and zones refer to.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import cv2
import numpy as np

Point = tuple[float, float]


def ground_points(ids: np.ndarray, xyxy: np.ndarray) -> dict[int, Point]:
    """Bottom-centre point of every tracked box."""
    return {
        int(i): (float(x1 + x2) / 2, float(y2))
        for i, (x1, _, x2, y2) in zip(ids, xyxy, strict=True)
    }


def _cross(origin: Point, a: Point, b: Point) -> float:
    return (a[0] - origin[0]) * (b[1] - origin[1]) - (a[1] - origin[1]) * (b[0] - origin[0])


def segments_intersect(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    """True if the two segments properly cross each other."""
    return (
        _cross(q1, q2, p1) * _cross(q1, q2, p2) < 0 and _cross(p1, p2, q1) * _cross(p1, p2, q2) < 0
    )


@dataclass
class LineCounter:
    """Directional counter for a line drawn from ``start`` to ``end``.

    ``in`` means moving to the right-hand side of the arrow start -> end as seen in the image.
    A side only counts once the point is ``margin`` pixels away from the line, so a person
    standing on the line with a jittering box does not produce repeated crossings.
    """

    name: str
    start: Point
    end: Point
    margin: float = 8.0
    count_in: int = 0
    count_out: int = 0
    _last: dict[int, tuple[Point, int]] = field(default_factory=dict)

    def update(self, points: dict[int, Point], frame: int) -> list[dict]:
        events = []
        length = float(np.hypot(self.end[0] - self.start[0], self.end[1] - self.start[1]))
        for track_id, point in points.items():
            distance = _cross(self.start, self.end, point) / length
            if abs(distance) < self.margin:
                continue
            side = 1 if distance > 0 else -1
            previous = self._last.get(track_id)
            self._last[track_id] = (point, side)
            if previous is None or previous[1] == side:
                continue
            # Changing sides beyond the end of the drawn segment is not a crossing.
            if not segments_intersect(previous[0], point, self.start, self.end):
                continue
            direction = "in" if side > 0 else "out"
            if side > 0:
                self.count_in += 1
            else:
                self.count_out += 1
            events.append(
                {
                    "type": "line_crossing",
                    "line": self.name,
                    "direction": direction,
                    "track_id": track_id,
                    "frame": frame,
                }
            )
        return events


@dataclass
class ZoneMonitor:
    """Restricted polygon. Raises one alert per visit after ``dwell_frames`` inside.

    A visit survives up to ``grace_frames`` without a sighting, which bridges short occlusions.
    """

    name: str
    polygon: list[Point]
    dwell_frames: int = 15
    grace_frames: int = 15
    alerts: int = 0
    _visits: dict[int, dict] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._contour = np.array(self.polygon, dtype=np.float32).reshape(-1, 1, 2)

    def contains(self, point: Point) -> bool:
        return cv2.pointPolygonTest(self._contour, point, False) >= 0

    @property
    def occupants(self) -> set[int]:
        """Tracks currently on a visit."""
        return set(self._visits)

    @property
    def intruders(self) -> set[int]:
        """Tracks whose visit has lasted long enough to raise an alert."""
        return {i for i, visit in self._visits.items() if visit["alerted"]}

    def update(self, points: dict[int, Point], frame: int) -> list[dict]:
        events = []
        for track_id, point in points.items():
            if self.contains(point):
                visit = self._visits.setdefault(track_id, {"start": frame, "alerted": False})
                visit["last"] = frame
                if not visit["alerted"] and frame - visit["start"] + 1 >= self.dwell_frames:
                    visit["alerted"] = True
                    self.alerts += 1
                    events.append(self._event("zone_intrusion", track_id, frame, visit))
        for track_id, visit in list(self._visits.items()):
            if frame - visit["last"] > self.grace_frames:
                del self._visits[track_id]
                if visit["alerted"]:
                    events.append(self._event("zone_exit", track_id, frame, visit))
        return events

    def _event(self, kind: str, track_id: int, frame: int, visit: dict) -> dict:
        inside = visit["last"] - visit["start"] + 1
        return {
            "type": kind,
            "zone": self.name,
            "track_id": track_id,
            "frame": frame,
            "frames_inside": inside,
        }


@dataclass
class PeopleCounter:
    """Current, peak and unique people. An id counts as unique after ``min_hits`` frames."""

    min_hits: int = 5
    current: int = 0
    peak: int = 0
    unique: int = 0
    _hits: dict[int, int] = field(default_factory=lambda: defaultdict(int))

    def update(self, ids) -> None:
        self.current = len(ids)
        self.peak = max(self.peak, self.current)
        for track_id in ids:
            self._hits[track_id] += 1
            self.unique += self._hits[track_id] == self.min_hits


class SceneAnalytics:
    """All analytics of one camera, configured from a scene file."""

    def __init__(self, scene: dict):
        self.lines = [
            LineCounter(li["name"], tuple(li["start"]), tuple(li["end"]), li.get("margin", 8.0))
            for li in scene.get("lines", [])
        ]
        self.zones = [
            ZoneMonitor(
                zone["name"],
                [tuple(p) for p in zone["polygon"]],
                zone.get("dwell_frames", 15),
                zone.get("grace_frames", 15),
            )
            for zone in scene.get("zones", [])
        ]
        self.people = PeopleCounter(scene.get("min_hits", 5))

    def update(self, ids: np.ndarray, xyxy: np.ndarray, frame: int) -> list[dict]:
        points = ground_points(ids, xyxy)
        self.people.update(points)
        events = []
        for monitor in (*self.lines, *self.zones):
            events += monitor.update(points, frame)
        return events

    def summary(self) -> dict:
        return {
            "people": {"unique_tracks": self.people.unique, "peak": self.people.peak},
            "lines": {li.name: {"in": li.count_in, "out": li.count_out} for li in self.lines},
            "zones": {zone.name: {"alerts": zone.alerts} for zone in self.zones},
        }

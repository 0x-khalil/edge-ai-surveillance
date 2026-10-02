"""MOT17Det: download, sequence access and conversion to YOLO format.

Frames are read straight from the archive, so full sequences are never unpacked to disk.
Ground-truth columns: frame, track id, left, top, width, height, valid, class, visibility.
"""

from __future__ import annotations

import configparser
import shutil
import time
import urllib.request
import zipfile
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

URL = "https://motchallenge.net/data/MOT17Det.zip"
ARCHIVE = "MOT17Det.zip"

PEDESTRIAN = 1
# Pedestrian, person on vehicle, static person: all of them look like people to a detector.
PERSON_CLASSES = (1, 2, 7)


def download(url: str, target: Path, attempts: int = 5) -> Path:
    """Download ``url`` unless it exists, resuming after connection errors.

    A partial file never ends up at ``target``.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return target
    partial = target.with_suffix(target.suffix + ".part")
    for attempt in range(1, attempts + 1):
        done = partial.stat().st_size if partial.exists() else 0
        print(f"Downloading {url}" + (f" (resuming at {done / 2**20:.0f} MB)" if done else ""))
        request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                if response.status != 206:  # the server ignored the range: start over
                    done = 0
                expected = done + int(response.headers.get("Content-Length") or 0)
                with partial.open("ab" if done else "wb") as out:
                    shutil.copyfileobj(response, out, 1 << 20)
            if partial.stat().st_size >= expected:
                partial.replace(target)
                return target
        except OSError as exc:  # includes URLError and timeouts
            if getattr(exc, "code", None) == 416:  # stale partial file
                partial.unlink(missing_ok=True)
            print(f"Attempt {attempt} failed: {exc}")
        time.sleep(min(2**attempt, 30))
    raise OSError(f"Could not download {url} after {attempts} attempts")


class MotSequence:
    """One annotated MOT17 training sequence inside the archive."""

    def __init__(self, archive: str | Path, number: str):
        self.zip = zipfile.ZipFile(archive)
        self.name = f"MOT17-{number}"
        self.root = f"train/{self.name}"
        ini = configparser.ConfigParser()
        ini.read_string(self.zip.read(f"{self.root}/seqinfo.ini").decode())
        info = ini["Sequence"]
        self.fps = float(info["frameRate"])
        self.length = int(info["seqLength"])
        self.width, self.height = int(info["imWidth"]), int(info["imHeight"])
        text = self.zip.read(f"{self.root}/gt/gt.txt").decode().splitlines()
        self.gt = np.loadtxt(text, delimiter=",", ndmin=2)

    def image_bytes(self, frame: int) -> bytes:
        return self.zip.read(f"{self.root}/img1/{frame:06d}.jpg")

    def image(self, frame: int) -> np.ndarray:
        return cv2.imdecode(np.frombuffer(self.image_bytes(frame), np.uint8), cv2.IMREAD_COLOR)

    def frames(self, limit: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
        for frame in range(1, min(self.length, limit or self.length) + 1):
            yield frame, self.image(frame)

    def person_boxes(self, frame: int, min_visibility: float) -> np.ndarray:
        """Detection targets as clipped xyxy boxes."""
        rows = self.gt[self.gt[:, 0] == frame]
        rows = rows[np.isin(rows[:, 7], PERSON_CLASSES) & (rows[:, 8] >= min_visibility)]
        return clip_boxes(rows[:, 2:6], self.width, self.height)


def clip_boxes(xywh: np.ndarray, width: int, height: int) -> np.ndarray:
    """Convert left/top/width/height to xyxy, clip to the image and drop boxes under 2 px."""
    xywh = np.asarray(xywh, dtype=float).reshape(-1, 4)
    xyxy = np.concatenate([xywh[:, :2], xywh[:, :2] + xywh[:, 2:]], axis=1)
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, width)
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, height)
    return xyxy[((xyxy[:, 2:] - xyxy[:, :2]) >= 2).all(axis=1)]


def yolo_lines(xyxy: np.ndarray, width: int, height: int) -> str:
    """Format xyxy pixel boxes as normalised YOLO label lines for the single class 0."""
    centre = (xyxy[:, :2] + xyxy[:, 2:]) / 2 / (width, height)
    size = (xyxy[:, 2:] - xyxy[:, :2]) / (width, height)
    return "\n".join("0 " + " ".join(f"{v:.6f}" for v in row) for row in np.hstack([centre, size]))


def write_sample(root: Path, split: str, stem: str, image: bytes, label: str) -> None:
    for kind, suffix, content in (
        ("images", ".jpg", image),
        ("labels", ".txt", label.encode()),
    ):
        path = root / kind / split / f"{stem}{suffix}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def convert(archive: Path, root: Path, data_cfg: dict) -> dict[str, dict]:
    """Write the configured splits and return image/box counts for each of them."""
    summary = {}
    for split, numbers in data_cfg["splits"].items():
        samples = []
        for number in numbers:
            sequence = MotSequence(archive, number)
            step = data_cfg["stride"][split]
            samples += [(sequence, frame) for frame in range(1, sequence.length + 1, step)]
        limit = data_cfg["limit"][split]
        if limit and limit < len(samples):  # spread the subset over all sequences
            picks = np.linspace(0, len(samples) - 1, limit).round().astype(int)
            samples = [samples[i] for i in picks]
        boxes_total = 0
        for sequence, frame in samples:
            boxes = sequence.person_boxes(frame, data_cfg["min_visibility"])
            boxes_total += len(boxes)
            label = yolo_lines(boxes, sequence.width, sequence.height)
            stem = f"{sequence.name}_{frame:06d}"
            write_sample(root, split, stem, sequence.image_bytes(frame), label)
        summary[split] = {"images": len(samples), "boxes": boxes_total, "sequences": numbers}
    return summary

"""End-to-end surveillance loop: frames -> detection -> tracking -> events -> video and logs."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import yaml

from .analytics.events import SceneAnalytics
from .data.mot17 import ARCHIVE, MotSequence
from .inference.detector import Detector
from .tracking.bytetrack import ByteTracker
from .visualization import VideoWriter, annotate


def open_source(cfg: dict, source: str | None) -> tuple[Iterator[np.ndarray], float]:
    """Yield frames of a video file, camera index, stream URL or (default) the demo sequence."""
    if source is None:
        archive = Path(cfg["paths"]["raw"]) / ARCHIVE
        sequence = MotSequence(archive, cfg["demo"]["sequence"])
        return (image for _, image in sequence.frames()), sequence.fps
    capture = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not capture.isOpened():
        raise OSError(f"Cannot open video source {source!r}")

    def frames() -> Iterator[np.ndarray]:
        try:
            while True:
                ok, image = capture.read()
                if not ok:
                    return
                yield image
        finally:
            capture.release()

    return frames(), capture.get(cv2.CAP_PROP_FPS) or 30.0


def run(
    cfg: dict,
    source: str | None = None,
    scene_path: str | None = None,
    backend: str = "torch",
    precision: str = "fp32",
    device: str = "cuda",
    name: str = "demo",
    max_frames: int | None = None,
) -> dict:
    """Process a source; write ``<name>.mp4``, ``<name>_events.jsonl`` and ``<name>.json``."""
    if scene_path:
        scene = yaml.safe_load(Path(scene_path).read_text())
    elif source is None:
        scene = yaml.safe_load(Path(cfg["demo"]["scene"]).read_text())
    else:
        scene = {}  # the demo scene's coordinates mean nothing for another camera
    detector = Detector.from_config(cfg, backend, precision, device)
    frames, fps = open_source(cfg, source)
    tracker, analytics = ByteTracker(cfg["tracker"], fps), SceneAnalytics(scene)
    limit = max_frames or cfg["demo"]["max_frames"]

    out = Path(cfg["paths"]["results"])
    out.mkdir(parents=True, exist_ok=True)
    writer, events, seconds, frame = None, [], [], 0
    try:
        for frame, image in enumerate(frames, start=1):
            start = time.perf_counter()
            tracks = tracker.update(detector(image), image)
            events += analytics.update(tracks.ids, tracks.xyxy, frame)
            seconds.append(time.perf_counter() - start)
            if writer is None:
                height, width = image.shape[:2]
                writer = VideoWriter(out / f"{name}.mp4", width, height, fps)
            writer.write(annotate(image, tracks, analytics, 1 / float(np.median(seconds[-30:]))))
            if limit and frame >= limit:
                break
    finally:
        if writer:
            writer.__exit__()
    if not frame:
        raise ValueError("The source contains no frames")

    with (out / f"{name}_events.jsonl").open("w") as handle:
        handle.writelines(json.dumps(event) + "\n" for event in events)
    summary = {
        "source": source or f"MOT17-{cfg['demo']['sequence']}",
        "runtime": {"backend": backend, "precision": precision, "device": device},
        "frames": frame,
        "source_fps": fps,
        # Excludes decoding, drawing and video encoding.
        "pipeline_fps_median": round(1 / float(np.median(seconds)), 1),
        **analytics.summary(),
    }
    (out / f"{name}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary

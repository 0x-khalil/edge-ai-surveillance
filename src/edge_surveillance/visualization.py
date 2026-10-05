"""Frame annotation and H.264 video/GIF writing."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from .analytics.events import SceneAnalytics
from .tracking.bytetrack import Tracks

# BGR
NORMAL, ALERT, LINE, WHITE, DARK = (
    (224, 125, 37),
    (61, 60, 220),
    (0, 166, 242),
    (255, 255, 255),
    (25, 25, 25),
)


def _text(image, text, origin, scale, colour, background):
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = max(int(origin[0]), 0), max(int(origin[1]), h + base)
    cv2.rectangle(image, (x, y - h - base), (x + w + 4, y + 2), background, -1)
    cv2.putText(
        image, text, (x + 2, y - base // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA
    )


def annotate(image: np.ndarray, tracks: Tracks, analytics: SceneAnalytics, fps: float | None):
    """Draw boxes, ids, lines, zones and live counters on a copy of the frame."""
    canvas = image.copy()
    unit = image.shape[0] / 1080
    intruders = set().union(*(zone.intruders for zone in analytics.zones))
    for zone in analytics.zones:
        polygon = np.array(zone.polygon, dtype=np.int32)
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [polygon], ALERT)
        opacity = 0.35 if zone.intruders else 0.15
        canvas = cv2.addWeighted(overlay, opacity, canvas, 1 - opacity, 0)
        cv2.polylines(canvas, [polygon], True, ALERT, 2, cv2.LINE_AA)
        _text(canvas, zone.name, polygon[0], 0.8 * unit, WHITE, ALERT)
    for line in analytics.lines:
        start, end = (tuple(map(int, p)) for p in (line.start, line.end))
        cv2.line(canvas, start, end, LINE, max(2, round(4 * unit)), cv2.LINE_AA)
        _text(canvas, line.name, start, 0.8 * unit, DARK, LINE)
    for track_id, box in zip(tracks.ids, tracks.xyxy.astype(int), strict=True):
        colour = ALERT if track_id in intruders else NORMAL
        cv2.rectangle(canvas, box[:2].tolist(), box[2:].tolist(), colour, max(2, round(3 * unit)))
        _text(canvas, f"#{track_id}", box[:2], 0.7 * unit, WHITE, colour)

    people = analytics.people
    panel = [f"People now {people.current} | unique tracks {people.unique}"]
    panel += [f"{li.name}: in {li.count_in} / out {li.count_out}" for li in analytics.lines]
    panel += [f"{zone.name}: {zone.alerts} alerts" for zone in analytics.zones]
    if fps:
        panel.append(f"{fps:.0f} FPS (detect + track)")
    for row, text in enumerate(panel):
        _text(canvas, text, (16 * unit, (44 + 42 * row) * unit), 1.0 * unit, WHITE, DARK)
    return canvas


class VideoWriter:
    """Pipe BGR frames to the bundled ffmpeg; the H.264 result plays in browsers."""

    def __init__(self, path: Path, width: int, height: int, fps: float, out_height: int = 720):
        import imageio_ffmpeg

        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error"]
        command += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}"]
        command += ["-r", str(fps), "-i", "-", "-vf", f"scale=-2:{out_height}"]
        command += ["-c:v", "libx264", "-crf", "28", "-pix_fmt", "yuv420p"]
        command += ["-movflags", "+faststart", str(path)]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        self.process.stdin.write(frame.tobytes())

    def __enter__(self) -> VideoWriter:
        return self

    def __exit__(self, *_) -> None:
        self.process.stdin.close()
        if self.process.wait():
            raise RuntimeError(f"ffmpeg failed while writing {self.path}")


def make_gif(video: Path, target: Path, start: float = 0, seconds: float = 6, width: int = 640):
    """Short looping preview for the README."""
    import imageio_ffmpeg

    filters = (
        f"fps=8,scale={width}:-1:flags=lanczos,split[a][b];"
        "[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer:bayer_scale=4"
    )
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", str(start)]
    command += ["-t", str(seconds), "-i", str(video), "-vf", filters, str(target)]
    subprocess.run(command, check=True)

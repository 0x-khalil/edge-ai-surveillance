"""CrowdHuman: optional extra training data (15,000 images, non-commercial research licence)."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from .mot17 import clip_boxes, download, write_sample, yolo_lines

BASE_URL = "https://huggingface.co/datasets/sshao0516/CrowdHuman/resolve/main"


def parse_annotations(text: str) -> dict[str, np.ndarray]:
    """Map image id to full-body xywh boxes, matching MOT17's full-body convention.

    Ignore regions (crowds, reflections, statues) carry no usable box and are dropped.
    """
    boxes = {}
    for line in filter(None, text.splitlines()):
        record = json.loads(line)
        boxes[record["ID"]] = np.array(
            [
                box["fbox"]
                for box in record["gtboxes"]
                if box["tag"] == "person" and not box.get("extra", {}).get("ignore", 0)
            ],
            dtype=float,
        ).reshape(-1, 4)
    return boxes


def convert_archive(
    archive: Path, annotations: dict[str, np.ndarray], root: Path, limit: int | None = None
) -> dict[str, int]:
    """Convert one image archive into the training split."""
    images = total = 0
    with zipfile.ZipFile(archive) as handle:
        for name in sorted(n for n in handle.namelist() if n.endswith(".jpg")):
            if limit is not None and images >= limit:
                break
            image_id = Path(name).stem
            if image_id not in annotations:
                continue
            content = handle.read(name)
            width, height = Image.open(io.BytesIO(content)).size
            boxes = clip_boxes(annotations[image_id], width, height)
            stem = "crowdhuman_" + image_id.replace(",", "_")
            write_sample(root, "train", stem, content, yolo_lines(boxes, width, height))
            images, total = images + 1, total + len(boxes)
    return {"images": images, "boxes": total}


def prepare(raw: Path, root: Path, data_cfg: dict) -> dict[str, int]:
    """Download and convert archive by archive, so peak disk use stays near one archive."""
    odgt = download(f"{BASE_URL}/annotation_train.odgt", raw / "annotation_train.odgt")
    annotations = parse_annotations(odgt.read_text(encoding="utf-8"))
    summary = {"images": 0, "boxes": 0}
    for name in data_cfg["crowdhuman_archives"]:
        limit = data_cfg["crowdhuman_limit"]
        remaining = None if limit is None else limit - summary["images"]
        if remaining is not None and remaining <= 0:
            break
        archive = download(f"{BASE_URL}/{name}", raw / name)
        part = convert_archive(archive, annotations, root, remaining)
        summary = {key: summary[key] + part[key] for key in summary}
        if not data_cfg["keep_archives"]:
            archive.unlink()
    return summary

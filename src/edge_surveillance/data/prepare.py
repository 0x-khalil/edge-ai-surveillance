"""Build the YOLO-format dataset described by the configuration."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import yaml

from . import crowdhuman, mot17


def prepare_dataset(cfg: dict) -> Path:
    """Create the dataset and return the path of its ``data.yaml``.

    An existing dataset is reused only if it was built with the same data settings.
    """
    raw, root = Path(cfg["paths"]["raw"]), Path(cfg["paths"]["dataset"]).resolve()
    manifest_path, data_yaml = root / "manifest.json", root / "data.yaml"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text())["config"] == cfg["data"]:
            print(f"Dataset is up to date: {root}")
            return data_yaml
    for folder in ("images", "labels"):  # only folders this function creates
        shutil.rmtree(root / folder, ignore_errors=True)
    manifest_path.unlink(missing_ok=True)

    archive = mot17.download(mot17.URL, raw / mot17.ARCHIVE)
    summary = {"mot17": mot17.convert(archive, root, cfg["data"])}
    if cfg["data"]["crowdhuman"]:
        summary["crowdhuman"] = crowdhuman.prepare(raw, root, cfg["data"])

    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": root.as_posix(),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": {0: "person"},
            },
            sort_keys=False,
        )
    )
    # Written last: its presence marks a complete dataset.
    manifest_path.write_text(json.dumps({"config": cfg["data"], "summary": summary}, indent=2))
    print(json.dumps(summary, indent=2))
    return data_yaml


def split_images(cfg: dict, split: str, limit: int | None = None) -> list[Path]:
    """Sorted image paths of a split, optionally thinned evenly to ``limit`` images."""
    paths = sorted((Path(cfg["paths"]["dataset"]) / "images" / split).glob("*.jpg"))
    if not paths:
        raise FileNotFoundError(f"No {split} images found; run `edgesurv prepare` first")
    if limit and limit < len(paths):
        paths = [paths[int(i * len(paths) / limit)] for i in range(limit)]
    return paths

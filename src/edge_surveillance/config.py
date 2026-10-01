"""YAML configuration with single inheritance (``extends``) and dotted overrides."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def _merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict[str, Any]:
    """Load ``path``, resolve ``extends`` and apply ``section.key=value`` overrides.

    Overrides must name an existing key, so a typo fails instead of being ignored.
    """
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = cfg.pop("extends", None)
    if parent:
        cfg = _merge(load_config(path.parent / parent), cfg)

    for item in overrides or []:
        dotted, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"Override must look like section.key=value, got {item!r}")
        *parents, leaf = dotted.split(".")
        node = cfg
        for key in parents:
            node = node.get(key) if isinstance(node, dict) else None
        if not isinstance(node, dict) or leaf not in node:
            raise KeyError(f"Unknown configuration key: {dotted}")
        node[leaf] = yaml.safe_load(raw)
    return cfg

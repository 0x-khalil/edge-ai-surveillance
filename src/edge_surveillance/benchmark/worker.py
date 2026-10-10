"""Measure one configuration in its own process. Started by ``benchmark.runner``.

Reads a JSON job from the path in argv[1] and writes a JSON result (and predictions if asked).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import psutil

from ..inference.backends import load_backend
from ..inference.processing import postprocess, preprocess


def peak_rss_mb() -> float:
    """High-water mark of this process' physical memory."""
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset / 2**20
    if sys.platform.startswith("linux"):
        # Not ru_maxrss: Linux carries the parent's peak over into a new child process.
        status = Path("/proc/self/status").read_text()
        return int(status.split("VmHWM:")[1].split()[0]) / 2**10
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # macOS reports bytes


def gpu_used_mb() -> float:
    """Memory in use on the whole GPU (per-process figures are unavailable on Windows)."""
    import pynvml

    pynvml.nvmlInit()
    return pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(0)).used / 2**20


def measure(job: dict) -> dict:
    on_gpu = job["device"] == "cuda"
    gpu_before = gpu_used_mb() if on_gpu else 0.0
    start = time.perf_counter()
    backend = load_backend(
        job["artifacts"], job["backend"], job["precision"], job["device"], job["threads"]
    )
    load_seconds = time.perf_counter() - start

    # Files stay encoded in memory; decoding happens outside the timed region.
    encoded = [np.fromfile(path, np.uint8) for path in job["images"]]

    def step(data: np.ndarray) -> tuple[float, float, float]:
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        t0 = time.perf_counter()
        batch, box = preprocess(image, job["imgsz"])
        t1 = time.perf_counter()
        output = backend.infer(batch)
        t2 = time.perf_counter()
        postprocess(output, box, job["conf"], job["iou"])
        return t1 - t0, t2 - t1, time.perf_counter() - t2

    for i in range(job["warmup"]):
        step(encoded[i % len(encoded)])
    timings = [step(data) for data in encoded]
    result = {
        "timings_ms": (np.array(timings) * 1000).round(4).tolist(),
        "load_s": load_seconds,
        "ram_mb": peak_rss_mb(),
        "gpu_mb": gpu_used_mb() - gpu_before if on_gpu else None,
    }

    if job.get("predictions"):  # untimed accuracy pass over the test split
        arrays = {}
        for i, path in enumerate(job["accuracy_images"]):
            batch, box = preprocess(cv2.imread(path), job["imgsz"])
            found = postprocess(backend.infer(batch), box, job["eval_conf"], job["eval_iou"])
            arrays[f"b{i}"], arrays[f"s{i}"] = found.xyxy, found.conf
        np.savez(job["predictions"], **arrays)
    return result


if __name__ == "__main__":
    job_path = Path(sys.argv[1])
    spec = json.loads(job_path.read_text())
    Path(spec["output"]).write_text(json.dumps(measure(spec)))

"""Fair comparison of all runtime/precision configurations.

* same images, letterbox, NMS and thread count for every configuration;
* a fresh process per measurement, so memory and caches are not shared;
* several interleaved rounds, so that heat build-up and background load hit all configurations;
* timing covers NumPy input to NumPy output, i.e. it includes GPU transfers.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from ..data.prepare import split_images
from ..detection.metrics import detection_metrics, load_label
from ..hardware import background_load, detect_hardware
from ..inference.backends import model_path

MAX_BACKGROUND_PERCENT = 20


def model_size_mb(artifacts: Path, backend: str, precision: str) -> float:
    """Size on disk; for PyTorch, the serialised weights at the precision that is executed.

    Ultralytics always stores checkpoints in FP16, so the size of ``model.pt`` would make the
    FP32 model look half as large as it is.
    """
    path = model_path(artifacts, backend, precision)
    if backend == "torch":
        import torch
        from ultralytics import YOLO

        model = YOLO(str(path)).model.fuse(verbose=False)
        model = model.half() if precision == "fp16" else model.float()
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        return buffer.tell() / 2**20
    files = [path, path.with_suffix(".bin")] if backend == "openvino" else [path]
    return sum(file.stat().st_size for file in files) / 2**20


def run_job(job: dict, folder: Path) -> dict:
    job_path, output = folder / "job.json", folder / "result.json"
    output.unlink(missing_ok=True)
    job_path.write_text(json.dumps(job | {"output": str(output)}))
    command = [sys.executable, "-m", "edge_surveillance.benchmark.worker", str(job_path)]
    process = subprocess.run(command, capture_output=True, text=True, timeout=1800)
    if process.returncode:
        lines = process.stderr.strip().splitlines() or ["worker crashed without a message"]
        raise RuntimeError(lines[-1])
    return json.loads(output.read_text())


def summarise(rounds: list[dict]) -> dict:
    """Pool all frames of all rounds; keep the per-round medians to expose instability."""
    timings = np.concatenate([np.array(r["timings_ms"]) for r in rounds])
    total = timings.sum(axis=1)
    medians = [float(np.median(np.array(r["timings_ms"]).sum(axis=1))) for r in rounds]
    gpu = [r["gpu_mb"] for r in rounds if r["gpu_mb"] is not None]
    return {
        "preprocess_ms": float(np.median(timings[:, 0])),
        "inference_ms": float(np.median(timings[:, 1])),
        "postprocess_ms": float(np.median(timings[:, 2])),
        "latency_ms": float(np.median(total)),
        "latency_p95_ms": float(np.percentile(total, 95)),
        "fps": float(1000 / np.median(total)),
        "round_medians_ms": medians,
        "ram_mb": float(np.median([r["ram_mb"] for r in rounds])),
        "gpu_mb": float(np.median(gpu)) if gpu else None,
        "load_s": float(np.median([r["load_s"] for r in rounds])),
    }


def benchmark(cfg: dict) -> dict:
    """Run every configuration and write ``results/benchmark.json``."""
    settings = cfg["benchmark"]
    artifacts = Path(cfg["paths"]["artifacts"]).resolve()
    hardware = detect_hardware()
    load = background_load()
    busy = max(load["cpu_percent"], load["gpu_percent"] or 0) > MAX_BACKGROUND_PERCENT
    if busy:
        print(f"WARNING: other programs are using this machine ({load}); timings are unreliable")
    threads = settings["threads"]
    threads = hardware["physical_cores"] if threads == "auto" else threads
    images = split_images(cfg, "test", settings["accuracy_images"])
    common = {
        "artifacts": str(artifacts),
        "threads": threads,
        "imgsz": cfg["model"]["imgsz"],
        "warmup": settings["warmup"],
        "images": [str(p) for p in split_images(cfg, "test", settings["images"])],
        "accuracy_images": [str(p) for p in images],
        "conf": cfg["inference"]["conf"],
        "iou": cfg["inference"]["iou"],
        "eval_conf": cfg["eval"]["conf"],
        "eval_iou": cfg["eval"]["iou"],
    }
    targets = [load_label(path) for path in images]
    entries = [dict(entry) for entry in settings["configs"]]
    measured, errors = {i: [] for i in range(len(entries))}, {}

    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        for round_index in range(settings["rounds"]):
            # Reverse every other round: no configuration always runs on a cool machine.
            order = range(len(entries)) if round_index % 2 == 0 else reversed(range(len(entries)))
            for i in order:
                entry = entries[i]
                if i in errors:
                    continue
                if entry["device"] == "cuda" and not hardware["gpu"]:
                    errors[i] = "no usable CUDA GPU"
                    continue
                job = common | {k: entry[k] for k in ("backend", "precision", "device")}
                if round_index == 0:
                    job["predictions"] = str(folder / f"predictions_{i}.npz")
                try:
                    measured[i].append(run_job(job, folder))
                except (RuntimeError, subprocess.TimeoutExpired) as exc:
                    errors[i] = str(exc)
                    print(f"  {entry['name']} ({entry['device']}) failed: {exc}")
                    continue
                latency = np.median(np.array(measured[i][-1]["timings_ms"]).sum(axis=1))
                print(
                    f"round {round_index + 1} {entry['name']:14s} {entry['device']:4s} "
                    f"{latency:7.2f} ms",
                    flush=True,
                )

        rows = []
        for i, entry in enumerate(entries):
            if i in errors:
                rows.append(entry | {"error": errors[i]})
                continue
            with np.load(folder / f"predictions_{i}.npz") as saved:
                predictions = [(saved[f"b{k}"], saved[f"s{k}"]) for k in range(len(images))]
            accuracy = detection_metrics(predictions, targets)
            accuracy["precision_score"] = accuracy.pop("precision")  # "precision" is fp32/fp16/int8
            rows.append(
                entry
                | summarise(measured[i])
                | accuracy
                | {"size_mb": model_size_mb(artifacts, entry["backend"], entry["precision"])}
            )

    report = {
        "hardware": hardware,
        "protocol": {
            "batch_size": 1,
            "imgsz": common["imgsz"],
            "cpu_threads": threads,
            "timed_images_per_round": len(common["images"]),
            "rounds": settings["rounds"],
            "warmup": settings["warmup"],
            "accuracy_images": len(images),
            "background_load": load,
            "machine_was_busy": busy,
            "ram_source": "per-process peak",
        },
        "results": rows,
    }
    target = Path(cfg["paths"]["results"]) / "benchmark.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2))
    return report

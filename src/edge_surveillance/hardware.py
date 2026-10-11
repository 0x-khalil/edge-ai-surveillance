"""Hardware detection and the settings derived from it."""

from __future__ import annotations

import os
import platform
import time
from importlib import metadata

import psutil

PACKAGES = ("torch", "ultralytics", "onnx", "onnxruntime-gpu", "onnxruntime", "openvino", "nncf")


def _cpu_name() -> str:
    try:
        if platform.system() == "Linux":
            with open("/proc/cpuinfo", encoding="utf-8") as handle:
                return next(li.split(":", 1)[1].strip() for li in handle if "model name" in li)
        if platform.system() == "Windows":
            import winreg

            key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as handle:
                return winreg.QueryValueEx(handle, "ProcessorNameString")[0].strip()
    except (OSError, StopIteration):
        pass
    return platform.processor() or "unknown"


def _versions() -> dict[str, str]:
    found = {}
    for name in PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return found


def detect_hardware() -> dict:
    """Describe this machine. CUDA counts as usable only if a real GPU operation succeeds.

    ``torch.cuda.is_available()`` alone is not enough: it also returns True for GPUs whose
    architecture the installed PyTorch build no longer ships kernels for.
    """
    import torch

    gpu, vram, error = None, 0.0, None
    if torch.cuda.is_available():
        try:
            conv = torch.nn.Conv2d(3, 8, 3).cuda()
            conv(torch.rand(1, 3, 32, 32, device="cuda")).sum().item()
            props = torch.cuda.get_device_properties(0)
            gpu, vram = props.name, round(props.total_memory / 1024**3, 1)
        except RuntimeError as exc:
            error = str(exc).splitlines()[0]
    return {
        "platform": "kaggle" if "KAGGLE_KERNEL_RUN_TYPE" in os.environ else "local",
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "cpu": _cpu_name(),
        "physical_cores": psutil.cpu_count(logical=False) or os.cpu_count() or 1,
        "ram_gb": round(psutil.virtual_memory().total / 1024**3, 1),
        "gpu": gpu,
        "gpu_count": torch.cuda.device_count() if gpu else 0,
        "vram_gb": vram,
        "cuda_error": error,
        "versions": _versions(),
    }


def background_load(seconds: int = 5) -> dict:
    """Average share of CPU and GPU capacity used by other programs while this process idles."""
    gpu = []
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    except Exception:  # no NVIDIA driver: NVML raises its own exception types
        handle = None
    psutil.cpu_percent()
    for _ in range(seconds):
        time.sleep(1)
        if handle:
            # Utilisation is relative to the current clock. An idle GPU runs at a fraction of its
            # maximum, where drawing the desktop alone can show 30%: convert to full capacity.
            clock = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_GRAPHICS)
            maximum = pynvml.nvmlDeviceGetMaxClockInfo(handle, pynvml.NVML_CLOCK_GRAPHICS)
            busy = pynvml.nvmlDeviceGetUtilizationRates(handle).gpu
            gpu.append(busy * clock / maximum)
    return {
        "cpu_percent": psutil.cpu_percent(),
        "gpu_percent": sum(gpu) / len(gpu) if gpu else None,
    }


def training_settings(hardware: dict, batch="auto", workers="auto") -> dict:
    """Resolve ``auto`` values. Batch sizes are conservative choices for a nano model at 640 px."""
    vram = hardware["vram_gb"]
    if batch == "auto":
        batch = 64 if vram >= 22 else 32 if vram >= 14 else 16 if vram >= 7 else 8
    if workers == "auto":
        # Each Windows worker is a full spawned process, so keep the count low on 16 GB machines.
        cap = 4 if hardware["os"].startswith("Windows") else 8
        workers = min(cap, os.cpu_count() or 1)
    return {"device": 0 if hardware["gpu"] else "cpu", "batch": batch, "workers": workers}

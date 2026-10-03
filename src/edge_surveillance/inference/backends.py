"""Inference backends. Each maps a float32 NCHW NumPy batch to a float32 NumPy output.

Host-to-device transfer and synchronisation therefore count towards every backend's latency.
Frameworks are imported lazily so that a process only loads (and pays memory for) what it uses.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

PRECISIONS = ("fp32", "fp16", "int8")


class Backend(Protocol):
    def infer(self, batch: np.ndarray) -> np.ndarray: ...


class TorchBackend:
    """Fused PyTorch model."""

    def __init__(self, path: Path, device: str, precision: str, threads: int | None = None):
        import torch
        from ultralytics import YOLO

        if precision == "int8":
            raise ValueError("PyTorch INT8 is not supported here; use the ONNX or OpenVINO model")
        if precision == "fp16" and device == "cpu":
            raise ValueError("PyTorch FP16 requires a GPU")
        if threads:
            torch.set_num_threads(threads)
        self.torch, self.device = torch, torch.device(device)
        self.dtype = torch.float16 if precision == "fp16" else torch.float32
        self.model = YOLO(str(path)).model.fuse(verbose=False).eval()
        self.model.to(self.device, self.dtype)

    def infer(self, batch: np.ndarray) -> np.ndarray:
        with self.torch.inference_mode():
            tensor = self.torch.from_numpy(batch).to(self.device, self.dtype)
            output = self.model(tensor)
            output = output[0] if isinstance(output, (list, tuple)) else output
            return output.float().cpu().numpy()  # .cpu() waits for the GPU to finish


class OnnxBackend:
    """ONNX Runtime with the CUDA or the CPU execution provider."""

    def __init__(self, path: Path, device: str, precision: str, threads: int | None = None):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.log_severity_level = 3
        providers = ["CPUExecutionProvider"]
        if threads:
            options.intra_op_num_threads = threads
        if device == "cuda":
            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls()  # finds the CUDA libraries that ship with PyTorch
            providers.insert(0, "CUDAExecutionProvider")
        self.session = ort.InferenceSession(str(path), options, providers=providers)
        # ONNX Runtime silently falls back to the CPU. That must never pass as a GPU result.
        if device == "cuda" and "CUDAExecutionProvider" not in self.session.get_providers():
            raise RuntimeError("ONNX Runtime could not initialise its CUDA execution provider")
        self.input = self.session.get_inputs()[0].name

    def infer(self, batch: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input: batch})[0]


class OpenVinoBackend:
    """OpenVINO CPU plugin tuned for single-stream latency."""

    def __init__(self, path: Path, device: str, precision: str, threads: int | None = None):
        import openvino as ov

        if device != "cpu":
            raise ValueError("The OpenVINO backend targets the CPU only")
        config = {"PERFORMANCE_HINT": "LATENCY"}
        if threads:
            config["INFERENCE_NUM_THREADS"] = threads
        self.model = ov.Core().compile_model(str(path), "CPU", config)
        self.request = self.model.create_infer_request()

    def infer(self, batch: np.ndarray) -> np.ndarray:
        self.request.infer({0: batch})
        return self.request.get_output_tensor(0).data.copy()


BACKENDS = {"torch": TorchBackend, "onnx": OnnxBackend, "openvino": OpenVinoBackend}


def model_path(artifacts: str | Path, backend: str, precision: str) -> Path:
    """Location of the exported model for a backend/precision pair."""
    root = Path(artifacts)
    if backend == "torch":
        return root / "model.pt"  # FP16 is a cast at load time, not a separate file
    if backend == "onnx":
        return root / f"model_{precision}.onnx"
    return root / f"openvino_{precision}" / "model.xml"


def load_backend(
    artifacts: str | Path, backend: str, precision: str, device: str, threads: int | None = None
) -> Backend:
    if backend not in BACKENDS or precision not in PRECISIONS:
        raise ValueError(f"Unknown backend/precision: {backend}/{precision}")
    path = model_path(artifacts, backend, precision)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `edgesurv export` first")
    return BACKENDS[backend](path, device, precision, threads)

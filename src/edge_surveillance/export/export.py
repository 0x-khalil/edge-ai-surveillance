"""Export the trained checkpoint to ONNX and OpenVINO in FP32, FP16 and INT8."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from ..data.prepare import split_images
from ..inference.backends import load_backend, model_path
from ..inference.processing import preprocess


def calibration_batches(cfg: dict) -> Iterator[np.ndarray]:
    """Preprocessed training images. Validation and test data are never used to calibrate."""
    for path in split_images(cfg, "train", cfg["export"]["calibration_images"]):
        yield preprocess(cv2.imread(str(path)), cfg["model"]["imgsz"])[0]


def export_onnx_fp32(cfg: dict, artifacts: Path) -> Path:
    from ultralytics import YOLO

    exported = YOLO(str(artifacts / "model.pt")).export(
        format="onnx",
        imgsz=cfg["model"]["imgsz"],
        opset=cfg["export"]["opset"],
        simplify=True,
        dynamic=False,
        device="cpu",
    )
    target = model_path(artifacts, "onnx", "fp32")
    shutil.move(exported, target)
    return target


def export_onnx_fp16(fp32: Path, target: Path) -> None:
    """Convert weights and operators to FP16 but keep FP32 inputs and outputs."""
    import onnx
    from onnxconverter_common import float16

    model = float16.convert_float_to_float16(onnx.load(fp32), keep_io_types=True)
    # Operators such as Resize stay in FP32 behind casts, but the converter leaves outdated type
    # annotations on their outputs, which ONNX Runtime rejects. They are optional: drop them.
    del model.graph.value_info[:]
    onnx.save(model, target)


def head_nodes_to_exclude(fp32: Path) -> list[str]:
    """Nodes of the detection head that must stay in floating point.

    The head's final operations merge box coordinates (0-640) with scores (0-1). One 8-bit scale
    for both would round every score to zero, so only the head's convolutional branches are
    quantized; box decoding, the DFL layer and everything after them are not.
    """
    import onnx

    nodes = onnx.load(fp32).graph.node
    blocks = [int(n.name.split(".")[1].split("/")[0]) for n in nodes if "/model." in n.name]
    head = f"/model.{max(blocks)}/"
    return [
        n.name
        for n in nodes
        if head in n.name and ("/dfl/" in n.name or not ("/cv2." in n.name or "/cv3." in n.name))
    ]


def export_onnx_int8(cfg: dict, fp32: Path, target: Path) -> None:
    """Static QDQ quantization: per-channel weights, activation ranges from calibration."""
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.batches = calibration_batches(cfg)

        def get_next(self):
            batch = next(self.batches, None)
            return None if batch is None else {"images": batch}

    prepared = target.with_suffix(".prep.onnx")
    quant_pre_process(str(fp32), str(prepared), skip_symbolic_shape=True)
    try:
        quantize_static(
            str(prepared),
            str(target),
            Reader(),
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.MinMax,
            nodes_to_exclude=head_nodes_to_exclude(prepared),
        )
    finally:
        prepared.unlink(missing_ok=True)


def export_openvino(cfg: dict, fp32: Path, artifacts: Path) -> None:
    """Convert to OpenVINO IR (FP32, FP16-compressed) and quantize to INT8 with NNCF."""
    import nncf
    import openvino as ov

    model = ov.convert_model(fp32)
    for precision in ("fp32", "fp16"):
        path = model_path(artifacts, "openvino", precision)
        ov.save_model(model, path, compress_to_fp16=precision == "fp16")

    excluded = set(head_nodes_to_exclude(fp32))
    present = {op.get_friendly_name() for op in model.get_ordered_ops()}
    quantized = nncf.quantize(
        model,
        nncf.Dataset(list(calibration_batches(cfg))),
        preset=nncf.QuantizationPreset.MIXED,
        subset_size=cfg["export"]["calibration_images"],
        ignored_scope=nncf.IgnoredScope(names=sorted(excluded & present)),
    )
    ov.save_model(quantized, model_path(artifacts, "openvino", "int8"), compress_to_fp16=False)


def parity(cfg: dict, artifacts: Path) -> dict[str, float]:
    """Largest score difference to PyTorch FP32 on one test image, per exported model."""
    image = cv2.imread(str(split_images(cfg, "test", 1)[0]))
    batch, _ = preprocess(image, cfg["model"]["imgsz"])
    reference = load_backend(artifacts, "torch", "fp32", "cpu").infer(batch)
    report = {}
    for backend in ("onnx", "openvino"):
        for precision in ("fp32", "fp16", "int8"):
            output = load_backend(artifacts, backend, precision, "cpu").infer(batch)
            difference = np.abs(output[0, 4] - reference[0, 4]).max()
            report[f"{backend}_{precision}"] = float(difference)
    if max(report["onnx_fp32"], report["openvino_fp32"]) > 0.01:
        raise RuntimeError(f"FP32 export does not reproduce PyTorch: {report}")
    return report


def export_all(cfg: dict) -> dict:
    """Create every model file and record how closely each one follows PyTorch."""
    artifacts = Path(cfg["paths"]["artifacts"])
    fp32 = export_onnx_fp32(cfg, artifacts)
    export_onnx_fp16(fp32, model_path(artifacts, "onnx", "fp16"))
    export_onnx_int8(cfg, fp32, model_path(artifacts, "onnx", "int8"))
    export_openvino(cfg, fp32, artifacts)
    report = {
        "calibration_images": cfg["export"]["calibration_images"],
        "max_score_difference_vs_pytorch": parity(cfg, artifacts),
    }
    results = Path(cfg["paths"]["results"])
    results.mkdir(parents=True, exist_ok=True)
    (results / "export.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report

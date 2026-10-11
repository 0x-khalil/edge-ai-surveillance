import io
import json
import zipfile

import cv2
import numpy as np
import pytest

from edge_surveillance.benchmark.report import END, START, _load_benchmark, build_report
from edge_surveillance.config import load_config
from edge_surveillance.data import crowdhuman, mot17
from edge_surveillance.hardware import training_settings


def jpeg(width=200, height=100):
    return cv2.imencode(".jpg", np.zeros((height, width, 3), np.uint8))[1].tobytes()


@pytest.fixture
def mot_archive(tmp_path):
    path = tmp_path / "mot.zip"
    ini = "[Sequence]\nframeRate=30\nseqLength=4\nimWidth=200\nimHeight=100\n"
    rows = [
        "1,1,-10,10,30,50,1,1,1.0",  # clipped at the left border
        "1,2,50,10,20,50,1,1,0.1",  # hidden: below the visibility threshold
        "1,3,90,10,20,50,0,3,1.0",  # a car
        "3,1,100,50,20,40,1,1,1.0",
    ]
    with zipfile.ZipFile(path, "w") as handle:
        for number in ("02", "09"):
            root = f"train/MOT17-{number}"
            handle.writestr(f"{root}/seqinfo.ini", ini)
            handle.writestr(f"{root}/gt/gt.txt", "\n".join(rows))
            for frame in range(1, 5):
                handle.writestr(f"{root}/img1/{frame:06d}.jpg", jpeg())
    return path


def test_mot_conversion(mot_archive, tmp_path):
    cfg = {
        "splits": {"train": ["02"], "test": ["09"]},
        "stride": {"train": 2, "test": 1},
        "limit": {"train": None, "test": 2},
        "min_visibility": 0.25,
    }
    summary = mot17.convert(mot_archive, tmp_path / "out", cfg)
    assert summary["train"]["images"] == 2 and summary["train"]["boxes"] == 2
    assert summary["test"]["images"] == 2
    label = (tmp_path / "out/labels/train/MOT17-02_000001.txt").read_text().split()
    np.testing.assert_allclose([float(v) for v in label], [0, 0.05, 0.35, 0.1, 0.5], atol=1e-6)


def test_crowdhuman_conversion(tmp_path):
    person = {"tag": "person", "fbox": [-20, 10, 60, 80], "extra": {}}
    ignored = {"tag": "person", "fbox": [0, 0, 9, 9], "extra": {"ignore": 1}}
    mask = {"tag": "mask", "fbox": [0, 0, 9, 9], "extra": {"ignore": 1}}
    record = {"ID": "273271,abc", "gtboxes": [person, ignored, mask]}
    annotations = crowdhuman.parse_annotations(json.dumps(record) + "\n")
    archive = tmp_path / "part.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("Images/273271,abc.jpg", jpeg())
    summary = crowdhuman.convert_archive(archive, annotations, tmp_path)
    assert summary == {"images": 1, "boxes": 1}
    label = (tmp_path / "labels/train/crowdhuman_273271_abc.txt").read_text().split()
    np.testing.assert_allclose([float(v) for v in label], [0, 0.1, 0.5, 0.2, 0.8], atol=1e-6)


@pytest.mark.parametrize("name", ["base", "smoke", "kaggle", "laptop"])
def test_shipped_configs_have_disjoint_splits(name):
    splits = load_config(f"configs/{name}.yaml")["data"]["splits"]
    sequences = [s for split in splits.values() for s in split]
    assert len(sequences) == len(set(sequences))


def test_config_overrides():
    cfg = load_config("configs/smoke.yaml", ["train.epochs=2", "data.limit.train=10"])
    assert cfg["train"]["epochs"] == 2 and cfg["data"]["limit"]["train"] == 10
    assert cfg["train"]["lr0"] == 0.001  # inherited
    with pytest.raises(KeyError):
        load_config("configs/smoke.yaml", ["train.epoch=2"])


def test_training_settings_follow_vram():
    base = {"os": "Linux", "gpu": "x"}
    assert training_settings(base | {"vram_gb": 8.0})["batch"] == 16
    assert training_settings(base | {"vram_gb": 14.7})["batch"] == 32  # a Kaggle T4
    assert training_settings(base | {"gpu": None, "vram_gb": 0.0})["device"] == "cpu"


def test_inherited_linux_ram_values_are_blanked(tmp_path):
    rows = [{"ram_mb": v} for v in (967.2, 967.2, 1158.0)]
    report = {"hardware": {"os": "Linux 6"}, "protocol": {}, "results": rows}
    (tmp_path / "benchmark.json").write_text(json.dumps(report))
    values = [r["ram_mb"] for r in _load_benchmark(tmp_path)["results"]]
    assert values == [None, None, 1158.0]
    report["protocol"]["ram_source"] = "per-process peak"
    (tmp_path / "benchmark.json").write_text(json.dumps(report))
    assert _load_benchmark(tmp_path)["results"][0]["ram_mb"] == 967.2


def test_report_handles_failures_and_updates_readme(tmp_path):
    row = {
        "name": "ONNX FP32",
        "backend": "onnx",
        "precision": "fp32",
        "device": "cpu",
        "fps": 20.0,
        "latency_ms": 50.0,
        "latency_p95_ms": 60.0,
        "inference_ms": 45.0,
        "size_mb": 10.0,
        "ram_mb": 300.0,
        "gpu_mb": None,
        "map50": 0.5,
        "map50_95": 0.3,
        "precision_score": 0.6,
        "recall": 0.4,
    }
    failed = {
        "name": "ONNX FP32",
        "backend": "onnx",
        "precision": "fp32",
        "device": "cuda",
        "error": "no usable CUDA GPU",
    }
    protocol = {
        "imgsz": 640,
        "cpu_threads": 6,
        "rounds": 3,
        "timed_images_per_round": 60,
        "accuracy_images": 10,
    }
    report = {
        "hardware": {"gpu": None, "cpu": "CPU"},
        "protocol": protocol,
        "results": [failed, row],
    }
    (tmp_path / "benchmark.json").write_text(json.dumps(report))
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{START}\nold\n{END}\nend")
    build_report({"paths": {"results": tmp_path}}, readme)
    content = readme.read_text(encoding="utf-8")
    assert "old" not in content and content.startswith("intro") and content.endswith("end")
    assert "no usable CUDA GPU" in content and "| ONNX FP32 | 20.0 |" in content
    assert (tmp_path / "tradeoff.png").exists()
    assert len(io.StringIO((tmp_path / "benchmark.csv").read_text()).readlines()) == 3

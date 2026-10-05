"""Command line entry point: ``edgesurv <stage> --config configs/smoke.yaml``."""

from __future__ import annotations

import argparse
import json

from .config import load_config


def _hardware(cfg, args):
    from .hardware import detect_hardware, training_settings

    hardware = detect_hardware()
    print(json.dumps(hardware | {"training": training_settings(hardware)}, indent=2))


def _prepare(cfg, args):
    from .data.prepare import prepare_dataset

    prepare_dataset(cfg)


def _train(cfg, args):
    from .detection.train import train

    train(cfg)


def _evaluate(cfg, args):
    from .detection.evaluate import evaluate

    evaluate(cfg)


def _track_eval(cfg, args):
    from .tracking.evaluate import evaluate_tracking

    evaluate_tracking(cfg, args.max_frames)


def _export(cfg, args):
    from .export.export import export_all

    export_all(cfg)


def _benchmark(cfg, args):
    from .benchmark.runner import benchmark

    benchmark(cfg)


def _track(cfg, args):
    from .hardware import detect_hardware
    from .pipeline import run

    device = args.device
    if device == "auto":
        gpu = args.backend != "openvino" and detect_hardware()["gpu"]
        device = "cuda" if gpu else "cpu"
    run(
        cfg,
        args.source,
        args.scene,
        args.backend,
        args.precision,
        device,
        args.name,
        args.max_frames,
    )


def _report(cfg, args):
    from .benchmark.report import build_report

    build_report(cfg, args.readme)


STAGES = {
    "hardware": (_hardware, "show detected hardware and the derived training settings"),
    "prepare": (_prepare, "download and convert the dataset"),
    "train": (_train, "fine-tune the detector"),
    "evaluate": (_evaluate, "mAP, precision and recall on the test split"),
    "track-eval": (_track_eval, "MOTA, IDF1 and counting accuracy on the test sequences"),
    "export": (_export, "create the ONNX and OpenVINO models"),
    "benchmark": (_benchmark, "measure all runtime configurations"),
    "track": (_track, "run the surveillance pipeline on a video, camera or the demo sequence"),
    "report": (_report, "build tables and plots from the measured results"),
    "all": (None, "run every stage in order"),
}
ORDER = ["prepare", "train", "evaluate", "export", "track-eval", "track", "benchmark", "report"]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="edgesurv", description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    for name, (_, description) in STAGES.items():
        sub = commands.add_parser(name, help=description)
        sub.add_argument("--config", default="configs/base.yaml")
        sub.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", dest="overrides")
        if name in ("track", "all"):
            sub.add_argument("--source", help="video file, camera index or stream URL")
            sub.add_argument("--scene", help="YAML file with lines and zones")
            sub.add_argument("--backend", default="torch", choices=["torch", "onnx", "openvino"])
            sub.add_argument("--precision", default="fp32", choices=["fp32", "fp16", "int8"])
            sub.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
            sub.add_argument("--name", default="demo", help="prefix of the output files")
        if name in ("track", "track-eval", "all"):
            sub.add_argument("--max-frames", type=int)
        if name in ("report", "all"):
            sub.add_argument("--readme", help="also refresh the results section of this file")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    for stage in ORDER if args.stage == "all" else [args.stage]:
        print(f"\n=== {stage} ===", flush=True)
        STAGES[stage][0](cfg, args)


if __name__ == "__main__":
    main()

"""Turn measured JSON files into tables, plots and the README results section."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

COLOURS = {"torch": "#257de0", "onnx": "#f47230", "openvino": "#00b894"}
LABELS = {"torch": "PyTorch", "onnx": "ONNX Runtime", "openvino": "OpenVINO"}
MARKERS = {"fp32": "o", "fp16": "s", "int8": "D"}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
START, END = "<!-- results:start -->", "<!-- results:end -->"


def _read(results: Path, name: str) -> dict | None:
    path = results / name
    return json.loads(path.read_text()) if path.exists() else None


def _load_benchmark(results: Path) -> dict | None:
    """Read the benchmark and blank RAM values known to be wrong.

    Early Linux runs used a counter that includes the parent process' peak. There, the lowest
    value, shared by several configurations, is the parent's and not a measurement.
    """
    report = _read(results, "benchmark.json")
    if report and "ram_source" not in report["protocol"]:
        rows = [r for r in report["results"] if "error" not in r]
        floor = min((r["ram_mb"] for r in rows), default=0)
        affected = [r for r in rows if r["ram_mb"] - floor < 1]
        if report["hardware"].get("os", "").startswith("Linux") and len(affected) > 1:
            for row in affected:
                row["ram_mb"] = None
    return report


def _table(header: list[str], rows: list[list[str]]) -> str:
    align = ["---"] + ["---:"] * (len(header) - 1)
    return "\n".join("| " + " | ".join(row) + " |" for row in [header, align, *rows])


def benchmark_table(report: dict) -> str:
    header = ["Configuration", "FPS", "Latency (ms)", "p95 (ms)", "Inference only (ms)"]
    header += ["Size (MB)", "RAM (MB)", "GPU mem (MB)", "mAP50", "mAP50-95", "Precision", "Recall"]
    sections = []
    for device, title in (("cuda", "gpu"), ("cpu", "cpu")):
        rows = []
        for r in (r for r in report["results"] if r["device"] == device):
            if "error" in r:
                rows.append([r["name"], f"not available: {r['error']}"] + [""] * 10)
                continue
            gpu = "–" if r["gpu_mb"] is None else f"{r['gpu_mb']:.0f}"
            ram = "n/a" if r["ram_mb"] is None else f"{r['ram_mb']:.0f}"
            rows.append(
                [r["name"], f"{r['fps']:.1f}", f"{r['latency_ms']:.1f}"]
                + [f"{r['latency_p95_ms']:.1f}", f"{r['inference_ms']:.1f}"]
                + [f"{r['size_mb']:.1f}", ram, gpu]
                + [f"{r[k]:.3f}" for k in ("map50", "map50_95", "precision_score", "recall")]
            )
        if rows:
            name = report["hardware"][title] or "GPU"
            sections.append(f"**{title.upper()}: {name}**\n\n{_table(header, rows)}")
    return "\n\n".join(sections)


def detection_table(report: dict) -> str:
    keys = ("map50", "map50_95", "precision", "recall")
    rows = []
    for key, label in (("pretrained", "COCO-pretrained"), ("fine_tuned", "Fine-tuned")):
        model = report[key]
        rows.append([f"{label}, all test images"] + [f"{model[k]:.3f}" for k in keys])
        for name, values in model["sequences"].items():
            rows.append([f"{label}, {name}"] + [f"{values[k]:.3f}" for k in keys])
    return _table(["Model", "mAP50", "mAP50-95", "Precision", "Recall"], rows)


def tracking_tables(report: dict) -> str:
    rows = [
        [name, str(r["frames"])]
        + [f"{r[k]:.3f}" for k in ("mota", "idf1", "precision", "recall")]
        + [str(r["id_switches"]), str(r["gt_tracks"]), str(r["predicted_tracks"])]
        for name, r in report["sequences"].items()
    ]
    header = ["Sequence", "Frames", "MOTA", "IDF1", "Precision", "Recall"]
    text = _table(header + ["ID switches", "True tracks", "Predicted tracks"], rows)
    if "analytics" not in report:
        return text
    predicted, truth = report["analytics"]["predicted"], report["analytics"]["ground_truth"]
    counts = [
        ["Unique people", *(str(x["people"]["unique_tracks"]) for x in (predicted, truth))],
        ["Peak people in view", *(str(x["people"]["peak"]) for x in (predicted, truth))],
    ]
    for line in truth["lines"]:
        for way in ("in", "out"):
            pair = (str(x["lines"][line][way]) for x in (predicted, truth))
            counts.append([f"Line “{line}”, {way}", *pair])
    for zone in truth["zones"]:
        pair = (str(x["zones"][zone]["alerts"]) for x in (predicted, truth))
        counts.append([f"Zone “{zone}”, alerts", *pair])
    events = _table(["Event count", "System", "Ground truth"], counts)
    return f"{text}\n\nEvent counts on {report['analytics']['sequence']}:\n\n{events}"


def write_csv(report: dict, target: Path) -> None:
    fields = ["name", "device", "backend", "precision", "fps", "latency_ms", "latency_p95_ms"]
    fields += ["preprocess_ms", "inference_ms", "postprocess_ms", "size_mb", "ram_mb", "gpu_mb"]
    fields += ["load_s", "map50", "map50_95", "precision_score", "recall", "error"]
    with target.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["results"])


def _style(ax, title: str, xlabel: str, ylabel: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")


def _legend(figure, backends: list[str]) -> None:
    from matplotlib.patches import Patch

    handles = [Patch(color=COLOURS[b], label=LABELS[b]) for b in backends]
    figure.legend(
        handles=handles, loc="upper right", ncols=len(handles), frameon=False, labelcolor=MUTED
    )


def _panels(report: dict) -> list[tuple[str, list[dict]]]:
    rows = [r for r in report["results"] if "error" not in r]
    groups = [
        (report["hardware"][key], [r for r in rows if r["device"] == device])
        for device, key in (("cuda", "gpu"), ("cpu", "cpu"))
    ]
    return [(title, group) for title, group in groups if group]


def plot_bars(report: dict, metric: str, title: str, xlabel: str, target: Path) -> None:
    """Horizontal bars per device, each device on its own scale."""
    import matplotlib.pyplot as plt

    panels = _panels(report)
    figure, axes = plt.subplots(1, len(panels), figsize=(5.6 * len(panels), 4.2), squeeze=False)
    for ax, (device, rows) in zip(axes[0], panels, strict=True):
        values = [r[metric] for r in rows]
        ax.barh(range(len(rows)), values, height=0.55, color=[COLOURS[r["backend"]] for r in rows])
        for y, value in enumerate(values):
            ax.annotate(
                f"{value:.1f}",
                (value, y),
                (4, 0),
                textcoords="offset points",
                va="center",
                color=INK,
                fontsize=9,
            )
        ax.set_yticks(range(len(rows)), [r["name"] for r in rows])
        ax.invert_yaxis()
        ax.set_xlim(0, max(values) * 1.15)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        _style(ax, device, xlabel)
        ax.tick_params(axis="y", labelcolor=INK)
    figure.suptitle(title, x=0.01, ha="left", fontsize=13, color=INK)
    _legend(figure, list(dict.fromkeys(r["backend"] for _, rows in panels for r in rows)))
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(target, dpi=150, facecolor="white")
    plt.close(figure)


def plot_tradeoff(report: dict, target: Path) -> None:
    """Accuracy against latency: up and to the left is better."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    panels = _panels(report)
    figure, axes = plt.subplots(
        1, len(panels), figsize=(5.6 * len(panels), 4.4), squeeze=False, sharey=True
    )
    for ax, (device, rows) in zip(axes[0], panels, strict=True):
        for r in rows:
            ax.scatter(
                r["latency_ms"],
                r["map50_95"],
                s=90,
                color=COLOURS[r["backend"]],
                marker=MARKERS[r["precision"]],
                edgecolor="white",
                linewidth=1.5,
                zorder=3,
            )
        ax.set_xlim(0, max(r["latency_ms"] for r in rows) * 1.12)
        ax.margins(y=0.25)
        ax.grid(color=GRID, linewidth=0.8)
        _style(ax, device, "Median end-to-end latency (ms)")
    axes[0][0].set_ylabel("mAP50-95 (test split)", color=MUTED)
    figure.suptitle("Accuracy against latency", x=0.01, ha="left", fontsize=13, color=INK)
    _legend(figure, list(dict.fromkeys(r["backend"] for _, rows in panels for r in rows)))
    shapes = [
        Line2D([], [], marker=m, linestyle="", color=MUTED, label=p.upper())
        for p, m in MARKERS.items()
    ]
    axes[0][-1].legend(handles=shapes, frameon=False, labelcolor=MUTED, loc="best")
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(target, dpi=150, facecolor="white")
    plt.close(figure)


def results_markdown(results: Path) -> str:
    """All measured results as Markdown. Sections without a result file are left out."""
    parts = []
    training = _read(results, "training.json")
    if training:
        data, settings = training["data"], training["settings"]
        images = data["mot17"]["train"]["images"]
        extra = data.get("crowdhuman")
        source = f"{images:,} MOT17 images" + (
            f" and {extra['images']:,} CrowdHuman images" if extra else ""
        )
        parts.append(
            f"Training run: up to {settings['epochs']} epochs on {source}, "
            f"{training['minutes']:.1f} minutes on {training['hardware']['gpu'] or 'CPU'}."
        )
    detection = _read(results, "detection.json")
    if detection:
        count = detection["fine_tuned"]["images"]
        table = detection_table(detection)
        parts.append(f"### Detection ({count} images from unseen sequences)\n\n{table}")
    tracking = _read(results, "tracking.json")
    if tracking:
        parts.append(f"### Tracking and counting\n\n{tracking_tables(tracking)}")
    report = _load_benchmark(results)
    if report:
        p = report["protocol"]
        parts.append(
            f"### Edge optimization benchmark\n\nBatch 1, {p['imgsz']}×{p['imgsz']} input, "
            f"{p['cpu_threads']} CPU threads, median of {p['rounds']} × "
            f"{p['timed_images_per_round']} images. Latency includes pre- and post-processing. "
            f"Accuracy uses {p['accuracy_images']} test images.\n\n"
            + (
                "> **Other programs were using this machine during the benchmark: "
                "treat the timings as unreliable.**\n\n"
                if p.get("machine_was_busy")
                else ""
            )
            + benchmark_table(report)
        )
    return "\n\n".join(parts)


def build_report(cfg: dict, readme: str | None = None) -> str:
    """Write tables and plots; optionally replace the marked section of a README."""
    results = Path(cfg["paths"]["results"])
    report = _load_benchmark(results)
    if report:
        import matplotlib

        matplotlib.use("Agg")
        write_csv(report, results / "benchmark.csv")
        plot_bars(
            report,
            "latency_ms",
            "End-to-end latency by configuration (lower is better)",
            "Median latency (ms)",
            results / "latency.png",
        )
        plot_bars(
            report,
            "size_mb",
            "Model size by configuration",
            "Size (MB)",
            results / "model_size.png",
        )
        plot_tradeoff(report, results / "tradeoff.png")
    text = results_markdown(results)
    (results / "RESULTS.md").write_text(f"# Measured results\n\n{text}\n", encoding="utf-8")
    if readme:
        path = Path(readme)
        content = path.read_text(encoding="utf-8")
        if START not in content or END not in content:
            raise ValueError(f"{readme} lacks the {START} / {END} markers")
        block = f"{START}\n{text}\n{END}"
        pattern = re.escape(START) + ".*?" + re.escape(END)
        path.write_text(
            re.sub(pattern, lambda _: block, content, flags=re.DOTALL), encoding="utf-8"
        )
    return text

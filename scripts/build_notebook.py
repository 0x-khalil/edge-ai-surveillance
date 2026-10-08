"""Generate notebooks/kaggle_edge_surveillance.ipynb.

The notebook embeds the project source, so it runs on Kaggle after a single upload, with or
without a GitHub repository. Re-run this script after changing anything it embeds.
"""

import base64
import io
import json
import zipfile
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "notebooks" / "kaggle_edge_surveillance.ipynb"


def bundle() -> str:
    """Zip source, configs and tests with fixed timestamps, so rebuilds are byte-identical."""
    files = [ROOT / "pyproject.toml"]
    for folder, pattern in (("src", "*.py"), ("configs", "*.yaml"), ("tests", "*.py")):
        files += (ROOT / folder).rglob(pattern)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(files):
            info = zipfile.ZipInfo(path.relative_to(ROOT).as_posix(), (2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, path.read_bytes().replace(b"\r\n", b"\n"))
    return base64.b64encode(buffer.getvalue()).decode()


INTRO = """# Real-Time Edge AI Surveillance: full training and benchmarks

Fine-tunes YOLO11n for person detection, adds ByteTrack with line-crossing, restricted-zone and
counting logic, exports to ONNX and OpenVINO, and benchmarks FP32, FP16 and INT8.

**Before running**
1. *Settings → Accelerator*: choose **GPU T4 x2** (one GPU is used) or P100.
2. *Settings → Internet*: **On** (datasets, weights and packages are downloaded).
3. Use *Save Version → Save & Run All* so the run continues without an open browser tab.

Set `QUICK_TEST = True` first if you want to check the whole notebook on a small subset.

Datasets: [MOT17](https://motchallenge.net/data/MOT17/) (CC BY-NC-SA 3.0) and
[CrowdHuman](https://www.crowdhuman.org/) (non-commercial research use)."""

SETTINGS = """QUICK_TEST = False   # True: a few hundred images and 2 epochs, to verify the setup
OVERRIDES = []       # e.g. ["train.epochs=60", "model.weights=yolo11s.pt"]"""

INSTALL = """import subprocess, sys

def pip(*args):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args], check=True)

# Kaggle's CUDA build of PyTorch is kept: no package below may replace it.
import torch, torchvision
from pathlib import Path
Path("/tmp/constraints.txt").write_text(
    f"torch=={torch.__version__}\\ntorchvision=={torchvision.__version__}\\n")
# The CPU and GPU packages of ONNX Runtime overwrite each other's files.
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q",
                "onnxruntime", "onnxruntime-gpu"], check=False)
# ONNX Runtime must match the CUDA major version of PyTorch, whose libraries it loads.
# 1.26.0 is the last release built for CUDA 12; releases from 1.27 on target CUDA 13.
cuda_major = int((torch.version.cuda or "12").split(".")[0])
ort = "onnxruntime-gpu==1.26.0" if cuda_major <= 12 else "onnxruntime-gpu>=1.27"
pip("-c", "/tmp/constraints.txt", ort,
    @PACKAGES@)"""

UNPACK = """import base64, io, os, zipfile

BUNDLE = "@BUNDLE@"
PROJECT = Path("/kaggle/working/edge-surveillance")
PROJECT.mkdir(parents=True, exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode(BUNDLE))).extractall(PROJECT)
os.chdir(PROJECT)
sys.path.insert(0, str(PROJECT / "src"))
pip("--no-deps", "-e", ".")

def edgesurv(stage, *extra):
    \"\"\"Run one pipeline stage in a fresh process and stop the notebook if it fails.\"\"\"
    command = [sys.executable, "-u", "-m", "edge_surveillance.cli", stage,
               "--config", "configs/kaggle.yaml", *extra]
    overrides = list(OVERRIDES)
    if QUICK_TEST:
        overrides += ["train.epochs=2", "data.stride.train=20", "data.stride.test=25",
                      "data.crowdhuman=false", "benchmark.images=20", "benchmark.rounds=1"]
    if overrides:
        command += ["--set", *overrides]
    env = dict(os.environ, PYTHONPATH=str(PROJECT / "src"), CUDA_VISIBLE_DEVICES="0",
               PYTHONIOENCODING="utf-8")
    process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
    for line in process.stdout:
        if "━" not in line or "100%" in line:  # skip unfinished progress bars
            print(line, end="")
    if process.wait():
        raise RuntimeError(f"Stage '{stage}' failed, see the output above")

RESULTS = Path("/kaggle/working/results")"""

SHOW = """import json
from IPython.display import Image, Markdown, Video, display"""


def build():
    requirements = (ROOT / "requirements.txt").read_text().splitlines()
    packages = [r.split("#")[0].strip() for r in requirements]
    packages = [r for r in packages if r and not r.startswith(("-", "torch", "onnxruntime"))]
    install = INSTALL.replace("@PACKAGES@", ",\n    ".join(json.dumps(p) for p in packages))
    md, code = new_markdown_cell, new_code_cell
    cells = [
        md(INTRO),
        code(SETTINGS),
        md("## 1. Environment"),
        code(install),
        code(UNPACK.replace("@BUNDLE@", bundle())),
        md(
            "Hardware detection runs a real GPU operation, because a GPU can be visible yet "
            "unsupported by the installed PyTorch build. Batch size and workers follow from it."
        ),
        code(
            'edgesurv("hardware")\n'
            "import torch\n"
            "assert torch.cuda.is_available(), "
            '"No GPU: choose one under Settings > Accelerator"\n'
            'subprocess.run([sys.executable, "-m", "pytest", "-q"], check=True)'
        ),
        md(
            "## 2. Data\n\nSplits are made by **sequence**: 02, 04, 05, 10 plus CrowdHuman for "
            "training, 11 for checkpoint selection, 09 and 13 for testing only."
        ),
        code('edgesurv("prepare")'),
        md("## 3. Training"),
        code('edgesurv("train")'),
        md("## 4. Detection accuracy: pretrained against fine-tuned"),
        code(
            f"{SHOW}\nfrom edge_surveillance.benchmark import report as rp\n\n"
            'edgesurv("evaluate")\n'
            'display(Markdown(rp.detection_table(json.loads((RESULTS / "detection.json")'
            ".read_text()))))"
        ),
        md("## 5. Export: ONNX and OpenVINO in FP32, FP16 and INT8"),
        code('edgesurv("export")'),
        md("## 6. Tracking, line crossing, restricted zone and counting"),
        code(
            'edgesurv("track-eval")\n'
            'display(Markdown(rp.tracking_tables(json.loads((RESULTS / "tracking.json")'
            ".read_text()))))"
        ),
        code('edgesurv("track")\ndisplay(Video(str(RESULTS / "demo.mp4"), embed=True, width=900))'),
        md(
            "## 7. Edge optimization benchmark\n\nEvery configuration runs in its own process, in "
            "several interleaved rounds, with identical pre- and post-processing."
        ),
        code(
            'edgesurv("benchmark")\nedgesurv("report")\n'
            'display(Markdown((RESULTS / "RESULTS.md").read_text(encoding="utf-8")))\n'
            'for name in ("latency", "tradeoff", "model_size"):\n'
            '    display(Image(str(RESULTS / f"{name}.png")))'
        ),
        md(
            "## 8. Download\n\nUnzip `edge_surveillance_results.zip` into the repository's "
            "`results/kaggle/` folder, then refresh the README with\n"
            "`edgesurv report --set paths.results=results/kaggle --readme README.md`."
        ),
        code(
            'with zipfile.ZipFile("/kaggle/working/edge_surveillance_results.zip", "w",\n'
            "                     zipfile.ZIP_DEFLATED) as archive:\n"
            '    for path in sorted(RESULTS.glob("*")):\n'
            "        archive.write(path, path.name)\n"
            "import shutil\n"
            'shutil.make_archive("/kaggle/working/edge_surveillance_models", "zip", '
            '"/kaggle/working/artifacts")\n'
            'print(*sorted(p.name for p in Path("/kaggle/working").glob("*.zip")), sep="\\n")'
        ),
    ]
    for index, cell in enumerate(cells):
        cell["id"] = f"cell-{index:02d}"
    notebook = new_notebook(cells=cells)
    notebook.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {
            "accelerator": "nvidiaTeslaT4",
            "isGpuEnabled": True,
            "isInternetEnabled": True,
            "language": "python",
            "sourceType": "notebook",
        },
    }
    nbformat.validate(notebook)
    TARGET.parent.mkdir(exist_ok=True)
    TARGET.write_text(nbformat.writes(notebook) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {TARGET} ({TARGET.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    build()

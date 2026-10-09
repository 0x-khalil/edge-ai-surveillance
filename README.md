# Real-Time Edge AI Surveillance

Person detection, multi-object tracking and event analytics, optimised for edge inference.
A fine-tuned YOLO11n detector feeds ByteTrack; line crossing, restricted zones and people counting
run on top. The model is exported to ONNX and OpenVINO and measured in FP32, FP16 and INT8.

![Demo: tracked people, a counting line and a restricted zone](docs/demo.gif)

*Held-out MOT17-09 sequence. The orange line counts passers-by per direction; people who stay in the
red zone for half a second trigger an alert. Full video: [results/smoke/demo.mp4](results/smoke/demo.mp4).*

## Results

**OpenVINO INT8 runs the full detection step at 84.6 FPS on a laptop CPU, 4.7 times as fast as PyTorch
FP32 on the same CPU, with a file 3.1 times smaller and mAP50-95 lower by 0.003.**
With tracking and event analytics included, the CPU pipeline processes the 1080p demo sequence at a median
of 54 FPS (video decoding and drawing excluded).

These numbers come from the lightweight local run (`configs/smoke.yaml`), which verifies the pipeline:
5 epochs on 394 images from four scenes. **That is too little data to improve on the COCO-pretrained
weights, which still score higher on unseen scenes** (mAP50 0.618 against 0.537). The speed, size and
quantization comparisons do not depend on this; the accuracy level does. The
[Kaggle notebook](#full-training-on-kaggle) runs the full training with 15,000 additional CrowdHuman
images. Its results are not included yet.

All tables are generated from the JSON files in [results/smoke](results/smoke) by `edgesurv report`.

<!-- results:start -->
Training run: up to 5 epochs on 394 MOT17 images, 2.5 minutes on NVIDIA GeForce RTX 3070 Laptop GPU.

### Detection (128 images from unseen sequences)

| Model | mAP50 | mAP50-95 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| COCO-pretrained, all test images | 0.618 | 0.341 | 0.718 | 0.535 |
| COCO-pretrained, MOT17-09 | 0.854 | 0.566 | 0.873 | 0.818 |
| COCO-pretrained, MOT17-13 | 0.545 | 0.254 | 0.663 | 0.472 |
| Fine-tuned, all test images | 0.537 | 0.285 | 0.668 | 0.454 |
| Fine-tuned, MOT17-09 | 0.822 | 0.515 | 0.791 | 0.734 |
| Fine-tuned, MOT17-13 | 0.429 | 0.191 | 0.597 | 0.370 |

### Tracking and counting

| Sequence | Frames | MOTA | IDF1 | Precision | Recall | ID switches | True tracks | Predicted tracks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MOT17-09 | 525 | 0.533 | 0.593 | 0.941 | 0.574 | 27 | 26 | 33 |
| MOT17-13 | 750 | 0.089 | 0.159 | 0.911 | 0.100 | 12 | 110 | 37 |

Event counts on MOT17-09:

| Event count | System | Ground truth |
| --- | ---: | ---: |
| Unique people | 34 | 26 |
| Peak people in view | 11 | 13 |
| Line “Walkway”, in | 3 | 3 |
| Line “Walkway”, out | 7 | 10 |
| Zone “Store entrance”, alerts | 14 | 17 |

### Edge optimization benchmark

Batch 1, 640×640 input, 6 CPU threads, median of 3 × 60 images. Latency includes pre- and post-processing. Accuracy uses 128 test images.

**GPU: NVIDIA GeForce RTX 3070 Laptop GPU**

| Configuration | FPS | Latency (ms) | p95 (ms) | Inference only (ms) | Size (MB) | RAM (MB) | GPU mem (MB) | mAP50 | mAP50-95 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 | 72.7 | 13.8 | 19.9 | 10.0 | 10.0 | 1046 | 257 | 0.537 | 0.285 | 0.668 | 0.454 |
| PyTorch FP16 | 64.9 | 15.4 | 19.8 | 11.4 | 5.0 | 1282 | 241 | 0.538 | 0.285 | 0.666 | 0.454 |
| ONNX FP32 | 105.0 | 9.5 | 11.0 | 6.3 | 10.2 | 965 | 221 | 0.536 | 0.285 | 0.668 | 0.454 |
| ONNX FP16 | 105.1 | 9.5 | 15.6 | 6.3 | 5.1 | 1160 | 227 | 0.538 | 0.285 | 0.662 | 0.455 |
| ONNX INT8 | 54.9 | 18.2 | 21.1 | 14.9 | 3.1 | 972 | 289 | 0.524 | 0.272 | 0.659 | 0.448 |

**CPU: 11th Gen Intel(R) Core(TM) i5-11400H @ 2.70GHz**

| Configuration | FPS | Latency (ms) | p95 (ms) | Inference only (ms) | Size (MB) | RAM (MB) | GPU mem (MB) | mAP50 | mAP50-95 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 | 18.2 | 55.0 | 58.6 | 50.7 | 10.0 | 624 | – | 0.536 | 0.285 | 0.667 | 0.454 |
| ONNX FP32 | 29.5 | 33.9 | 37.8 | 29.6 | 10.2 | 183 | – | 0.536 | 0.285 | 0.667 | 0.454 |
| ONNX FP16 | 31.6 | 31.6 | 35.3 | 27.6 | 5.1 | 195 | – | 0.536 | 0.284 | 0.666 | 0.452 |
| ONNX INT8 | 43.8 | 22.8 | 25.4 | 19.1 | 3.1 | 136 | – | 0.526 | 0.273 | 0.683 | 0.448 |
| OpenVINO FP32 | 40.3 | 24.8 | 35.7 | 21.3 | 10.3 | 198 | – | 0.536 | 0.285 | 0.667 | 0.454 |
| OpenVINO FP16 | 42.2 | 23.7 | 27.7 | 20.3 | 5.4 | 194 | – | 0.536 | 0.285 | 0.667 | 0.453 |
| OpenVINO INT8 | 84.6 | 11.8 | 13.9 | 8.4 | 3.2 | 188 | – | 0.534 | 0.282 | 0.652 | 0.460 |
<!-- results:end -->

![Accuracy against latency](results/smoke/tradeoff.png)
![Latency by configuration](results/smoke/latency.png)

### What the measurements show

| Target | Recommended | Why |
|---|---|---|
| Intel CPU | OpenVINO INT8 | Fastest CPU option by a factor of two, with almost no loss in accuracy |
| CPU without OpenVINO | ONNX INT8 | 1.5 times as fast as ONNX FP32; costs 0.012 mAP50-95 |
| NVIDIA GPU | ONNX FP16 | As fast as ONNX FP32 at half the file size, same accuracy |

- **The runtime matters before precision does.** Changing only the runtime, still in FP32, makes the CPU
  1.6 (ONNX Runtime) to 2.2 times (OpenVINO) as fast as PyTorch.
- **INT8 is a CPU optimization here.** On the GPU, the INT8 model takes almost twice as long as FP32.
  The likely reason is that ONNX Runtime's CUDA provider has few integer kernels, so the model mostly
  adds conversions. TensorRT, which was not tested, is the usual route to INT8 on NVIDIA GPUs.
- **FP16 saves space, not time.** It halves the file. Neither GPU nor CPU latency improves clearly.
  A model this small probably does not keep the GPU busy enough at batch size 1.
- **The INT8 method matters.** NNCF for OpenVINO loses 0.003 mAP50-95, ONNX Runtime's MinMax calibration
  0.012, with the same calibration images and nearly the same layers kept in floating point.
- **Memory follows the framework, not the model.** PyTorch needs about 620 MB of RAM on the CPU, ONNX
  Runtime and OpenVINO under 200 MB.
- **Tracking is limited by the detector.** On MOT17-13, filmed from a vehicle with many small and distant
  people, recall is only 0.10. A larger input size or model is the first thing to try there.

## How it works

```mermaid
flowchart LR
    V[Video, camera or stream] --> P[Letterbox]
    P --> D{Backend}
    D --> T[PyTorch FP32, FP16]
    D --> O[ONNX Runtime FP32, FP16, INT8]
    D --> I[OpenVINO FP32, FP16, INT8]
    T & O & I --> N[NMS]
    N --> B[ByteTrack]
    B --> L[Line crossing]
    B --> Z[Restricted zones]
    B --> C[People counting]
    L & Z & C --> R[Annotated video, JSON event log]
```

| Module | Purpose |
|---|---|
| `data/` | MOT17 and CrowdHuman download and conversion, sequence-level splits |
| `detection/` | Training, evaluation, mAP50 / mAP50-95 / precision / recall |
| `inference/` | Shared pre- and post-processing, PyTorch / ONNX Runtime / OpenVINO backends |
| `tracking/` | ByteTrack adapter, MOTA and IDF1 |
| `analytics/` | Line crossing, restricted zones, people counting |
| `export/` | ONNX and OpenVINO export, INT8 calibration, parity check against PyTorch |
| `benchmark/` | Isolated workers, interleaved rounds, tables and plots |
| `pipeline.py`, `cli.py` | End-to-end video processing and the `edgesurv` command |

Design decisions, the benchmark protocol and known limitations are explained in
[docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Quick start

Requires Python 3.10 or newer. An NVIDIA GPU is optional; GPU configurations are skipped without one.

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
pip install --no-deps -e .

pytest                            # unit tests, no downloads
edgesurv all --config configs/smoke.yaml   # complete pipeline; downloads MOT17Det (1.9 GB)
```

Stages also run one at a time: `hardware`, `prepare`, `train`, `evaluate`, `export`, `track-eval`,
`track`, `benchmark`, `report`. Any setting can be overridden:

```bash
edgesurv train --config configs/smoke.yaml --set train.epochs=10 model.weights=yolo11s.pt
```

### Use your own video or camera

```bash
edgesurv track --config configs/smoke.yaml --source video.mp4 --scene my_scene.yaml \
    --backend openvino --precision int8 --name my_camera
```

`--source` accepts a file, a camera index such as `0`, or a stream URL. A scene file defines lines and
zones in pixels; see [configs/scenes/mot17_09.yaml](configs/scenes/mot17_09.yaml).

## Full training on Kaggle

1. Upload [notebooks/kaggle_edge_surveillance.ipynb](notebooks/kaggle_edge_surveillance.ipynb) to Kaggle.
   It contains the project source, so nothing else is needed.
2. Select a GPU accelerator and switch Internet on.
3. Choose *Save Version → Save & Run All*.
4. Unzip the resulting `edge_surveillance_results.zip` into `results/kaggle/` and run
   `edgesurv report --set paths.results=results/kaggle --readme README.md`.

The full configuration adds 15,000 CrowdHuman images and trains for up to 40 epochs. The notebook
detects the GPU, checks that it works, and chooses batch size and worker count from it.
After changing the source, regenerate the notebook with `python scripts/build_notebook.py`.

## Data and licences

- Code: AGPL-3.0, as required by the [Ultralytics](https://github.com/ultralytics/ultralytics)
  dependency.
- [MOT17](https://motchallenge.net/data/MOT17/): CC BY-NC-SA 3.0. Milan et al., *MOT16: A Benchmark for
  Multi-Object Tracking*, 2016. The demo video and GIF are derived from it and share its licence.
- [CrowdHuman](https://www.crowdhuman.org/): non-commercial research use. Shao et al., 2018.
- [ByteTrack](https://github.com/ifzhang/ByteTrack): Zhang et al., ECCV 2022.

Datasets and trained weights are not part of this repository. Models trained on these datasets are for
non-commercial use. Check the privacy law that applies to you before you monitor real people.

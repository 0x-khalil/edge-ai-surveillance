# Real-Time Edge AI Surveillance

Person detection, multi-object tracking and event analytics, optimised for edge inference.
A fine-tuned YOLO11n detector feeds ByteTrack; line crossing, restricted zones and people counting
run on top. The model is exported to ONNX and OpenVINO and measured in FP32, FP16 and INT8.

![Demo: tracked people, a counting line and a restricted zone](docs/demo.gif)

*Held-out MOT17-09 sequence. The orange line counts passers-by per direction; people who stay in the
red zone for half a second trigger an alert. Full video: [results/kaggle/demo.mp4](results/kaggle/demo.mp4).*

## Results

**Fine-tuning on MOT17 and CrowdHuman raises mAP50 on unseen scenes from 0.613 to 0.697 and mAP50-95 from
0.337 to 0.401. OpenVINO INT8 keeps that accuracy (0.401), shrinks the model from 10.0 to 3.2 MB and is
the fastest CPU option: 2.5 times as fast as PyTorch on a Kaggle CPU, 5.3 times on a laptop (80 FPS).**

The tables below come from the full run on Kaggle (Tesla T4, 2-core Xeon). Training stopped early after 36
epochs; the best checkpoint is from epoch 26. All tables are generated from the JSON files in
[results/kaggle](results/kaggle) by `edgesurv report`.

<!-- results:start -->
Training run: up to 40 epochs on 629 MOT17 images and 15,000 CrowdHuman images, 93.8 minutes on Tesla T4.

### Detection (255 images from unseen sequences)

| Model | mAP50 | mAP50-95 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| COCO-pretrained, all test images | 0.613 | 0.337 | 0.742 | 0.522 |
| COCO-pretrained, MOT17-09 | 0.848 | 0.557 | 0.878 | 0.802 |
| COCO-pretrained, MOT17-13 | 0.538 | 0.249 | 0.683 | 0.450 |
| Fine-tuned, all test images | 0.697 | 0.401 | 0.715 | 0.616 |
| Fine-tuned, MOT17-09 | 0.899 | 0.650 | 0.874 | 0.809 |
| Fine-tuned, MOT17-13 | 0.634 | 0.297 | 0.678 | 0.565 |

### Tracking and counting

| Sequence | Frames | MOTA | IDF1 | Precision | Recall | ID switches | True tracks | Predicted tracks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MOT17-09 | 525 | 0.647 | 0.590 | 0.873 | 0.768 | 49 | 26 | 52 |
| MOT17-13 | 750 | 0.334 | 0.435 | 0.883 | 0.393 | 75 | 110 | 108 |

Event counts on MOT17-09:

| Event count | System | Ground truth |
| --- | ---: | ---: |
| Unique people | 53 | 26 |
| Peak people in view | 16 | 13 |
| Line “Walkway”, in | 3 | 3 |
| Line “Walkway”, out | 9 | 10 |
| Zone “Store entrance”, alerts | 26 | 17 |

### Edge optimization benchmark

Batch 1, 640×640 input, 2 CPU threads, median of 3 × 100 images. Latency includes pre- and post-processing. Accuracy uses 255 test images.

**GPU: Tesla T4**

| Configuration | FPS | Latency (ms) | p95 (ms) | Inference only (ms) | Size (MB) | RAM (MB) | GPU mem (MB) | mAP50 | mAP50-95 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 | 55.2 | 18.1 | 19.3 | 11.6 | 10.0 | 1158 | 242 | 0.697 | 0.401 | 0.715 | 0.616 |
| PyTorch FP16 | 53.1 | 18.8 | 21.3 | 11.6 | 5.0 | 1362 | 226 | 0.695 | 0.400 | 0.712 | 0.615 |
| ONNX FP32 | 51.1 | 19.6 | 20.3 | 12.6 | 10.2 | 1058 | 188 | 0.697 | 0.401 | 0.715 | 0.616 |
| ONNX FP16 | 68.8 | 14.5 | 15.5 | 7.4 | 5.1 | 1318 | 194 | 0.694 | 0.400 | 0.711 | 0.615 |
| ONNX INT8 | 44.6 | 22.4 | 24.2 | 14.8 | 3.1 | 1068 | 256 | 0.691 | 0.396 | 0.713 | 0.621 |

**CPU: Intel(R) Xeon(R) CPU @ 2.00GHz**

| Configuration | FPS | Latency (ms) | p95 (ms) | Inference only (ms) | Size (MB) | RAM (MB) | GPU mem (MB) | mAP50 | mAP50-95 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 | 8.4 | 119.1 | 125.7 | 112.4 | 10.0 | n/a | – | 0.697 | 0.401 | 0.715 | 0.616 |
| ONNX FP32 | 15.2 | 65.8 | 69.9 | 56.0 | 10.2 | n/a | – | 0.697 | 0.401 | 0.715 | 0.616 |
| ONNX FP16 | 16.7 | 60.0 | 63.8 | 50.0 | 5.1 | n/a | – | 0.695 | 0.400 | 0.711 | 0.615 |
| ONNX INT8 | 14.3 | 70.2 | 74.1 | 60.0 | 3.1 | n/a | – | 0.676 | 0.385 | 0.723 | 0.591 |
| OpenVINO FP32 | 15.8 | 63.3 | 66.7 | 54.6 | 10.3 | n/a | – | 0.697 | 0.401 | 0.715 | 0.616 |
| OpenVINO FP16 | 15.8 | 63.2 | 66.2 | 54.7 | 5.4 | n/a | – | 0.697 | 0.401 | 0.713 | 0.616 |
| OpenVINO INT8 | 21.1 | 47.4 | 49.7 | 38.3 | 3.2 | n/a | – | 0.696 | 0.401 | 0.730 | 0.599 |
<!-- results:end -->

CPU memory is n/a because the counter used in this run was faulty on Linux. The laptop run below has valid
values.

![Accuracy against latency](results/kaggle/tradeoff.png)
![Latency by configuration](results/kaggle/latency.png)

### The same models on a laptop

The model files from Kaggle, measured on an RTX 3070 Laptop GPU and an Intel i5-11400H (6 threads) with the
same 255 test images (`configs/laptop.yaml`):

| Device | Configuration | Laptop FPS | Kaggle FPS | Laptop mAP50-95 | Kaggle mAP50-95 | Laptop RAM (MB) |
|---|---|---:|---:|---:|---:|---:|
| GPU | PyTorch FP32 | 63.4 | 55.2 | 0.401 | 0.401 | 1055 |
| GPU | PyTorch FP16 | 59.1 | 53.1 | 0.400 | 0.400 | 1290 |
| GPU | ONNX FP32 | 91.6 | 51.1 | 0.401 | 0.401 | 970 |
| GPU | ONNX FP16 | 92.3 | 68.8 | 0.400 | 0.400 | 1165 |
| GPU | ONNX INT8 | 50.1 | 44.6 | 0.397 | 0.396 | 979 |
| CPU | PyTorch FP32 | 15.2 | 8.4 | 0.401 | 0.401 | 633 |
| CPU | ONNX FP32 | 25.1 | 15.2 | 0.401 | 0.401 | 192 |
| CPU | ONNX FP16 | 26.4 | 16.7 | 0.400 | 0.400 | 205 |
| CPU | ONNX INT8 | 35.2 | 14.3 | 0.397 | 0.385 | 145 |
| CPU | OpenVINO FP32 | 42.0 | 15.8 | 0.401 | 0.401 | 206 |
| CPU | OpenVINO FP16 | 42.3 | 15.8 | 0.401 | 0.401 | 203 |
| CPU | OpenVINO INT8 | 80.2 | 21.1 | 0.401 | 0.401 | 197 |

Including tracking and event analytics, the laptop processes the 1080p demo sequence at a median of 55 FPS on
the CPU (OpenVINO INT8) and 65 FPS on the GPU (ONNX FP16); video decoding and drawing are excluded.
Laptop timings vary more than those on Kaggle: the medians of the three OpenVINO INT8 rounds range from 10.9
to 15.4 ms. Full table: [results/laptop/RESULTS.md](results/laptop/RESULTS.md).

### What the measurements show

| Target | Recommended | Why |
|---|---|---|
| Intel CPU | OpenVINO INT8 | Fastest CPU option on both machines, less than 0.001 change in mAP50-95 |
| NVIDIA GPU | ONNX FP16 | Fastest or joint fastest on both GPUs, half the file size, same accuracy |

- **More varied data and longer training made the difference.** In the [smoke run](results/smoke/RESULTS.md),
  five epochs on 394 MOT17 frames scored *below* the pretrained
  model (mAP50 0.537 against 0.618). With 15,000 CrowdHuman images added and longer training, the
  fine-tuned model is ahead on both test sequences. The gain is mostly recall (0.522 to 0.616).
- **INT8 gains depend on the CPU.** OpenVINO INT8 is 1.9 times as fast as OpenVINO FP32 on the laptop but
  1.3 times on the Kaggle CPU. ONNX INT8 is faster than ONNX FP32 on the laptop and *slower* on Kaggle.
  A likely reason is hardware support for 8-bit arithmetic (AVX-512 VNNI), which the laptop has.
  Always benchmark on the target device.
- **INT8 accuracy can depend on the CPU as well.** The same ONNX INT8 file scores 0.397 on the laptop but
  0.385 on the Kaggle CPU. This fits a known limitation: without VNNI, ONNX Runtime's 8-bit
  multiplications can overflow. OpenVINO INT8 stays at 0.401 on both.
- **Memory follows the framework, not the model.** On the laptop CPU, PyTorch needs about 630 MB of RAM,
  ONNX Runtime and OpenVINO about 145 to 205 MB.
- **INT8 does not help on these GPUs.** It is the slowest GPU configuration on both. The likely reason is
  that ONNX Runtime's CUDA provider has few integer kernels. TensorRT was not tested.
- **FP16 always halves the file, but does not always save time.** On the T4, ONNX FP16 is 1.3 times as fast
  as FP32; on the RTX 3070 they are practically equal.
- **Tracking identities are the weakest part.** Line counts are close to the truth (3 of 3 in, 9 of 10 out),
  but 26 people produce 53 unique tracks and the zone raises 26 alerts instead of 17. ByteTrack uses
  motion only, so a person often receives a new id after an occlusion. Appearance-based
  re-identification is the logical next step.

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

The full configuration adds 15,000 CrowdHuman images and trains for up to 40 epochs. On a T4,
training took 94 minutes. The notebook
detects the GPU, checks that it works, and chooses batch size and worker count from it.
After changing the source, regenerate the notebook with `python scripts/build_notebook.py`.

### Benchmark the trained models on your own machine

Unzip `edge_surveillance_models.zip` from the Kaggle output into `artifacts/kaggle/`, then run:

```bash
edgesurv prepare --config configs/laptop.yaml
edgesurv benchmark --config configs/laptop.yaml
edgesurv report --config configs/laptop.yaml
```

## Data and licences

- Code: AGPL-3.0, as required by the [Ultralytics](https://github.com/ultralytics/ultralytics)
  dependency.
- [MOT17](https://motchallenge.net/data/MOT17/): CC BY-NC-SA 3.0. Milan et al., *MOT16: A Benchmark for
  Multi-Object Tracking*, 2016. The demo video and GIF are derived from it and share its licence.
- [CrowdHuman](https://www.crowdhuman.org/): non-commercial research use. Shao et al., 2018.
- [ByteTrack](https://github.com/ifzhang/ByteTrack): Zhang et al., ECCV 2022.

Datasets and trained weights are not part of this repository. Models trained on these datasets are for
non-commercial use. Check the privacy law that applies to you before you monitor real people.

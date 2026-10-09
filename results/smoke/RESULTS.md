# Measured results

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

# Measured results

### Edge optimization benchmark

Batch 1, 640×640 input, 6 CPU threads, median of 3 × 100 images. Latency includes pre- and post-processing. Accuracy uses 255 test images.

**GPU: NVIDIA GeForce RTX 3070 Laptop GPU**

| Configuration | FPS | Latency (ms) | p95 (ms) | Inference only (ms) | Size (MB) | RAM (MB) | GPU mem (MB) | mAP50 | mAP50-95 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 | 63.4 | 15.8 | 22.0 | 11.2 | 10.0 | 1055 | 234 | 0.697 | 0.401 | 0.715 | 0.616 |
| PyTorch FP16 | 59.1 | 16.9 | 20.1 | 12.0 | 5.0 | 1290 | 232 | 0.694 | 0.400 | 0.712 | 0.614 |
| ONNX FP32 | 91.6 | 10.9 | 14.8 | 6.9 | 10.2 | 970 | 223 | 0.697 | 0.401 | 0.715 | 0.616 |
| ONNX FP16 | 92.3 | 10.8 | 15.8 | 6.9 | 5.1 | 1165 | 211 | 0.694 | 0.400 | 0.710 | 0.615 |
| ONNX INT8 | 50.1 | 20.0 | 25.6 | 16.2 | 3.1 | 979 | 276 | 0.689 | 0.397 | 0.704 | 0.613 |

**CPU: 11th Gen Intel(R) Core(TM) i5-11400H @ 2.70GHz**

| Configuration | FPS | Latency (ms) | p95 (ms) | Inference only (ms) | Size (MB) | RAM (MB) | GPU mem (MB) | mAP50 | mAP50-95 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 | 15.2 | 65.8 | 80.3 | 60.7 | 10.0 | 633 | – | 0.697 | 0.401 | 0.715 | 0.616 |
| ONNX FP32 | 25.1 | 39.8 | 44.0 | 33.7 | 10.2 | 192 | – | 0.697 | 0.401 | 0.715 | 0.616 |
| ONNX FP16 | 26.4 | 37.9 | 54.1 | 32.7 | 5.1 | 205 | – | 0.695 | 0.400 | 0.711 | 0.615 |
| ONNX INT8 | 35.2 | 28.4 | 43.3 | 23.7 | 3.1 | 145 | – | 0.692 | 0.397 | 0.711 | 0.619 |
| OpenVINO FP32 | 42.0 | 23.8 | 32.5 | 19.9 | 10.3 | 206 | – | 0.697 | 0.401 | 0.715 | 0.616 |
| OpenVINO FP16 | 42.3 | 23.7 | 33.0 | 19.7 | 5.4 | 203 | – | 0.697 | 0.401 | 0.713 | 0.616 |
| OpenVINO INT8 | 80.2 | 12.5 | 19.0 | 8.8 | 3.2 | 197 | – | 0.695 | 0.401 | 0.726 | 0.607 |

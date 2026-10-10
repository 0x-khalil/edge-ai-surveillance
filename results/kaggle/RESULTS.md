# Measured results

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

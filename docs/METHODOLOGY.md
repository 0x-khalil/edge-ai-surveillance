# Methodology

## Data

MOT17Det has seven annotated training sequences. They are split **by sequence**:

| Split | Sequences | Used for |
|---|---|---|
| train | 02, 04, 05, 10 | gradient updates, INT8 calibration |
| val | 11 | checkpoint selection |
| test | 09 (static camera), 13 (moving vehicle) | all reported results |

Neighbouring video frames are nearly identical. Splitting frames at random would place near-copies of
the training images in the test set and inflate every metric.

Labels cover pedestrians, people on vehicles and static people, because all of them look like people.
Boxes with less than 25% visibility are dropped. Boxes are full-body boxes, clipped to the image;
CrowdHuman's `fbox` follows the same convention. The visibility rule also applies to the test set, so
detecting a heavily hidden person counts as a false positive.

## Detection metrics

mAP follows the COCO matching rule: predictions are visited by descending confidence and each takes the
best free target. Precision and recall are given at the confidence with the best F1. The evaluator is
separate from the Ultralytics validator because it must also score ONNX Runtime and OpenVINO. On the
validation split of the local run with square input, both agree: mAP50 0.7602 / 0.7602 and mAP50-95 0.5373 / 0.5367.

## Tracking and events

- ByteTrack receives detections down to a confidence of 0.1; the weak ones only extend existing tracks.
- Lines and zones use the bottom centre of a box, where a person touches the ground.
- A line crossing counts once the point is a margin beyond the line, which suppresses box jitter.
- A zone alert needs a minimum stay and fires once per visit; short occlusions do not end a visit.
- Event counts are checked by running the same logic on the annotated tracks.

MOTA and IDF1 come from a compact implementation that ignores static people, people on vehicles,
distractors and reflections. They are meant for comparisons inside this project, not for the
MOTChallenge leaderboard.

## Export and quantization

- **FP16**: weights and operators in half precision, FP32 inputs and outputs.
- **INT8**: static quantization with per-channel weights. Activation ranges are calibrated on training
  images only. Box decoding and the final merge of boxes (0–640) with scores (0–1) stay in floating
  point: one 8-bit scale for both would round every score to zero.
- After export, FP32 models must reproduce PyTorch's scores within 0.01, otherwise the stage fails.

## Benchmark protocol

- Batch size 1, the same test images, letterbox, NMS and CPU thread count for every configuration.
- Each measurement runs in a new process, so memory and caches are not shared.
- Three rounds. The order is reversed every other round to spread the effects of heat.
- Inference time covers NumPy input to NumPy output and therefore includes GPU transfers.
- FPS is 1000 / median end-to-end latency (pre-processing + inference + NMS). It excludes video decoding,
  tracking and drawing.
- RAM is the peak physical memory of the whole process, including the Python runtime and libraries.
  The Kaggle run used a Linux counter that also contains the parent process' peak (967 MB). Its CPU
  values are therefore shown as n/a; the counter has since been replaced.
- GPU memory is the increase in memory in use on the device, because Windows does not report it per
  process. Other programs can shift it.
- PyTorch model size is the serialised weights at the executed precision. Ultralytics stores checkpoints
  in FP16, so the checkpoint's file size would understate the FP32 model.
- CPU and GPU load from other programs is measured first. Above 20%, the report carries a warning.
  GPU load is scaled by its clock speed, because an idle GPU runs at a fraction of its maximum clock.

## Limitations

- Two test sequences are a small sample; differences of about a point of mAP are not meaningful.
- The pretrained weights come from COCO, which contains many street scenes, but not MOT17.
- ByteTrack uses motion only. After a long occlusion, a person usually receives a new id, so the number
  of unique tracks overestimates the number of people.
- INT8 speed-ups on the CPU depend on its instruction set. The laptop's i5-11400H supports AVX-512 VNNI;
  the Kaggle server CPU gains
  much less and loses more accuracy with ONNX INT8.

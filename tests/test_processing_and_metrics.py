import numpy as np
import pytest

from edge_surveillance.detection.metrics import box_iou, detection_metrics, match
from edge_surveillance.inference.processing import Letterbox, postprocess, preprocess
from edge_surveillance.tracking.metrics import MotAccumulator


@pytest.mark.parametrize("shape", [(1080, 1920), (480, 640), (900, 300)])
def test_letterbox_round_trip(shape):
    image = np.zeros((*shape, 3), np.uint8)
    tensor, box = preprocess(image, 640)
    assert tensor.shape == (1, 3, 640, 640) and tensor.dtype == np.float32
    x1, y1, x2, y2 = target = (30.0, 40.0, 130.0, 240.0)
    sx1, sx2 = (x * box.scale + box.left for x in (x1, x2))
    sy1, sy2 = (y * box.scale + box.top for y in (y1, y2))
    raw = np.array([(sx1 + sx2) / 2, (sy1 + sy2) / 2, sx2 - sx1, sy2 - sy1, 0.9])
    found = postprocess(raw.reshape(1, 5, 1), box, 0.1, 0.7)
    np.testing.assert_allclose(found.xyxy[0], target, atol=0.01)


def test_preprocess_is_rgb():
    image = np.zeros((64, 64, 3), np.uint8)
    image[..., 0] = 255  # blue in OpenCV order
    tensor, _ = preprocess(image, 64)
    assert tensor[0, 2].min() == 1 and tensor[0, :2].max() == 0


def test_postprocess_nms_threshold_and_empty():
    box = Letterbox(1.0, 0, 0, (100, 100))
    raw = np.array([[50, 50, 20, 20, 0.9], [51, 50, 20, 20, 0.8], [20, 20, 10, 10, 0.05]]).T[None]
    assert len(postprocess(raw, box, 0.1, 0.5)) == 1
    empty = postprocess(raw, box, 0.95, 0.5)
    assert len(empty) == 0 and empty.xyxy.shape == (0, 4)


def test_iou_and_matching():
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 5]])
    np.testing.assert_allclose(box_iou(boxes, boxes[:1])[:, 0], [1, 0.5], atol=1e-6)
    correct = match(box_iou(boxes, boxes[:1]))  # two predictions compete for one target
    assert correct[0].all() and not correct[1].any()


def test_confident_detection_keeps_its_target():
    target = np.array([[0, 0, 10, 10]], float)
    confident, duplicate = [0, 0, 10, 8], [0, 0, 10, 10]  # the duplicate has the better IoU
    boxes = np.array([duplicate, confident], float)
    result = detection_metrics([(boxes, np.array([0.2, 0.9]))], [target])
    assert result["map50"] > 0.99


def test_metrics_agree_with_ultralytics_validator():
    from ultralytics.utils.metrics import _match_iou

    from edge_surveillance.detection.metrics import IOU_THRESHOLDS

    rng = np.random.default_rng(0)
    for _ in range(20):
        corner = rng.uniform(0, 50, (30, 2))
        targets = np.hstack([corner, corner + rng.uniform(10, 40, (30, 2))])
        predictions = np.repeat(targets, 2, axis=0) + rng.normal(0, 3, (60, 4))
        iou = box_iou(predictions, targets)
        np.testing.assert_array_equal(match(iou), _match_iou(iou.T, IOU_THRESHOLDS))


def test_detection_metrics_extremes():
    target = np.array([[0, 0, 10, 10], [20, 20, 40, 40]], float)
    perfect = detection_metrics([(target, np.array([0.9, 0.8]))], [target])
    assert perfect["map50"] > 0.99 and perfect["map50_95"] > 0.99
    nothing = detection_metrics([(np.zeros((0, 4)), np.zeros(0))], [target])
    assert nothing["map50"] == 0


BOX_A, BOX_B = [0, 0, 10, 20], [50, 0, 60, 20]


def test_perfect_tracking():
    scores = MotAccumulator()
    for _ in range(5):
        scores.update([1, 2], [BOX_A, BOX_B], [7, 8], [BOX_A, BOX_B])
    result = scores.summary()
    assert result["mota"] == result["idf1"] == 1 and result["id_switches"] == 0


def test_identity_switch():
    scores = MotAccumulator()
    for pred_id in (7, 7, 9, 9):
        scores.update([1], [BOX_A], [pred_id], [BOX_A])
    result = scores.summary()
    assert result["id_switches"] == 1
    assert result["mota"] == pytest.approx(0.75)  # 1 - 1 switch / 4 boxes
    assert result["idf1"] == pytest.approx(0.5)


def test_misses_false_positives_and_ignored_people():
    scores = MotAccumulator()
    scores.update([1], [BOX_A], [5], [BOX_B])  # one miss and one false positive
    assert scores.summary()["mota"] == -1
    scores = MotAccumulator()
    scores.update([1], [BOX_A], [4, 5], [BOX_A, BOX_B], ignored_boxes=[BOX_B])
    assert scores.summary()["mota"] == 1
    scores.update([], np.zeros((0, 4)), [], np.zeros((0, 4)))  # empty frame

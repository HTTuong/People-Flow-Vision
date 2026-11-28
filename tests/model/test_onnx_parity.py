"""The ONNX export gives the same people as the PyTorch model (SHOULD 7: parity test).

An export can go wrong quietly: a different resize, a missing normalisation, an operator that
behaves differently. The speed table only means something if both formats see the same boxes.

Both get a square image. With a non-square frame they do not see the same input: Ultralytics
gives a PyTorch model the smallest padded rectangle (320 x 256 for a tall photo at 320), while
an ONNX model with a fixed input shape always gets the full square. The boxes then differ by
more than export error (IoU 0.92 on bus.jpg at 320; docs/journal/08-speed.md). That difference
is real and matters on a device, so it has its own test below; it is not hidden by a tolerance.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.conftest import ultralytics_asset
from tests.model.test_smoke import iou

pytestmark = [pytest.mark.model, pytest.mark.slow]


def square_bus() -> np.ndarray:
    """bus.jpg (810 x 1080) padded with grey to 1080 x 1080, so no padding choice differs."""
    import cv2

    image = cv2.imread(str(ultralytics_asset("bus.jpg")))
    height, width = image.shape[:2]
    side = max(height, width)
    square = np.full((side, side, 3), 114, np.uint8)
    square[:height, :width] = image
    return square


@pytest.mark.parametrize("imgsz", [320, 640])
def test_onnx_and_pytorch_find_the_same_people(weights: Path, tmp_path: Path, imgsz: int) -> None:
    from ultralytics import YOLO

    from src.benchmark import export_onnx

    onnx_path = export_onnx(weights, imgsz, tmp_path)
    image = square_bus()
    settings = {"imgsz": imgsz, "conf": 0.25, "classes": [0], "device": "cpu", "verbose": False}
    torch_result = YOLO(str(weights)).predict(image, **settings)[0]
    onnx_result = YOLO(str(onnx_path), task="detect").predict(image, **settings)[0]

    torch_boxes, onnx_boxes = torch_result.boxes.xyxy.tolist(), onnx_result.boxes.xyxy.tolist()
    torch_scores, onnx_scores = torch_result.boxes.conf.tolist(), onnx_result.boxes.conf.tolist()
    assert len(onnx_boxes) == len(torch_boxes) > 0
    for box, score in zip(torch_boxes, torch_scores, strict=True):
        best = max(range(len(onnx_boxes)), key=lambda i: iou(box, onnx_boxes[i]))
        assert iou(box, onnx_boxes[best]) >= 0.98
        assert onnx_scores[best] == pytest.approx(score, abs=0.01)


def test_on_a_tall_frame_the_fixed_onnx_input_changes_the_boxes(
    weights: Path, tmp_path: Path
) -> None:
    """Records a deployment fact: a fixed square ONNX input is not the same as rectangle padding.

    At 320 the PyTorch model sees 320 x 256 (rectangle) and the ONNX model 320 x 320 (square
    with more grey). Here one box moves enough to drop to IoU < 0.98 against the PyTorch box.
    If a later version makes them equal, this test fails and the docs should be updated.
    """
    from ultralytics import YOLO

    from src.benchmark import export_onnx

    onnx_path = export_onnx(weights, 320, tmp_path)
    image = str(ultralytics_asset("bus.jpg"))
    settings = {"imgsz": 320, "conf": 0.25, "classes": [0], "device": "cpu", "verbose": False}
    torch_result = YOLO(str(weights)).predict(image, **settings)[0]
    onnx_result = YOLO(str(onnx_path), task="detect").predict(image, **settings)[0]
    assert tuple(torch_result.boxes.orig_shape) == tuple(onnx_result.boxes.orig_shape)
    torch_boxes, onnx_boxes = torch_result.boxes.xyxy.tolist(), onnx_result.boxes.xyxy.tolist()
    worst = min(max(iou(b, o) for o in onnx_boxes) for b in torch_boxes)
    assert worst < 0.98

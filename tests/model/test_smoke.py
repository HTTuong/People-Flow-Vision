"""Model smoke and regression tests. They say "the model and the pipeline still behave as
before", never "the model is good": one sample image and one made-up clip are no quality metric
(docs/concepts.md, ML testing). Quality is measured on the held-out MOT17 sequences."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import ROOT, ultralytics_asset

pytestmark = pytest.mark.model

GOLDEN = json.loads((ROOT / "tests" / "fixtures" / "golden_yolo26n_bus.json").read_text())


def iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


@pytest.fixture(scope="module")
def model(weights: Path):  # noqa: ANN201
    from ultralytics import YOLO

    return YOLO(str(weights))


def test_the_model_loads_as_a_detector_with_person_as_class_0(model) -> None:  # noqa: ANN001
    assert model.task == "detect"
    assert model.names[0] == "person"


def test_the_output_has_the_expected_shapes(model) -> None:  # noqa: ANN001
    result = model.predict(str(ultralytics_asset("bus.jpg")), imgsz=640, conf=0.25, classes=[0],
                           device="cpu", verbose=False)[0]  # fmt: skip
    n = len(result.boxes)
    assert result.boxes.xyxy.shape == (n, 4)
    assert result.boxes.conf.shape == (n,)
    assert set(result.boxes.cls.int().tolist()) <= {0}
    height, width = result.orig_shape
    xyxy = result.boxes.xyxy.numpy()
    assert (xyxy[:, 0] >= 0).all()
    assert (xyxy[:, 2] <= width).all()
    assert (xyxy[:, 1] >= 0).all()
    assert (xyxy[:, 3] <= height).all()
    assert (xyxy[:, 2] > xyxy[:, 0]).all()
    assert (xyxy[:, 3] > xyxy[:, 1]).all()


def test_the_detections_match_the_golden_output(model) -> None:  # noqa: ANN001
    """Same boxes and scores as the recorded run, within a tolerance.

    Tolerance, not equality: another CPU, BLAS library or torch build changes the last digits
    (docs/concepts.md, flaky ML tests). A box must overlap its golden box by IoU 0.95 or more and
    its score must be within 0.02; the number of boxes must be the same. A change bigger than
    that means the weights, the preprocessing or a library changed, and someone should look.
    """
    image = str(ultralytics_asset("bus.jpg"))
    result = model.predict(image, imgsz=GOLDEN["imgsz"], conf=GOLDEN["conf"], classes=[0],
                           device="cpu", verbose=False)[0]  # fmt: skip
    boxes, scores = result.boxes.xyxy.tolist(), result.boxes.conf.tolist()
    assert len(boxes) == len(GOLDEN["boxes"])
    order = sorted(range(len(boxes)), key=lambda i: -scores[i])
    for i, (golden_box, golden_score) in zip(
        order, zip(GOLDEN["boxes"], GOLDEN["scores"], strict=True), strict=True
    ):
        assert iou(boxes[i], golden_box) >= 0.95
        assert scores[i] == pytest.approx(golden_score, abs=0.02)


def test_an_empty_scene_gives_no_person(model) -> None:  # noqa: ANN001
    blank = np.full((480, 640, 3), 110, np.uint8)
    result = model.predict(blank, imgsz=640, conf=0.25, classes=[0], device="cpu", verbose=False)[0]
    assert len(result.boxes) == 0


def test_the_same_input_twice_gives_the_same_output(model) -> None:  # noqa: ANN001
    image = str(ultralytics_asset("bus.jpg"))
    first = model.predict(image, imgsz=640, conf=0.25, classes=[0], device="cpu", verbose=False)[0]
    again = model.predict(image, imgsz=640, conf=0.25, classes=[0], device="cpu", verbose=False)[0]
    assert np.allclose(first.boxes.xyxy.numpy(), again.boxes.xyxy.numpy())


@pytest.mark.slow
def test_one_person_walking_down_across_the_line_is_counted_in(walk_video: Path) -> None:
    from src.count_video import count
    from src.counting.config import load_line_config

    result = count(walk_video, load_line_config("config/line.yaml"))
    assert result["counts"] == {"in": 1, "out": 0, "net": 1}
    assert result["frames"] == 50


@pytest.mark.slow
def test_the_blurred_demo_video_is_written_with_every_frame(
    walk_video: Path, tmp_path: Path
) -> None:
    import cv2

    from src.count_video import count
    from src.counting.config import load_line_config

    demo = tmp_path / "demo.mp4"
    count(walk_video, load_line_config("config/line.yaml"), blur=True, save_video=demo)
    capture = cv2.VideoCapture(str(demo))
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 50
    capture.release()


@pytest.mark.slow
def test_evaluate_runs_end_to_end_on_the_fake_dataset(tmp_path: Path, weights: Path) -> None:
    from src.config import DataConfig, load_yaml
    from src.data.convert import convert
    from src.evaluate import evaluate
    from tests.data.conftest import SEQUENCES, build_fake_mot17

    build_fake_mot17(tmp_path / "raw")
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for name, (*_rest, split) in SEQUENCES.items():
        splits[split].append(name)
    config = DataConfig.from_dict({
        "raw_dir": str(tmp_path / "raw"), "out_dir": str(tmp_path / "yolo"),
        "detector_copy": "FRCNN", "person_classes": [1, 2, 7], "min_visibility": 0.25,
        "min_box_px": 2, "splits": splits,
    })  # fmt: skip
    convert(config)
    metrics = evaluate(weights, tmp_path / "yolo" / "dataset.yaml", "test",
                       load_yaml(ROOT / "config" / "eval.yaml"), tmp_path / "out")  # fmt: skip
    # Grey frames: nobody is detected, so the count error is the number of people in the labels.
    assert metrics["counting"]["all"]["mae"] == pytest.approx(metrics["counting"]["all"]["mean_gt"])
    assert {p.name for p in (tmp_path / "out").iterdir()} == {
        "metrics.json",
        "per_frame.csv",
        "eval_config.yaml",
    }


@pytest.mark.slow
def test_evaluate_finds_labels_of_symlinked_images(tmp_path: Path, weights: Path) -> None:
    """The converters link images; mAP must come from the labels next to the link, not 0.

    Regression: the image list once held resolved paths, which point into the raw folder where
    there are no labels; the validator then found none and reported mAP 0 without failing.
    """
    import os
    import shutil

    from ultralytics import YOLO

    from src.config import load_yaml
    from src.evaluate import detection_metrics

    raw = tmp_path / "raw"
    raw.mkdir()
    shutil.copy(ultralytics_asset("bus.jpg"), raw / "bus.jpg")
    (tmp_path / "ds/images/test").mkdir(parents=True)
    (tmp_path / "ds/labels/test").mkdir(parents=True)
    os.symlink(raw / "bus.jpg", tmp_path / "ds/images/test/bus.jpg")
    model = YOLO(str(weights))
    result = model.predict(str(raw / "bus.jpg"), classes=[0], verbose=False)[0]
    (tmp_path / "ds/labels/test/bus.txt").write_text(
        "".join(
            f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for x, y, w, h in result.boxes.xywhn.tolist()
        )
    )
    metrics = detection_metrics(model, [tmp_path / "ds/images/test/bus.jpg"],
                                load_yaml(ROOT / "config" / "eval.yaml"))  # fmt: skip
    assert metrics["map50"] > 0.9


@pytest.mark.slow
def test_training_writes_best_pt_where_the_config_says(
    tmp_path: Path, weights: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: a relative `project` went to Ultralytics' runs/detect/<project> instead.

    On the first Colab run the MOT17 model trained for 30 epochs, then every later step looked
    for results/train/yolo26n_mot17/weights/best.pt and found nothing.
    """
    from src.config import load_yaml
    from src.data.convert_overhead import convert
    from src.train import train
    from tests.data.test_overhead import SPLITS, fake_overhead

    monkeypatch.chdir(tmp_path)
    convert(fake_overhead(tmp_path / "raw"), tmp_path / "yolo", SPLITS)
    config = load_yaml(ROOT / "config" / "train_yolo26n.yaml") | {
        "model": str(weights), "data": str(tmp_path / "yolo" / "dataset.yaml"), "epochs": 1,
        "imgsz": 64, "batch": 2, "workers": 0, "plots": False, "device": "cpu",
        "project": "results/train", "name": "tiny",
    }  # fmt: skip
    run_dir = train(config)
    assert run_dir == tmp_path / "results" / "train" / "tiny"
    assert (run_dir / "weights" / "best.pt").exists()

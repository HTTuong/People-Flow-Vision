"""Overhead fisheye data (CEPDOF / WEPDTOF format) to YOLO: rotated boxes and the split by video."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from src.data.checks import check_dataset
from src.data.convert_overhead import (
    RotatedBox,
    combined_yaml,
    convert,
    find_videos,
    to_yolo_line,
    upright_envelope,
)

# ---- rotated box to upright box ------------------------------------------------------------


def test_an_upright_box_stays_the_same() -> None:
    assert upright_envelope(RotatedBox(100, 200, 40, 80, 0)) == pytest.approx((80, 160, 120, 240))


@pytest.mark.parametrize("angle", [90, -90])
def test_a_box_turned_a_quarter_swaps_width_and_height(angle: float) -> None:
    assert upright_envelope(RotatedBox(100, 200, 40, 80, angle)) == pytest.approx(
        (60, 180, 140, 220)
    )


def test_a_box_at_45_degrees_grows_on_both_sides() -> None:
    x1, y1, x2, y2 = upright_envelope(RotatedBox(0, 0, 40, 80, 45))
    side = (40 + 80) / math.sqrt(2)
    assert (x2 - x1, y2 - y1) == pytest.approx((side, side))


@pytest.mark.parametrize("angle", [10, 30, 60, 89])
def test_the_envelope_holds_every_corner_of_the_turned_box(angle: float) -> None:
    box = RotatedBox(300, 300, 30, 90, angle)
    x1, y1, x2, y2 = upright_envelope(box)
    t = math.radians(angle)
    for dx, dy in ((-15, -45), (15, -45), (15, 45), (-15, 45)):
        # clockwise in image coordinates (y down)
        px = box.cx + dx * math.cos(t) - dy * math.sin(t)
        py = box.cy + dx * math.sin(t) + dy * math.cos(t)
        assert x1 - 1e-6 <= px <= x2 + 1e-6
        assert y1 - 1e-6 <= py <= y2 + 1e-6


def test_the_envelope_is_clipped_and_normalised() -> None:
    line = to_yolo_line((-10, -10, 30, 50), 100, 100)
    assert line == "0 0.150000 0.250000 0.300000 0.500000"


def test_an_envelope_outside_the_image_is_dropped() -> None:
    assert to_yolo_line((120, 10, 150, 40), 100, 100) is None


# ---- a fake dataset in the real layout -----------------------------------------------------


VIDEOS = {"Lunch1": 6, "Lunch2": 4, "High_activity": 4}


def fake_overhead(root: Path) -> Path:
    from PIL import Image

    (root / "annotations").mkdir(parents=True)
    for video, frames in VIDEOS.items():
        (root / video).mkdir()
        images, annotations = [], []
        for n in range(frames):
            name = f"{video}_{n + 1:06d}.jpg"
            Image.new("RGB", (200, 200)).save(root / video / name)
            images.append({"id": n, "file_name": name, "width": 200, "height": 200})
            annotations.append({"id": n * 2, "image_id": n, "bbox": [100, 100, 20, 60, 30],
                                "person_id": 1, "category_id": 1})  # fmt: skip
            annotations.append({"id": n * 2 + 1, "image_id": n, "bbox": [500, 100, 20, 60, 0],
                                "person_id": 2, "category_id": 1})  # outside the image  # fmt: skip
        (root / "annotations" / f"{video}.json").write_text(json.dumps({
            "images": images, "annotations": annotations,
            "categories": [{"id": 1, "name": "person"}],
        }))  # fmt: skip
    return root


SPLITS = {"train": ["Lunch1"], "val": ["Lunch2"], "test": ["High_activity"]}


def test_videos_are_found_by_their_annotation_files(tmp_path: Path) -> None:
    assert sorted(find_videos(fake_overhead(tmp_path / "CEPDOF"))) == sorted(VIDEOS)


def test_a_converted_fake_dataset_passes_the_dataset_checks(tmp_path: Path) -> None:
    root = fake_overhead(tmp_path / "CEPDOF")
    summary = convert(root, tmp_path / "out", SPLITS)
    assert check_dataset(tmp_path / "out") == []
    assert summary["videos"]["Lunch1"] == {
        "split": "train", "boxes": 12, "images": 6, "kept_boxes": 6, "dropped_too_small": 6,
    }  # fmt: skip


def test_stride_keeps_every_nth_frame(tmp_path: Path) -> None:
    root = fake_overhead(tmp_path / "CEPDOF")
    convert(root, tmp_path / "out", SPLITS, stride=2)
    names = sorted(p.name for p in (tmp_path / "out" / "images" / "train").iterdir())
    assert names == ["Lunch1_000000.jpg", "Lunch1_000002.jpg", "Lunch1_000004.jpg"]


def test_the_video_name_is_the_sequence_even_with_an_underscore(tmp_path: Path) -> None:
    root = fake_overhead(tmp_path / "CEPDOF")
    convert(root, tmp_path / "out", SPLITS)
    # check_dataset groups by sequence: High_activity must be one sequence, not "High".
    assert check_dataset(tmp_path / "out") == []
    assert all(
        p.name.startswith("High_activity_") for p in (tmp_path / "out/images/test").iterdir()
    )


@pytest.mark.parametrize(
    ("splits", "message"),
    [
        ({"train": ["Lunch1"], "val": ["Nope"], "test": ["Lunch2"]}, "unknown videos"),
        ({"train": ["Lunch1"], "val": ["Lunch1"], "test": ["Lunch2"]}, "more than one split"),
    ],
)
def test_wrong_splits_are_refused(tmp_path: Path, splits: dict, message: str) -> None:
    root = fake_overhead(tmp_path / "CEPDOF")
    with pytest.raises(SystemExit, match=message):
        convert(root, tmp_path / "out", splits)


def test_the_combined_yaml_lists_both_datasets(tmp_path: Path) -> None:
    text = combined_yaml(tmp_path / "mot", tmp_path / "over", tmp_path / "c.yaml").read_text()
    assert text.count("images/train") == 2
    assert text.count("images/val") == 2


# ---- ground-truth crossings from person_id -------------------------------------------------


def walking_video(root: Path, steps: list[int]) -> Path:
    """One person walking down through the middle line (y = 100 of 200), one y per frame."""
    from PIL import Image

    (root / "annotations").mkdir(parents=True)
    (root / "Walk").mkdir()
    images, annotations = [], []
    for n, y in enumerate(steps):
        name = f"{n:04d}.jpg"
        Image.new("RGB", (200, 200)).save(root / "Walk" / name)
        images.append({"id": 10 + n, "file_name": name, "width": 200, "height": 200})
        annotations.append({"id": n, "image_id": 10 + n, "bbox": [100, y, 10, 30, 45],
                            "person_id": 7, "category_id": 1})  # fmt: skip
    (root / "annotations" / "Walk.json").write_text(json.dumps({
        "images": images, "annotations": annotations, "categories": []}))  # fmt: skip
    return root


def line_config():
    from src.counting.config import load_line_config

    return load_line_config(Path("config/lines/overhead.yaml"))


def test_a_person_walking_down_through_the_line_is_one_crossing(tmp_path: Path) -> None:
    from src.counting.overhead_crossings import frames_of, gt_crossings

    root = walking_video(tmp_path / "CEPDOF", [40, 60, 80, 100, 120, 140, 160])
    result = gt_crossings(frames_of(root, "Walk"), line_config())
    assert result["frames"] == 7
    assert result["counts"]["in"] + result["counts"]["out"] == 1
    assert result["crossings"][0]["track_id"] == 7


def test_walking_down_and_back_up_is_one_in_and_one_out(tmp_path: Path) -> None:
    from src.counting.overhead_crossings import frames_of, gt_crossings

    root = walking_video(tmp_path / "CEPDOF", [40, 80, 120, 160, 120, 80, 40])
    counts = gt_crossings(frames_of(root, "Walk"), line_config())["counts"]
    assert (counts["in"], counts["out"]) == (1, 1)


def test_stride_and_linked_frames_keep_the_same_numbering(tmp_path: Path) -> None:
    from src.counting.overhead_crossings import frames_of, link_frames

    root = walking_video(tmp_path / "CEPDOF", [40, 60, 80, 100, 120, 140, 160])
    frames = frames_of(root, "Walk", stride=3)
    folder = link_frames(frames, tmp_path / "work" / "Walk")
    assert [p.name for p in sorted(folder.iterdir())] == ["000000.jpg", "000001.jpg", "000002.jpg"]
    assert (folder / "000001.jpg").resolve() == (root / "Walk" / "0003.jpg").resolve()


def test_image_size_comes_from_the_image_when_the_annotation_has_none(tmp_path: Path) -> None:
    from PIL import Image

    from src.data.convert_overhead import image_size

    Image.new("RGB", (320, 240)).save(tmp_path / "a.jpg")
    assert image_size({"file_name": "a.jpg"}, tmp_path / "a.jpg") == (320, 240)
    assert image_size({"width": 10, "height": 20}, tmp_path / "a.jpg") == (10, 20)


def test_files_a_mac_adds_to_a_zip_are_not_videos(tmp_path: Path) -> None:
    root = fake_overhead(tmp_path / "WEPDTOF")
    (root / "annotations" / "._Lunch1.json").write_bytes(b"\x00\x05\x16\x07 not json")
    (tmp_path / "__MACOSX" / "WEPDTOF" / "annotations").mkdir(parents=True)
    (tmp_path / "__MACOSX" / "WEPDTOF" / "annotations" / "._Lunch2.json").write_bytes(b"\x00")
    (tmp_path / "__MACOSX" / "WEPDTOF" / "Lunch1").mkdir()
    assert sorted(find_videos(tmp_path)) == sorted(VIDEOS)
    convert(tmp_path, tmp_path / "out", SPLITS)
    assert check_dataset(tmp_path / "out") == []

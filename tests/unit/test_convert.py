"""MOT17 to YOLO conversion (src/data/convert.py) and which zip entries are unpacked."""

from __future__ import annotations

import pytest

from src.data.convert import GtBox, image_name, keep_box, parse_gt_line, to_yolo
from src.data.download import wanted

PERSON = (1, 2, 7)


def box(**changes: float) -> GtBox:
    values = dict(frame=1, track_id=1, left=101, top=201, width=50, height=100, flag=1,
                  class_id=1, visibility=1.0)  # fmt: skip
    values.update(changes)
    return GtBox(**values)  # type: ignore[arg-type]


# ---- parsing -------------------------------------------------------------------------------


def test_a_gt_line_is_parsed() -> None:
    parsed = parse_gt_line("12,3,794.2,47.5,71.2,174.8,1,1,0.8")
    assert parsed == GtBox(12, 3, 794.2, 47.5, 71.2, 174.8, 1, 1, 0.8)


def test_a_short_line_is_refused() -> None:
    with pytest.raises(ValueError, match="9 values"):
        parse_gt_line("1,2,3,4")


# ---- the visibility and class rule ---------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "kept"),
    [
        ({}, True),
        ({"class_id": 2}, True),  # person on a vehicle
        ({"class_id": 7}, True),  # static person
        ({"class_id": 3}, False),  # car
        ({"class_id": 8}, False),  # distractor (a reflection, a mannequin)
        ({"class_id": 12}, False),  # occluder
        ({"visibility": 0.25}, True),  # the threshold itself is kept
        ({"visibility": 0.2499}, False),
        ({"visibility": 0.0}, False),
        ({"flag": 0}, True),  # the flag is not used: static persons all have flag 0
    ],
)
def test_the_filter_rule(changes: dict, kept: bool) -> None:
    assert keep_box(box(**changes), PERSON, 0.25) is kept


# ---- box math ------------------------------------------------------------------------------


def test_a_box_inside_the_image_is_normalised() -> None:
    # MOT is 1-based: left 101 means the first pixel column is x = 100.
    yolo = to_yolo(box(left=101, top=201, width=50, height=100), 1000, 500, 2)
    assert yolo is not None
    assert (yolo.cx, yolo.cy, yolo.w, yolo.h) == pytest.approx((0.125, 0.5, 0.05, 0.2))


def test_a_box_over_the_left_and_top_edges_is_clipped() -> None:
    yolo = to_yolo(box(left=-19, top=-49, width=50, height=100), 1000, 500, 2)
    assert yolo is not None  # visible part: x 0..30, y 0..50
    assert (yolo.cx, yolo.cy, yolo.w, yolo.h) == pytest.approx((0.015, 0.05, 0.03, 0.1))


def test_a_box_over_the_right_and_bottom_edges_is_clipped() -> None:
    yolo = to_yolo(box(left=981, top=451, width=50, height=100), 1000, 500, 2)
    assert yolo is not None  # visible part: x 980..1000, y 450..500
    assert yolo.cx + yolo.w / 2 == pytest.approx(1.0)
    assert yolo.cy + yolo.h / 2 == pytest.approx(1.0)


@pytest.mark.parametrize(
    "changes",
    [
        {"left": 2000},  # entirely outside on the right
        {"left": -100, "width": 50},  # entirely outside on the left
        {"width": 1.5},  # thinner than 2 px
        {"left": 999.5, "width": 50},  # only half a pixel left inside the image
        {"width": 0, "height": 0},
    ],
)
def test_a_box_with_too_little_inside_the_image_is_dropped(changes: dict) -> None:
    assert to_yolo(box(**changes), 1000, 500, 2) is None


def test_the_full_image_is_the_largest_possible_box() -> None:
    yolo = to_yolo(box(left=1, top=1, width=1000, height=500), 1000, 500, 2)
    assert yolo is not None
    assert (yolo.cx, yolo.cy, yolo.w, yolo.h) == pytest.approx((0.5, 0.5, 1.0, 1.0))


def test_a_label_line_has_class_0_and_six_decimals() -> None:
    yolo = to_yolo(box(), 1000, 500, 2)
    assert yolo is not None
    assert yolo.line() == "0 0.125000 0.500000 0.050000 0.200000"


def test_image_names_carry_the_sequence_so_one_folder_can_hold_several() -> None:
    assert image_name("MOT17-09", 7, ".jpg") == "MOT17-09_000007.jpg"


# ---- what is unpacked from the zip ---------------------------------------------------------


@pytest.mark.parametrize(
    ("member", "kept"),
    [
        ("MOT17/train/MOT17-09-FRCNN/seqinfo.ini", True),
        ("MOT17/train/MOT17-09-FRCNN/gt/gt.txt", True),
        ("MOT17/train/MOT17-09-FRCNN/img1/000001.jpg", True),
        ("MOT17/train/MOT17-09-FRCNN/det/det.txt", False),  # public detections: not used
        ("MOT17/train/MOT17-09-DPM/img1/000001.jpg", False),  # the same images again
        ("MOT17/train/MOT17-09-SDP/gt/gt.txt", False),
        ("MOT17/test/MOT17-01-FRCNN/img1/000001.jpg", False),  # no public ground truth
        ("MOT17/train/", False),
        ("MOT17/train/MOT17-09-FRCNN/img1/sub/x.jpg", False),
    ],
)
def test_only_the_frcnn_copy_of_the_training_sequences_is_unpacked(member: str, kept: bool) -> None:
    assert wanted(member) is kept

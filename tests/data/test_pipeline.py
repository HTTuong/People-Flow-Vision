"""The data pipeline end to end on a small fake MOT17, and the dataset checks themselves."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from src.config import DataConfig
from src.data.checks import check_dataset, check_label_file, sequence_of
from src.data.convert import convert
from tests.data.conftest import SEQUENCES


@pytest.fixture
def converted(fake_config: DataConfig) -> Path:
    convert(fake_config)
    return fake_config.out_dir


def test_the_converted_fake_dataset_passes_every_check(
    converted: Path, fake_config: DataConfig
) -> None:
    assert check_dataset(converted, fake_config) == []


def test_every_frame_becomes_one_image_and_one_label_file(converted: Path) -> None:
    for name, (_w, _h, frames, split) in SEQUENCES.items():
        images = sorted((converted / "images" / split).glob(f"{name}_*.jpg"))
        labels = sorted((converted / "labels" / split).glob(f"{name}_*.txt"))
        assert len(images) == len(labels) == frames


def test_the_rule_keeps_people_only_and_drops_hidden_or_outside_boxes(converted: Path) -> None:
    label = (converted / "labels" / "test" / "MOT17-04_000001.txt").read_text().splitlines()
    assert len(label) == 2  # pedestrian and static person; the hidden one and the car are gone
    frame2 = (converted / "labels" / "test" / "MOT17-04_000002.txt").read_text().splitlines()
    assert len(frame2) == 1  # clipped box kept, box outside the image dropped
    assert float(frame2[0].split()[1]) - float(frame2[0].split()[3]) / 2 == pytest.approx(
        0, abs=1e-6
    )


def test_a_frame_without_people_still_gets_an_empty_label_file(converted: Path) -> None:
    # Frames 4 and 5 have no boxes at all: "nobody here" must be a label too, or the
    # detector is never told that an empty scene is empty.
    assert (converted / "labels" / "test" / "MOT17-04_000005.txt").read_text() == ""


def test_the_summary_records_why_boxes_were_dropped(converted: Path) -> None:
    summary = json.loads((converted / "conversion_summary.json").read_text())
    stats = summary["sequences"]["MOT17-04"]
    assert stats["gt_boxes"] == 7
    assert stats["kept_boxes"] == 4
    assert stats["dropped_low_visibility"] == 1
    assert stats["dropped_not_person"] == 1
    assert stats["dropped_too_small"] == 1
    assert summary["rule"]["min_visibility"] == 0.25


def test_the_dataset_yaml_names_one_class(converted: Path) -> None:
    text = (converted / "dataset.yaml").read_text()
    assert "0: person" in text
    assert "test: images/test" in text


def test_converting_twice_gives_the_same_labels(fake_config: DataConfig) -> None:
    convert(fake_config)
    first = {p.name: p.read_text() for p in fake_config.out_dir.rglob("*.txt")}
    convert(fake_config)
    assert {p.name: p.read_text() for p in fake_config.out_dir.rglob("*.txt")} == first


# ---- the checks catch what they should -----------------------------------------------------


def test_an_image_in_two_splits_is_caught(converted: Path) -> None:
    source = converted / "images" / "test" / "MOT17-04_000001.jpg"
    shutil.copy(source, converted / "images" / "train" / source.name)
    shutil.copy(
        converted / "labels" / "test" / "MOT17-04_000001.txt", converted / "labels" / "train"
    )
    problems = check_dataset(converted)
    assert any("in both 'train' and 'test'" in p for p in problems)


def test_one_sequence_split_across_two_splits_is_caught(converted: Path) -> None:
    # Moving one frame is enough: frame 2 of a video is nearly frame 1, so the test would
    # contain the training data (docs/decisions.md D-02).
    for kind, ext in (("images", ".jpg"), ("labels", ".txt")):
        (converted / kind / "test" / f"MOT17-04_000003{ext}").rename(
            converted / kind / "val" / f"MOT17-04_000003{ext}"
        )
    assert any("sequence MOT17-04 is in both" in p for p in check_dataset(converted))


def test_a_sequence_in_the_wrong_split_is_caught(converted: Path, fake_config: DataConfig) -> None:
    for kind in ("images", "labels"):
        for path in (converted / kind / "test").glob("MOT17-04_*"):
            path.rename(converted / kind / "train" / path.name)
    problems = check_dataset(converted, fake_config)
    assert "sequence MOT17-04 should be in 'test', found train" in problems


def test_an_image_without_a_label_and_a_label_without_an_image_are_caught(converted: Path) -> None:
    (converted / "labels" / "val" / "MOT17-02_000001.txt").unlink()
    (converted / "labels" / "val" / "MOT17-02_000099.txt").write_text("")
    problems = check_dataset(converted)
    assert "val/MOT17-02_000001: image without a label file" in problems
    assert "val/MOT17-02_000099: label file without an image" in problems


def test_a_broken_image_link_is_caught(converted: Path, fake_config: DataConfig) -> None:
    (fake_config.raw_dir / "MOT17-02-FRCNN" / "img1" / "000002.jpg").unlink()
    assert "val/MOT17-02_000002.jpg: broken image link" in check_dataset(converted)


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("0 0.5 0.5 0.1", "expected 5 values"),
        ("0 0.5 0.5 0.1 abc", "not numbers"),
        ("1 0.5 0.5 0.1 0.1", "class 1"),
        ("0 1.2 0.5 0.1 0.1", "outside [0, 1]"),
        ("0 0.5 0.5 0 0.1", "degenerate"),
        ("0 0.5 0.5 0.1 -0.1", "degenerate"),
        ("0 0.98 0.5 0.1 0.1", "reaches outside the image"),
    ],
)
def test_a_bad_label_line_is_caught(tmp_path: Path, line: str, message: str) -> None:
    path = tmp_path / "x.txt"
    path.write_text(line + "\n")
    assert any(message in p for p in check_label_file(path))


def test_a_good_label_line_passes(tmp_path: Path) -> None:
    path = tmp_path / "x.txt"
    path.write_text("0 0.5 0.5 1.0 1.0\n0 0.05 0.05 0.1 0.1\n")
    assert check_label_file(path) == []


@pytest.mark.parametrize(
    ("name", "sequence"),
    [("MOT17-09_000001.jpg", "MOT17-09"), ("own_clip_1_000120.jpg", "own_clip_1")],
)
def test_the_sequence_is_read_from_the_file_name(name: str, sequence: str) -> None:
    assert sequence_of(name) == sequence

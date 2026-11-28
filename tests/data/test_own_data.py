"""Frame extraction and the Label Studio importer, on a made-up clip and a made-up export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.data.extract_frames import extract
from src.data.import_labels import import_labels, original_name


def make_clip(path: Path, frames: int = 25) -> Path:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 48))
    for i in range(frames):
        writer.write(np.full((48, 64, 3), i * 10 % 255, np.uint8))
    writer.release()
    return path


def test_every_nth_frame_is_written_with_its_index(tmp_path: Path) -> None:
    written = extract(make_clip(tmp_path / "clip1.mp4"), tmp_path / "frames", every=10)
    assert [p.name for p in written] == ["clip1_000000.jpg", "clip1_000010.jpg", "clip1_000020.jpg"]


def test_max_stops_early(tmp_path: Path) -> None:
    assert len(extract(make_clip(tmp_path / "c.mp4"), tmp_path / "f", every=1, max_frames=4)) == 4


def test_every_must_be_positive(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        extract(make_clip(tmp_path / "c.mp4"), tmp_path / "f", every=0)


@pytest.mark.parametrize(
    ("exported", "original"),
    [
        ("3f2a9c1e-clip1_000120", "clip1_000120"),
        ("clip1_000120", "clip1_000120"),
        ("notahex-clip1_000120", "notahex-clip1_000120"),
    ],  # fmt: skip
)
def test_the_label_studio_prefix_is_removed(exported: str, original: str) -> None:
    assert original_name(exported) == original


def fake_export(
    tmp_path: Path, clips: dict[str, int], classes: str = "person"
) -> tuple[Path, Path]:
    frames, export = tmp_path / "frames", tmp_path / "export"
    (export / "labels").mkdir(parents=True)
    (export / "classes.txt").write_text(classes + "\n")
    for clip, count in clips.items():
        (frames / clip).mkdir(parents=True)
        for n in range(count):
            stem = f"{clip}_{n * 10:06d}"
            from PIL import Image

            Image.new("RGB", (64, 48)).save(frames / clip / f"{stem}.jpg")
            (export / "labels" / f"a1b2c3d4-{stem}.txt").write_text("0 0.5 0.5 0.2 0.4\n")
    return export, frames


SPLITS = {"train": ["clip1"], "val": ["clip2"], "test": ["clip3"]}


def test_an_export_is_imported_split_by_clip(tmp_path: Path) -> None:
    export, frames = fake_export(tmp_path, {"clip1": 3, "clip2": 2, "clip3": 2})
    stats = import_labels(export, frames, tmp_path / "out", SPLITS)
    assert stats == {"images": 7, "boxes": 7, "skipped_clips": 0}
    assert len(list((tmp_path / "out" / "images" / "test").glob("clip3_*.jpg"))) == 2


def test_an_export_with_other_classes_is_refused(tmp_path: Path) -> None:
    export, frames = fake_export(tmp_path, {"clip1": 1, "clip2": 1, "clip3": 1}, "person\nbag")
    with pytest.raises(SystemExit, match="one class 'person'"):
        import_labels(export, frames, tmp_path / "out", SPLITS)


def test_a_clip_in_two_splits_is_refused(tmp_path: Path) -> None:
    export, frames = fake_export(tmp_path, {"clip1": 1, "clip2": 1})
    with pytest.raises(SystemExit, match="more than one split"):
        import_labels(export, frames, tmp_path / "out",
                      {"train": ["clip1"], "val": ["clip2"], "test": ["clip1"]})  # fmt: skip


def test_a_frame_the_labeller_skipped_is_caught(tmp_path: Path) -> None:
    export, frames = fake_export(tmp_path, {"clip1": 3, "clip2": 1, "clip3": 1})
    next(iter((export / "labels").glob("*clip1_000010.txt"))).unlink()
    with pytest.raises(SystemExit, match="clip1: 1 frames have no label"):
        import_labels(export, frames, tmp_path / "out", SPLITS)


def test_a_label_without_its_frame_is_caught(tmp_path: Path) -> None:
    export, frames = fake_export(tmp_path, {"clip1": 2, "clip2": 1, "clip3": 1})
    (frames / "clip1" / "clip1_000000.jpg").unlink()
    with pytest.raises(SystemExit, match="has no frame"):
        import_labels(export, frames, tmp_path / "out", SPLITS)


def test_a_bad_box_in_the_export_is_caught_by_the_dataset_checks(tmp_path: Path) -> None:
    export, frames = fake_export(tmp_path, {"clip1": 1, "clip2": 1, "clip3": 1})
    next(iter((export / "labels").glob("*clip2_*.txt"))).write_text("0 1.4 0.5 0.2 0.4\n")
    with pytest.raises(SystemExit, match="failed the checks"):
        import_labels(export, frames, tmp_path / "out", SPLITS)

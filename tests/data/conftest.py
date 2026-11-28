"""A tiny MOT17-shaped dataset built in a temp folder, so the data pipeline is tested without
downloading 5.5 GB. It has the same file layout and gt.txt columns as the real thing."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import DataConfig

SEQUENCES = {
    # name: (width, height, frames, split)
    "MOT17-02": (640, 360, 4, "val"),
    "MOT17-04": (640, 360, 5, "test"),
    "MOT17-05": (320, 240, 3, "train"),
    "MOT17-10": (640, 360, 3, "train"),
}

# frame, id, left, top, w, h, flag, class, visibility
GT_LINES = [
    "1,1,101,51,40,100,1,1,1.0",  # kept
    "1,2,301,61,40,100,0,7,0.9",  # static person, flag 0: kept
    "1,3,201,51,40,100,1,1,0.1",  # hidden: dropped by visibility
    "1,4,401,151,80,40,0,3,1.0",  # car: dropped
    "2,1,-19,51,40,100,1,1,0.8",  # half outside on the left: clipped
    "2,5,2001,51,40,100,1,1,1.0",  # outside the image: dropped
    "3,1,101,51,40,100,1,2,0.5",  # person on a vehicle: kept
]


def _jpeg(path: Path, width: int, height: int) -> None:
    import numpy as np
    from PIL import Image

    Image.fromarray(np.full((height, width, 3), 127, dtype=np.uint8)).save(path, quality=80)


def build_fake_mot17(raw_dir: Path) -> None:
    for name, (width, height, frames, _split) in SEQUENCES.items():
        folder = raw_dir / f"{name}-FRCNN"
        (folder / "img1").mkdir(parents=True)
        (folder / "gt").mkdir()
        (folder / "seqinfo.ini").write_text(
            "[Sequence]\n"
            f"name={name}-FRCNN\nimDir=img1\nframeRate=30\nseqLength={frames}\n"
            f"imWidth={width}\nimHeight={height}\nimExt=.jpg\n",
            encoding="utf-8",
        )
        (folder / "gt" / "gt.txt").write_text("\n".join(GT_LINES) + "\n", encoding="utf-8")
        for frame in range(1, frames + 1):
            _jpeg(folder / "img1" / f"{frame:06d}.jpg", width, height)


@pytest.fixture
def fake_config(tmp_path: Path) -> DataConfig:
    raw = tmp_path / "raw" / "MOT17" / "train"
    build_fake_mot17(raw)
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for name, (*_rest, split) in SEQUENCES.items():
        splits[split].append(name)
    return DataConfig.from_dict({
        "raw_dir": str(raw), "out_dir": str(tmp_path / "yolo"), "detector_copy": "FRCNN",
        "person_classes": [1, 2, 7], "min_visibility": 0.25, "min_box_px": 2,
        "splits": splits, "link_images": True,
    })  # fmt: skip

"""Shared fixtures. The model tests need YOLO26n weights; they are downloaded once to weights/."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)  # configs and weights paths in the code are relative to the repo root


@pytest.fixture(scope="session")
def weights() -> Path:
    path = ROOT / "weights" / "yolo26n.pt"
    if not path.exists():
        from ultralytics import YOLO

        path.parent.mkdir(exist_ok=True)
        cwd = os.getcwd()
        os.chdir(path.parent)
        try:
            YOLO("yolo26n.pt")  # Ultralytics downloads it into the current folder
        finally:
            os.chdir(cwd)
    return path


def ultralytics_asset(name: str) -> Path:
    """A sample image shipped inside the Ultralytics package. Used at test time, never committed."""
    import ultralytics

    return Path(ultralytics.__file__).parent / "assets" / name


@pytest.fixture(scope="session")
def walk_video(tmp_path_factory: pytest.TempPathFactory, weights: Path) -> Path:
    """A made-up clip: one person, cut from a sample image, walks down across the middle line.

    It is built at test time from the Ultralytics sample image and deleted afterwards. It is a
    smoke and regression check of the whole counting path, not a measure of quality.
    """
    import cv2

    bus = cv2.imread(str(ultralytics_asset("bus.jpg")))
    person = cv2.resize(bus[398:902, 49:240], (95, 252))
    path = tmp_path_factory.mktemp("video") / "walk.mp4"
    size, frames = 640, 50
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (size, size))
    for i in range(frames):
        frame = np.full((size, size, 3), 110, np.uint8)
        y = int(-260 + i * (size + 260) / (frames - 1))
        top, bottom = max(0, y), min(size, y + 252)
        if bottom > top:
            frame[top:bottom, 270:365] = person[top - y : bottom - y]
        writer.write(frame)
    writer.release()
    return path

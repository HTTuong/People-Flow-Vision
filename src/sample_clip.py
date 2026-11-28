"""A made-up sample clip: one person, cut from an Ultralytics sample image, walks down across
the middle of a grey frame. Used by the tests and the Docker image; no real video is committed.

    python -m src.sample_clip sample/walk.mp4

It is a smoke and regression check of the whole counting path, not a measure of quality.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


def ultralytics_asset(name: str) -> Path:
    """A sample image shipped inside the Ultralytics package."""
    import ultralytics

    return Path(ultralytics.__file__).parent / "assets" / name


def make_walk_clip(path: Path, frames: int = 50, size: int = 640, fps: int = 10) -> Path:
    import cv2

    bus = cv2.imread(str(ultralytics_asset("bus.jpg")))
    person = cv2.resize(bus[398:902, 49:240], (95, 252))  # a person box YOLO26n finds in bus.jpg
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (size, size))
    for i in range(frames):
        frame = np.full((size, size, 3), 110, np.uint8)
        y = int(-260 + i * (size + 260) / (frames - 1))
        top, bottom = max(0, y), min(size, y + 252)
        if bottom > top:
            frame[top:bottom, 270:365] = person[top - y : bottom - y]
        writer.write(frame)
    writer.release()
    return path


if __name__ == "__main__":
    print(make_walk_clip(Path(sys.argv[1] if len(sys.argv) > 1 else "sample/walk.mp4")))

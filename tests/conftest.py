"""Shared fixtures. The model tests need YOLO26n weights; they are downloaded once to weights/."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.sample_clip import ultralytics_asset  # noqa: F401 (used by the model tests)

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


@pytest.fixture(scope="session")
def walk_video(tmp_path_factory: pytest.TempPathFactory, weights: Path) -> Path:
    """The made-up clip of src/sample_clip.py, built in a temp folder for this test session."""
    from src.sample_clip import make_walk_clip

    return make_walk_clip(tmp_path_factory.mktemp("video") / "walk.mp4")

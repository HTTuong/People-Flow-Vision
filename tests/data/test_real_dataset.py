"""The same checks on the real converted MOT17, when it is on disk. Skipped otherwise (CI)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.config import load_data_config
from src.data.checks import check_dataset

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("PFV_DATA", ROOT / "data" / "mot17_yolo"))

pytestmark = [
    pytest.mark.realdata,
    pytest.mark.skipif(not (DATA / "dataset.yaml").exists(), reason=f"no dataset at {DATA}"),
]


def test_the_real_dataset_passes_every_check() -> None:
    assert check_dataset(DATA, load_data_config(ROOT / "config" / "data_mot17.yaml")) == []

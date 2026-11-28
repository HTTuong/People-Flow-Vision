"""The config files are checked before a run starts (src/config.py, src/counting/config.py)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import ConfigError, DataConfig, load_data_config
from src.counting.config import LineConfig, load_line_config

ROOT = Path(__file__).resolve().parents[2]


def test_the_committed_configs_are_valid() -> None:
    data = load_data_config(ROOT / "config/data_mot17.yaml")
    assert set(data.splits) == {"train", "val", "test"}
    line = load_line_config(ROOT / "config/line.yaml")
    assert line.anchor == "center"


def data_dict(**changes: object) -> dict:
    base = {
        "raw_dir": "data/raw", "out_dir": "data/out", "detector_copy": "FRCNN",
        "person_classes": [1, 2, 7], "min_visibility": 0.25, "min_box_px": 2,
        "splits": {"train": ["A", "B"], "val": ["C"], "test": ["D"]},
    }  # fmt: skip
    base.update(changes)
    return base


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"splits": {"train": ["A"], "val": ["A"], "test": ["D"]}}, "leak"),
        ({"splits": {"train": ["A"], "val": ["C"], "test": ["C"]}}, "both"),
        ({"splits": {"train": ["A"], "val": ["C"], "test": []}}, "test"),
        ({"splits": {"train": ["A"], "val": ["C"]}}, "test"),
        ({"min_visibility": 1.5}, "min_visibility"),
        ({"min_visibility": -0.1}, "min_visibility"),
        ({"min_box_px": -1}, "min_box_px"),
        ({"person_classes": []}, "person_classes"),
    ],
)
def test_a_wrong_data_config_is_refused(changes: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        DataConfig.from_dict(data_dict(**changes))


def test_a_missing_key_is_named() -> None:
    values = data_dict()
    del values["out_dir"]
    with pytest.raises(ConfigError, match="out_dir"):
        DataConfig.from_dict(values)


def line_dict(**changes: object) -> dict:
    base = {
        "line": {"start": [0.1, 0.5], "end": [0.9, 0.5]},
        "hysteresis": {"band": 0.03},
        "in_side": "right",
        "anchor": "center",
    }
    base.update(changes)
    return base


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"line": {"start": [0.5, 0.5], "end": [0.5, 0.5]}}, "different"),
        ({"line": {"start": [1.2, 0.5], "end": [0.9, 0.5]}}, "inside the image"),
        ({"line": {"start": [0.1], "end": [0.9, 0.5]}}, r"\[x, y\]"),
        ({"line": {"start": "middle", "end": [0.9, 0.5]}}, r"\[x, y\]"),
        ({"hysteresis": {"band": -0.01}}, "band"),
        ({"hysteresis": {"band": 0.5}}, "band"),
        ({"in_side": "up"}, "in_side"),
        ({"anchor": "head"}, "anchor"),
        ({"forget_after_frames": 0}, "forget_after"),
        ({"hysteresis": {}}, "band"),
    ],
)
def test_a_wrong_line_config_is_refused(changes: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        LineConfig.from_dict(line_dict(**changes))


def test_the_line_is_scaled_to_the_video_size() -> None:
    line = LineConfig.from_dict(line_dict()).to_line(1920, 1080)
    assert line.start == pytest.approx((192, 540))
    assert line.end == pytest.approx((1728, 540))
    assert line.band_px == pytest.approx(0.03 * 1080)


@pytest.mark.parametrize(
    ("items", "expected"),
    [
        (["epochs=1"], {"epochs": 1}),
        (["device=cpu", "plots=false"], {"device": "cpu", "plots": False}),
        (["fraction=0.05"], {"fraction": 0.05}),
        (["name=a=b"], {"name": "a=b"}),
        ([], {}),
    ],
)
def test_command_line_overrides_are_read_as_yaml(items: list[str], expected: dict) -> None:
    from src.config import parse_overrides

    assert parse_overrides(items) == expected


@pytest.mark.parametrize("item", ["epochs", "=1", ""])
def test_an_override_without_key_and_value_is_refused(item: str) -> None:
    from src.config import parse_overrides

    with pytest.raises(ConfigError, match="key=value"):
        parse_overrides([item])


def test_every_test_sequence_has_a_valid_line() -> None:
    data = load_data_config(ROOT / "config/data_mot17.yaml")
    for sequence in data.splits["test"]:
        load_line_config(ROOT / "config" / "lines" / f"{sequence}.yaml")

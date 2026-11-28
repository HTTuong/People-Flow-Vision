"""Loading and checking the YAML configs. A wrong config fails loudly before a run starts."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """A config file has a missing, wrong or contradictory value."""


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level")
    return data


@dataclass(frozen=True)
class DataConfig:
    raw_dir: Path
    out_dir: Path
    detector_copy: str
    person_classes: tuple[int, ...]
    min_visibility: float
    min_box_px: float
    splits: dict[str, tuple[str, ...]] = field(default_factory=dict)
    link_images: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DataConfig:
        try:
            splits = {name: tuple(seqs) for name, seqs in data["splits"].items()}
            config = cls(
                raw_dir=Path(data["raw_dir"]),
                out_dir=Path(data["out_dir"]),
                detector_copy=str(data["detector_copy"]),
                person_classes=tuple(int(c) for c in data["person_classes"]),
                min_visibility=float(data["min_visibility"]),
                min_box_px=float(data["min_box_px"]),
                splits=splits,
                link_images=bool(data.get("link_images", True)),
            )
        except KeyError as missing:
            raise ConfigError(f"missing key {missing}") from None
        config.check()
        return config

    def check(self) -> None:
        if not 0.0 <= self.min_visibility <= 1.0:
            raise ConfigError("min_visibility must be between 0 and 1")
        if self.min_box_px < 0:
            raise ConfigError("min_box_px must not be negative")
        if not self.person_classes:
            raise ConfigError("person_classes must not be empty")
        for needed in ("train", "val", "test"):
            if not self.splits.get(needed):
                raise ConfigError(f"split '{needed}' must name at least one sequence")
        # The rule that keeps the test honest: a sequence belongs to exactly one split.
        seen: dict[str, str] = {}
        for split, sequences in self.splits.items():
            for sequence in sequences:
                if sequence in seen:
                    raise ConfigError(
                        f"{sequence} is in both '{seen[sequence]}' and '{split}': "
                        "frames of one video in two splits leak (docs/decisions.md D-02)"
                    )
                seen[sequence] = split


def parse_overrides(items: list[str]) -> dict[str, Any]:
    """`key=value` pairs from the command line; values are read as YAML, so 1 is an int."""
    overrides: dict[str, Any] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise ConfigError(f"expected key=value, got {item!r}")
        overrides[key] = yaml.safe_load(value)
    return overrides


def load_data_config(path: str | Path) -> DataConfig:
    return DataConfig.from_dict(load_yaml(path))

"""config/line.yaml: where the line is, in fractions of the image, and how wide its band is."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.config import ConfigError, load_yaml
from src.counting.line import Line


@dataclass(frozen=True)
class LineConfig:
    start: tuple[float, float]  # (x, y) as fractions of width and height
    end: tuple[float, float]
    band: float  # half-width of the hysteresis band, as a fraction of the shorter image side
    in_side: str
    anchor: str
    forget_after_frames: int

    @classmethod
    def from_dict(cls, data: dict) -> LineConfig:
        try:
            line = data["line"]
            config = cls(
                start=_point(line["start"], "line.start"),
                end=_point(line["end"], "line.end"),
                band=float(data["hysteresis"]["band"]),
                in_side=str(data.get("in_side", "right")),
                anchor=str(data.get("anchor", "center")),
                forget_after_frames=int(data.get("forget_after_frames", 300)),
            )
        except KeyError as missing:
            raise ConfigError(f"missing key {missing}") from None
        except (TypeError, ValueError) as problem:
            raise ConfigError(str(problem)) from None
        config.check()
        return config

    def check(self) -> None:
        if self.start == self.end:
            raise ConfigError("line.start and line.end must be different points")
        if not 0.0 <= self.band < 0.5:
            raise ConfigError("hysteresis.band must be in [0, 0.5)")
        if self.in_side not in ("right", "left"):
            raise ConfigError("in_side must be 'right' or 'left'")
        if self.anchor not in ("center", "bottom"):
            raise ConfigError("anchor must be 'center' or 'bottom'")
        if self.forget_after_frames < 1:
            raise ConfigError("forget_after_frames must be at least 1")

    def to_line(self, width: int, height: int) -> Line:
        """The line in pixels for one video size."""
        return Line(
            start=(self.start[0] * width, self.start[1] * height),
            end=(self.end[0] * width, self.end[1] * height),
            band_px=self.band * min(width, height),
            in_side=self.in_side,
        )


def _point(value: object, name: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ConfigError(f"{name} must be [x, y]")
    x, y = (float(v) for v in value)
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        raise ConfigError(f"{name} must be inside the image: x and y in [0, 1]")
    return (x, y)


def load_line_config(path: str | Path) -> LineConfig:
    return LineConfig.from_dict(load_yaml(path))

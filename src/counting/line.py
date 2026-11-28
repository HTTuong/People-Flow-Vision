"""Counting people who cross a virtual line, with hysteresis. Pure logic: no model, no video.

The line goes from `start` to `end`. Walk along it from start to end: the side on your right
hand (image coordinates, y grows downwards) is the positive side. A track that moves from the
negative side to the positive side crossed "in" (when `in_side` is "right"; "left" flips it).

Hysteresis: around the line there is a band of `band_px` pixels on each side. Inside the band
a track's side is not decided. A side change is counted only when a track has been clearly on
one side and is then clearly on the other side. So a person who stands on the line, or whose
box jitters by a few pixels around it, is not counted again and again.

A crossing counts only where the line is: the point where the track ends up on the new side
must project onto the segment between start and end, not onto its extension.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field

Point = tuple[float, float]


@dataclass(frozen=True)
class Line:
    start: Point
    end: Point
    band_px: float
    in_side: str = "right"

    def __post_init__(self) -> None:
        if self.band_px < 0:
            raise ValueError("band_px must not be negative")
        if self.in_side not in ("right", "left"):
            raise ValueError("in_side must be 'right' or 'left'")
        if self.length == 0:
            raise ValueError("start and end must be different points")

    @property
    def length(self) -> float:
        return math.dist(self.start, self.end)

    def signed_distance(self, p: Point) -> float:
        """Distance from the line in pixels; positive on the right-hand side of start->end."""
        (ax, ay), (bx, by) = self.start, self.end
        return ((bx - ax) * (p[1] - ay) - (by - ay) * (p[0] - ax)) / self.length

    def position_along(self, p: Point) -> float:
        """0 at start, 1 at end, outside [0, 1] beyond the ends of the segment."""
        (ax, ay), (bx, by) = self.start, self.end
        return ((p[0] - ax) * (bx - ax) + (p[1] - ay) * (by - ay)) / self.length**2

    def side(self, p: Point) -> int:
        """+1 or -1 when clearly on one side, 0 inside the hysteresis band."""
        d = self.signed_distance(p)
        if abs(d) <= self.band_px:
            return 0
        return 1 if d > 0 else -1

    @property
    def in_sign(self) -> int:
        return 1 if self.in_side == "right" else -1


@dataclass(frozen=True)
class Crossing:
    frame: int
    track_id: int
    direction: str  # "in" or "out"


@dataclass
class LineCounter:
    """Keeps one decided side per track and turns side changes into crossings.

    `forget_after`: a track not seen for this many frames is forgotten, so memory stays small
    in a long video. A track that comes back with the same id within that time keeps its side,
    which is what makes "lost for a few frames, then found again" count once.
    """

    line: Line
    forget_after: int = 300
    crossings: list[Crossing] = field(default_factory=list)
    _side: dict[int, int] = field(default_factory=dict)
    _last_seen: dict[int, int] = field(default_factory=dict)

    def update(self, frame: int, track_id: int, point: Point) -> Crossing | None:
        self._last_seen[track_id] = frame
        side = self.line.side(point)
        if side == 0:
            return None  # inside the band: nothing is decided here
        previous = self._side.get(track_id)
        self._side[track_id] = side
        if previous is None or previous == side:
            return None  # first decided side, or still the same side
        if not 0.0 <= self.line.position_along(point) <= 1.0:
            return None  # crossed the extension of the line, not the line
        direction = "in" if side == self.line.in_sign else "out"
        crossing = Crossing(frame=frame, track_id=track_id, direction=direction)
        self.crossings.append(crossing)
        return crossing

    def update_frame(self, frame: int, tracks: Iterable[tuple[int, Point]]) -> list[Crossing]:
        found = [c for track_id, p in tracks if (c := self.update(frame, track_id, p))]
        self._forget(frame)
        return found

    def _forget(self, frame: int) -> None:
        old = [t for t, seen in self._last_seen.items() if frame - seen > self.forget_after]
        for track_id in old:
            del self._last_seen[track_id]
            self._side.pop(track_id, None)

    @property
    def counts(self) -> dict[str, int]:
        return summarise(self.crossings)


def summarise(crossings: Iterable[Crossing]) -> dict[str, int]:
    crossings = list(crossings)
    n_in = sum(1 for c in crossings if c.direction == "in")
    n_out = sum(1 for c in crossings if c.direction == "out")
    return {"in": n_in, "out": n_out, "net": n_in - n_out}


def per_window(
    crossings: Iterable[Crossing], fps: float, window_s: float
) -> list[dict[str, float]]:
    """In and out counts per time window, the form a people-flow dashboard would show."""
    if fps <= 0 or window_s <= 0:
        raise ValueError("fps and window_s must be positive")
    windows: dict[int, dict[str, int]] = {}
    for c in crossings:
        index = int((c.frame / fps) // window_s)
        bucket = windows.setdefault(index, {"in": 0, "out": 0})
        bucket[c.direction] += 1
    return [
        {"start_s": i * window_s, "in": windows[i]["in"], "out": windows[i]["out"]}
        for i in sorted(windows)
    ]


def anchor_point(box: tuple[float, float, float, float], anchor: str) -> Point:
    """The point of a box (x1, y1, x2, y2) that is compared with the line.

    "center" for a camera looking down (the target setting), "bottom" (the feet) for a camera
    at street level, where the centre of a box is at waist height and moves with perspective.
    """
    x1, y1, x2, y2 = box
    if anchor == "center":
        return ((x1 + x2) / 2, (y1 + y2) / 2)
    if anchor == "bottom":
        return ((x1 + x2) / 2, y2)
    raise ValueError("anchor must be 'center' or 'bottom'")

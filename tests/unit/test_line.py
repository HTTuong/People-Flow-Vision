"""Line crossing with hysteresis (src/counting/line.py)."""

from __future__ import annotations

import pytest

from src.counting.line import Crossing, Line, LineCounter, anchor_point, per_window, summarise

# A horizontal line across a 1000 x 1000 image at y = 500, from left to right.
# Walking from (0, 500) to (1000, 500) the right-hand side is below (y > 500): that is "in".
LINE = Line(start=(0, 500), end=(1000, 500), band_px=20)


def run(ys: list[float], x: float = 500.0, line: Line = LINE, track: int = 1) -> LineCounter:
    counter = LineCounter(line)
    for frame, y in enumerate(ys):
        counter.update(frame, track, (x, y))
    return counter


# ---- geometry ------------------------------------------------------------------------------


def test_the_right_hand_side_of_start_to_end_is_positive() -> None:
    assert LINE.signed_distance((500, 600)) == pytest.approx(100)
    assert LINE.signed_distance((500, 400)) == pytest.approx(-100)


@pytest.mark.parametrize(("y", "side"), [(479, -1), (480, 0), (500, 0), (520, 0), (521, 1)])
def test_the_band_is_closed_and_undecided(y: float, side: int) -> None:
    assert LINE.side((500, y)) == side


def test_position_along_is_0_at_start_and_1_at_end() -> None:
    assert LINE.position_along((0, 700)) == pytest.approx(0)
    assert LINE.position_along((1000, 300)) == pytest.approx(1)
    assert LINE.position_along((1500, 500)) == pytest.approx(1.5)


def test_a_slanted_line_measures_true_distance() -> None:
    diagonal = Line(start=(0, 0), end=(100, 100), band_px=0)
    assert diagonal.signed_distance((0, 100)) == pytest.approx(100 / 2**0.5)


@pytest.mark.parametrize(
    "kwargs",
    [{"band_px": -1}, {"in_side": "up"}, {"start": (5, 5), "end": (5, 5)}],
)
def test_a_line_that_makes_no_sense_is_refused(kwargs: dict) -> None:
    values = {"start": (0, 0), "end": (10, 0), "band_px": 1} | kwargs
    with pytest.raises(ValueError, match="band_px|in_side|different"):
        Line(**values)


# ---- crossings -----------------------------------------------------------------------------


def test_walking_down_across_the_line_is_in() -> None:
    counter = run([300, 400, 450, 500, 550, 600])
    assert counter.counts == {"in": 1, "out": 0, "net": 1}
    assert counter.crossings == [Crossing(frame=4, track_id=1, direction="in")]


def test_walking_up_across_the_line_is_out() -> None:
    assert run([700, 600, 500, 400, 300]).counts == {"in": 0, "out": 1, "net": -1}


def test_in_side_left_flips_the_directions() -> None:
    flipped = Line(start=(0, 500), end=(1000, 500), band_px=20, in_side="left")
    assert run([300, 700], line=flipped).counts["out"] == 1


def test_reversing_the_line_direction_flips_in_and_out() -> None:
    reversed_line = Line(start=(1000, 500), end=(0, 500), band_px=20)
    assert run([300, 700], line=reversed_line).counts["out"] == 1


def test_one_big_jump_across_the_band_still_counts() -> None:
    # Low frame rate or fast walking: the track is never seen inside the band.
    assert run([300, 700]).counts["in"] == 1


@pytest.mark.parametrize(
    "ys",
    [
        [300, 490, 510, 495, 505, 490, 510, 300],  # jitter on the line, then back
        [300, 480, 300],  # touches the band edge and turns around
        [300, 520, 300],  # walks into the band as far as its far edge, but not beyond
        [500, 500, 500, 500],  # stands on the line the whole time
    ],
    ids=["jitter", "touch-edge", "into-band", "stands-on-line"],
)
def test_a_track_that_does_not_really_cross_is_not_counted(ys: list[float]) -> None:
    assert run(ys).counts == {"in": 0, "out": 0, "net": 0}


def test_jitter_on_the_line_during_a_real_crossing_counts_once() -> None:
    ys = [300, 450, 490, 510, 495, 505, 490, 515, 600]
    assert run(ys).counts == {"in": 1, "out": 0, "net": 1}


def test_without_hysteresis_the_same_jitter_would_count_many_times() -> None:
    # Why the band exists: with band_px 0 every jitter step is a "crossing".
    no_band = Line(start=(0, 500), end=(1000, 500), band_px=0)
    ys = [300, 499, 501, 499, 501, 499, 501, 600]
    # sides: - - + - + - + +, so three "in" and two "out" for what was one walk across
    assert run(ys, line=no_band).counts == {"in": 3, "out": 2, "net": 1}


def test_in_and_back_out_are_two_crossings() -> None:
    assert run([300, 700, 300]).counts == {"in": 1, "out": 1, "net": 0}


def test_a_track_that_appears_on_the_line_is_not_counted_when_it_leaves() -> None:
    # Its first decided side is where it goes; there is no "before" to compare with.
    assert run([500, 505, 600, 700]).counts == {"in": 0, "out": 0, "net": 0}


@pytest.mark.parametrize("x", [-100, 1100])
def test_walking_past_the_end_of_the_line_is_not_a_crossing(x: float) -> None:
    assert run([300, 700], x=x).counts["in"] == 0


@pytest.mark.parametrize("x", [0, 1000])
def test_the_ends_of_the_segment_belong_to_it(x: float) -> None:
    assert run([300, 700], x=x).counts["in"] == 1


# ---- tracks lost and found -----------------------------------------------------------------


def test_a_track_lost_for_some_frames_and_found_with_the_same_id_counts_once() -> None:
    counter = LineCounter(LINE)
    counter.update(0, 7, (500, 300))
    # frames 1-40: the detector missed the person; the tracker kept id 7
    counter.update(41, 7, (500, 700))
    assert counter.counts["in"] == 1


def test_a_track_found_again_after_it_was_forgotten_does_not_count() -> None:
    counter = LineCounter(LINE, forget_after=10)
    counter.update_frame(0, [(7, (500, 300))])
    counter.update_frame(20, [])  # 20 frames later id 7 is forgotten
    counter.update_frame(21, [(7, (500, 700))])
    assert counter.counts["in"] == 0


def test_an_id_switch_on_the_line_loses_the_crossing() -> None:
    # The known weakness of line counting by track: the tracker gave the person a new id
    # in the middle of the crossing, so neither id was seen on both sides.
    counter = LineCounter(LINE)
    counter.update(0, 1, (500, 300))
    counter.update(1, 1, (500, 495))
    counter.update(2, 2, (500, 505))  # new id while inside the band
    counter.update(3, 2, (500, 700))
    assert counter.counts["in"] == 0


def test_many_tracks_are_counted_independently() -> None:
    counter = LineCounter(LINE)
    counter.update_frame(0, [(1, (100, 300)), (2, (200, 700)), (3, (300, 300))])
    found = counter.update_frame(1, [(1, (100, 700)), (2, (200, 300)), (3, (300, 300))])
    assert {(c.track_id, c.direction) for c in found} == {(1, "in"), (2, "out")}
    assert counter.counts == {"in": 1, "out": 1, "net": 0}


# ---- aggregation ---------------------------------------------------------------------------


def test_summarise_counts_in_out_and_net() -> None:
    crossings = [Crossing(1, 1, "in"), Crossing(2, 2, "in"), Crossing(3, 1, "out")]
    assert summarise(crossings) == {"in": 2, "out": 1, "net": 1}
    assert summarise([]) == {"in": 0, "out": 0, "net": 0}


def test_per_window_groups_crossings_by_time() -> None:
    crossings = [Crossing(0, 1, "in"), Crossing(299, 2, "out"), Crossing(300, 3, "in")]
    windows = per_window(crossings, fps=30, window_s=10)
    assert windows == [
        {"start_s": 0, "in": 1, "out": 1},
        {"start_s": 10, "in": 1, "out": 0},
    ]


@pytest.mark.parametrize(("fps", "window"), [(0, 10), (30, 0), (-1, 5)])
def test_per_window_refuses_impossible_settings(fps: float, window: float) -> None:
    with pytest.raises(ValueError, match="positive"):
        per_window([], fps=fps, window_s=window)


@pytest.mark.parametrize(("anchor", "point"), [("center", (15.0, 30.0)), ("bottom", (15.0, 50.0))])
def test_anchor_points(anchor: str, point: tuple[float, float]) -> None:
    assert anchor_point((10, 10, 20, 50), anchor) == point


def test_an_unknown_anchor_is_refused() -> None:
    with pytest.raises(ValueError, match="anchor"):
        anchor_point((0, 0, 1, 1), "head")

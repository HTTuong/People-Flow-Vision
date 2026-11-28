"""Ground-truth crossings from MOT17 track ids (src/counting/gt_crossings.py)."""

from __future__ import annotations

from pathlib import Path

from src.counting.config import LineConfig
from src.counting.gt_crossings import gt_crossings

LINE = LineConfig.from_dict({
    "line": {"start": [0.0, 0.5], "end": [1.0, 0.5]}, "hysteresis": {"band": 0.05},
    "in_side": "right", "anchor": "center",
})  # fmt: skip


def sequence(tmp_path: Path, gt_lines: list[str], frames: int = 10) -> Path:
    folder = tmp_path / "MOT17-09-FRCNN"
    (folder / "gt").mkdir(parents=True)
    (folder / "seqinfo.ini").write_text(
        f"[Sequence]\nname=MOT17-09-FRCNN\nimDir=img1\nframeRate=30\nseqLength={frames}\n"
        "imWidth=1000\nimHeight=1000\nimExt=.jpg\n"
    )
    (folder / "gt" / "gt.txt").write_text("\n".join(gt_lines) + "\n")
    return folder


def walk(track: int, ys: list[float], class_id: int = 1, visibility: float = 1.0) -> list[str]:
    # A 40 x 100 box whose centre is at (500, y), in MOT's 1-based pixels.
    return [
        f"{f + 1},{track},481,{y - 49},40,100,1,{class_id},{visibility}" for f, y in enumerate(ys)
    ]


def test_a_person_walking_down_is_one_in(tmp_path: Path) -> None:
    result = gt_crossings(sequence(tmp_path, walk(1, [200, 300, 400, 600, 700])), LINE)
    assert result["counts"] == {"in": 1, "out": 0, "net": 1}
    assert result["source"] == "MOT17-09"
    assert result["fps"] == 30.0


def test_people_walking_both_ways_are_counted_by_direction(tmp_path: Path) -> None:
    lines = walk(1, [200, 700]) + walk(2, [800, 300]) + walk(3, [100, 200])
    assert gt_crossings(sequence(tmp_path, lines), LINE)["counts"] == {"in": 1, "out": 1, "net": 0}


def test_a_hidden_person_is_still_counted_because_they_still_walked(tmp_path: Path) -> None:
    lines = walk(1, [200, 700], visibility=0.05)
    assert gt_crossings(sequence(tmp_path, lines), LINE)["counts"]["in"] == 1


def test_cars_and_distractors_are_not_people(tmp_path: Path) -> None:
    lines = walk(1, [200, 700], class_id=3) + walk(2, [200, 700], class_id=8)
    assert gt_crossings(sequence(tmp_path, lines), LINE)["counts"]["in"] == 0


def test_frames_are_numbered_from_0_like_the_model_stream(tmp_path: Path) -> None:
    result = gt_crossings(sequence(tmp_path, walk(1, [200, 700])), LINE)
    assert result["crossings"] == [{"frame": 1, "track_id": 1, "direction": "in"}]

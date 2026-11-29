"""Count error by crowd density (src/analysis/density.py)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.analysis.density import bin_label, by_density, chart


def rows(*pairs: tuple[int, int]) -> list[dict[str, str]]:
    return [{"image": f"x{i}", "sequence": "s", "gt": str(g), "pred": str(p)}
            for i, (g, p) in enumerate(pairs)]  # fmt: skip


def test_frames_are_grouped_by_the_number_of_people_in_the_ground_truth() -> None:
    report = by_density(rows((0, 1), (5, 5), (6, 4), (15, 13), (16, 10), (40, 30)))
    assert [r["people"] for r in report] == ["0-5", "6-15", "16+"]
    assert [r["frames"] for r in report] == [2, 2, 2]
    assert [r["mae"] for r in report] == [0.5, 2.0, 8.0]
    assert [r["mean_error"] for r in report] == [0.5, -2.0, -8.0]


def test_the_bin_edges_belong_to_the_lower_bin() -> None:
    report = by_density(rows((5, 5), (15, 15)))
    assert [r["frames"] for r in report] == [1, 1, 0]


def test_an_empty_bin_has_no_error_rather_than_zero() -> None:
    # Zero would read as "perfect"; no frames means "not measured".
    assert by_density(rows((1, 1)))[2] == {
        "people": "16+", "frames": 0, "mae": None, "mean_error": None, "mean_gt": None,
    }  # fmt: skip


@pytest.mark.parametrize(("low", "high", "label"), [(0, 5, "0-5"), (16, None, "16+")])
def test_bin_labels(low: int, high: int | None, label: str) -> None:
    assert bin_label(low, high) == label


def test_the_chart_is_written(tmp_path: Path) -> None:
    path = chart(by_density(rows((1, 1), (20, 12))), "test", tmp_path / "density.png")
    assert path.stat().st_size > 1000


def test_the_comparison_chart_is_written(tmp_path: Path) -> None:
    from src.analysis.density import by_density, compare_chart

    rows = [{"gt": "3", "pred": "2"}, {"gt": "20", "pred": "9"}]
    report = by_density(rows)
    path = compare_chart([("A", [("m1", report), ("m2", report)]), ("B", [("m1", report)])],
                         tmp_path / "c.png")  # fmt: skip
    assert path.stat().st_size > 1000

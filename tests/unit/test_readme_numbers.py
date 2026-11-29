"""The README's results table must match the result files (definition of done in the brief)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

README = Path("README.md").read_text(encoding="utf-8")

# README row label -> (results run, test-set word in the row)
ROWS = {
    ("YOLO26n, COCO weights (baseline)", "MOT17"): "baseline_yolo26n_gpu",
    ("Fine-tuned on MOT17 (run 1)", "MOT17"): "finetuned_yolo26n_gpu",
    ("Fine-tuned on MOT17 + overhead (run 1)", "MOT17"): "finetuned_overhead_yolo26n_gpu",
    ("Baseline", "overhead"): "overhead_baseline_yolo26n_gpu",
    ("Fine-tuned on MOT17 (run 1)", "overhead"): "overhead_finetuned_yolo26n_gpu",
    (
        "Fine-tuned on MOT17 + overhead (run 1)",
        "overhead",
    ): "overhead_finetuned_overhead_yolo26n_gpu",
}


def row(label: str, test_set: str) -> list[str]:
    for line in README.splitlines():
        cells = [c.strip().strip("*") for c in line.strip().strip("|").split("|")]
        if len(cells) == 6 and cells[0] == label and cells[1].startswith(test_set):
            return cells
    raise AssertionError(f"no README row for {label} / {test_set}")


@pytest.mark.parametrize(("key", "run"), list(ROWS.items()))
def test_readme_results_match_the_metrics_files(key: tuple[str, str], run: str) -> None:
    cells = row(*key)
    metrics = json.loads(Path(f"results/{run}/metrics.json").read_text())
    detection, counting = metrics["detection"]["all"], metrics["counting"]["all"]
    assert cells[2].strip("*") == f"{detection['map50']:.3f}"
    assert cells[3].strip("*") == f"{detection['map50_95']:.3f}"
    assert re.match(r"[\d.]+", cells[4].strip("*")).group() == f"{counting['mae']:.1f}"

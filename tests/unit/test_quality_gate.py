"""The quality gate (src/quality_gate.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from src.quality_gate import check, main

METRICS = {"detection": {"all": {"map50": 0.70}}, "counting": {"all": {"mae": 3.0}}}


@pytest.mark.parametrize(
    ("gates", "failures"),
    [
        ({"min_map50": 0.65, "max_count_mae": 3.5}, []),
        ({"min_map50": 0.70, "max_count_mae": 3.0}, []),  # equal to the limit passes
        ({"min_map50": 0.75, "max_count_mae": 3.5}, ["mAP50"]),
        ({"min_map50": 0.65, "max_count_mae": 2.5}, ["count MAE"]),
        ({"min_map50": 0.75, "max_count_mae": 2.5}, ["mAP50", "count MAE"]),
    ],
)
def test_the_gate_fails_on_each_metric_that_is_worse(gates: dict, failures: list[str]) -> None:
    problems = check(METRICS, gates)
    assert len(problems) == len(failures)
    for problem, metric in zip(problems, failures, strict=True):
        assert problem.startswith(metric)


@pytest.mark.parametrize("missing", ["min_map50", "max_count_mae"])
def test_a_threshold_that_is_not_set_fails_the_gate(missing: str) -> None:
    gates = {"min_map50": 0.5, "max_count_mae": 5.0, missing: None}
    assert any("not set" in p for p in check(METRICS, gates))


def test_the_exit_code_says_pass_or_fail(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "metrics.json").write_text(json.dumps(METRICS))
    config = tmp_path / "gates.yaml"
    config.write_text(yaml.safe_dump({"run": str(run), "min_map50": 0.6, "max_count_mae": 4}))
    assert main(["--config", str(config)]) == 0
    config.write_text(yaml.safe_dump({"run": str(run), "min_map50": 0.9, "max_count_mae": 4}))
    assert main(["--config", str(config)]) == 1


def test_the_committed_gate_passes_its_source_run_and_catches_the_worse_fine_tune() -> None:
    """The thresholds pass the run they came from and fail run 1's fine-tune (journal 04)."""
    gates = yaml.safe_load(Path("config/quality_gates.yaml").read_text())
    source = json.loads(Path(gates["source"]).read_text())
    worse = json.loads(Path("results/finetuned_yolo26n_gpu/metrics.json").read_text())
    assert check(source, gates) == []
    assert any("mAP50" in problem for problem in check(worse, gates))

"""Fail when the model got worse than the agreed thresholds (config/quality_gates.yaml).

    python -m src.quality_gate --config config/quality_gates.yaml
    python -m src.quality_gate --config config/quality_gates.yaml --run results/my_eval

Exit code 0 when every check passes, 1 when any fails or a threshold is not set. The thresholds
come from a real run plus a margin, not from a wish (docs/decisions.md D-11): the gate catches a
regression (a new library version, a changed preprocessing, a wrong config), it does not decide
what "good" is.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.config import ConfigError, load_yaml


def check(metrics: dict, gates: dict) -> list[str]:
    """Problems found; an empty list means the gate passed."""
    problems: list[str] = []
    for key in ("min_map50", "max_count_mae"):
        if gates.get(key) is None:
            problems.append(f"{key} is not set: the gate cannot pass without a threshold")
    if problems:
        return problems
    map50 = metrics["detection"]["all"]["map50"]
    mae = metrics["counting"]["all"]["mae"]
    if map50 < gates["min_map50"]:
        problems.append(f"mAP50 {map50:.4f} is below {gates['min_map50']}")
    if mae > gates["max_count_mae"]:
        problems.append(f"count MAE {mae:.4f} is above {gates['max_count_mae']}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("config/quality_gates.yaml"))
    parser.add_argument("--run", type=Path, default=None, help="overrides 'run' in the config")
    args = parser.parse_args(argv)
    gates = load_yaml(args.config)
    run = args.run or Path(gates.get("run") or "")
    metrics_file = run / "metrics.json"
    if not metrics_file.exists():
        raise ConfigError(f"{metrics_file} not found")
    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    problems = check(metrics, gates)
    detection, counting = metrics["detection"]["all"], metrics["counting"]["all"]
    print(f"mAP50 {detection['map50']:.4f}  count MAE {counting['mae']:.4f}  ({metrics_file})")
    for problem in problems:
        print(f"FAIL: {problem}")
    print("quality gate passed" if not problems else "quality gate failed")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

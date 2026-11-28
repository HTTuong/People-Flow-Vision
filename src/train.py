"""Fine-tune a detector from a config file.

    python -m src.train --config config/train_yolo26n.yaml
    python -m src.train --set epochs=1 fraction=0.05   # a quick try

Ultralytics writes its run folder to `<project>/<name>` (results/train/yolo26n_mot17): the loss and
metric curves in results.csv, the plots, and the weights (best.pt, last.pt; not committed). This
script adds the config it was given and the machine it ran on, so the run can be reproduced.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from src.config import load_yaml, parse_overrides
from src.runinfo import environment


def train(config: dict) -> Path:
    from ultralytics import YOLO

    settings = dict(config)
    model_path = settings.pop("model")
    # Absolute: Ultralytics puts a relative project under its own runs folder
    # (runs/detect/<project>), so best.pt would not be where the config says (journal 03).
    settings["project"] = str(Path(settings["project"]).resolve())
    run_dir = Path(settings["project"]) / settings["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "train_config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (run_dir / "environment.json").write_text(json.dumps(environment(), indent=2), encoding="utf-8")
    YOLO(model_path).train(**settings)
    best = run_dir / "weights" / "best.pt"
    if not best.exists():
        raise SystemExit(f"training finished but {best} does not exist")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("config/train_yolo26n.yaml"))
    parser.add_argument("--set", nargs="*", default=[], help="override config values: key=value")
    args = parser.parse_args()
    config = load_yaml(args.config) | parse_overrides(args.set)
    print(f"run folder: {train(config)}")


if __name__ == "__main__":
    main()

"""Line counts of the detector and tracker against ground-truth crossings, per MOT17 sequence.

    python -m src.evaluate_counting --weights weights/yolo26n.pt --name counting_baseline_yolo26n

For each sequence, the same line (config/lines/<sequence>.yaml) and the same counting rule are
applied twice: to the model's tracks (src/count_video.py) and to MOT17's labelled tracks
(src/counting/gt_crossings.py). The difference is the error of detection and tracking.

Writes `results/<name>/counting.json` with, per sequence, both counts and the errors:
in error, out error (model minus ground truth) and the absolute total error.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import load_data_config
from src.count_video import count
from src.counting.config import load_line_config
from src.counting.gt_crossings import gt_crossings
from src.data.convert import find_sequence, read_seqinfo
from src.runinfo import environment, sha256


def compare(weights: Path, sequence: str, raw_dir: Path, copy: str, lines: Path,
            device: str, imgsz: int) -> dict:  # fmt: skip
    folder = find_sequence(raw_dir, sequence, copy)
    info = read_seqinfo(folder)
    line_config = load_line_config(lines / f"{sequence}.yaml")
    truth = gt_crossings(folder, line_config)
    model = count(info.image_dir, line_config, weights=str(weights), device=device, imgsz=imgsz,
                  fps=info.frame_rate)  # fmt: skip
    t, m = truth["counts"], model["counts"]
    return {
        "frames": info.length,
        "ground_truth": t,
        "model": m,
        "in_error": m["in"] - t["in"],
        "out_error": m["out"] - t["out"],
        "abs_total_error": abs(m["in"] - t["in"]) + abs(m["out"] - t["out"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data-config", type=Path, default=Path("config/data_mot17.yaml"))
    parser.add_argument("--sequences", nargs="+", default=None, help="default: the test split")
    parser.add_argument("--lines", type=Path, default=Path("config/lines"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--name", required=True)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    data = load_data_config(args.data_config)
    sequences = args.sequences or list(data.splits["test"])
    report = {
        "weights": str(args.weights),
        "weights_sha256": sha256(args.weights),
        "tracker": "config/bytetrack.yaml",
        "imgsz": args.imgsz,
        "sequences": {
            s: compare(
                args.weights,
                s,
                data.raw_dir,
                data.detector_copy,
                args.lines,
                args.device,
                args.imgsz,
            )  # fmt: skip
            for s in sequences
        },
        "environment": environment(),
    }
    out_dir = args.out / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "counting.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["sequences"], indent=2))


if __name__ == "__main__":
    main()

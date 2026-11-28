"""Evaluate a detector on a split of a YOLO dataset: detection metrics and counting error.

    python -m src.evaluate --weights weights/yolo26n.pt --name baseline_yolo26n
    python -m src.evaluate --weights results/train/finetune/weights/best.pt --name finetuned

Writes `results/<name>/`:
- `metrics.json`: mAP50, mAP50-95, precision, recall (Ultralytics validator), count error, and
  the same per sequence; with the config, the weights hash and the machine it ran on.
- `per_frame.csv`: for every image, the number of people in the ground truth and predicted.
- `eval_config.yaml`: the config used.

Two confidence levels, on purpose (docs/decisions.md D-07):
- mAP sums up precision and recall over all confidence levels, so validation keeps nearly every
  box (`val_conf` 0.001).
- Counting needs one yes/no per box, so it uses one threshold (`count_conf`).
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path

import yaml

from src.config import load_yaml, parse_overrides
from src.data.checks import IMAGE_EXTS, sequence_of
from src.runinfo import environment, sha256


def split_images(data_yaml: Path, split: str) -> list[Path]:
    spec = load_yaml(data_yaml)
    folder = Path(spec["path"]) / spec[split]
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def label_path(image: Path) -> Path:
    """The YOLO rule: the same path with /images/ replaced by /labels/ and a .txt suffix."""
    parts = list(image.parts)
    index = len(parts) - 1 - parts[::-1].index("images")
    parts[index] = "labels"
    return Path(*parts).with_suffix(".txt")


def gt_count(image: Path) -> int:
    text = label_path(image).read_text(encoding="utf-8")
    return sum(1 for line in text.splitlines() if line.strip())


def count_errors(rows: list[dict[str, object]]) -> dict[str, float]:
    errors = [int(r["pred"]) - int(r["gt"]) for r in rows]  # type: ignore[call-overload]
    if not errors:
        return {"frames": 0}
    return {
        "frames": len(errors),
        "mae": statistics.fmean(abs(e) for e in errors),
        "mean_error": statistics.fmean(errors),  # negative: the model counts too few
        "max_abs_error": max(abs(e) for e in errors),
        "mean_gt": statistics.fmean(int(r["gt"]) for r in rows),  # type: ignore[call-overload]
    }


def _dataset_for(images: list[Path], folder: Path) -> Path:
    """A dataset yaml whose splits are one list of images, so any subset can be validated."""
    listing = folder / "images.txt"
    # absolute(), not resolve(): images are symlinks, and resolve() would follow them to the raw
    # folder, where the images/ -> labels/ rule finds no labels (and mAP silently becomes 0).
    listing.write_text("".join(f"{p.absolute()}\n" for p in images), encoding="utf-8")
    spec = {"train": str(listing), "val": str(listing), "test": str(listing),
            "names": {0: "person"}}  # fmt: skip
    path = folder / "dataset.yaml"
    path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    return path


def detection_metrics(model, images: list[Path], config: dict) -> dict[str, float]:
    with tempfile.TemporaryDirectory() as tmp:
        data = _dataset_for(images, Path(tmp))
        result = model.val(
            data=str(data), split="test", imgsz=config["imgsz"], batch=config["batch"],
            conf=config["val_conf"], iou=config["iou"], classes=config["classes"],
            device=config["device"], plots=False, verbose=False, project=tmp, name="val",
        )  # fmt: skip
    box = result.box
    return {"map50": float(box.map50), "map50_95": float(box.map), "precision": float(box.mp),
            "recall": float(box.mr), "images": len(images)}  # fmt: skip


def predicted_counts(model, images: list[Path], config: dict) -> list[int]:
    counts: list[int] = []
    for start in range(0, len(images), config["batch"]):
        batch = [str(p) for p in images[start : start + config["batch"]]]
        results = model.predict(
            batch, imgsz=config["imgsz"], conf=config["count_conf"], iou=config["iou"],
            classes=config["classes"], device=config["device"], verbose=False,
        )  # fmt: skip
        counts.extend(len(r.boxes) for r in results)
    return counts


def evaluate(weights: Path, data_yaml: Path, split: str, config: dict, out_dir: Path) -> dict:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    images = split_images(data_yaml, split)
    if not images:
        raise SystemExit(f"no images in split '{split}' of {data_yaml}")

    by_sequence: dict[str, list[Path]] = defaultdict(list)
    for image in images:
        by_sequence[sequence_of(image.name)].append(image)

    detection = {"all": detection_metrics(model, images, config)}
    if config.get("per_sequence") and len(by_sequence) > 1:
        for sequence, seq_images in sorted(by_sequence.items()):
            detection[sequence] = detection_metrics(model, seq_images, config)

    predicted = predicted_counts(model, images, config)
    rows = [
        {"image": p.name, "sequence": sequence_of(p.name), "gt": gt_count(p), "pred": n}
        for p, n in zip(images, predicted, strict=True)
    ]
    counting = {"all": count_errors(rows)}
    for sequence in sorted(by_sequence):
        counting[sequence] = count_errors([r for r in rows if r["sequence"] == sequence])

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "per_frame.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image", "sequence", "gt", "pred"])
        writer.writeheader()
        writer.writerows(rows)
    metrics = {
        "weights": str(weights),
        "weights_sha256": sha256(weights),
        "data": str(data_yaml),
        "split": split,
        "sequences": sorted(by_sequence),
        "detection": detection,
        "counting": counting,
        "config": config,
        "environment": environment(),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "eval_config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/mot17_yolo/dataset.yaml"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--config", type=Path, default=Path("config/eval.yaml"))
    parser.add_argument("--name", required=True, help="folder name under results/")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--set", nargs="*", default=[], help="override config values: key=value")
    args = parser.parse_args()
    out_dir = args.out / args.name
    if out_dir.exists():
        shutil.rmtree(out_dir)  # a result folder holds one run only
    config = load_yaml(args.config) | parse_overrides(args.set)
    metrics = evaluate(args.weights, args.data, args.split, config, out_dir)
    print(json.dumps({"detection": metrics["detection"]["all"],
                      "counting": metrics["counting"]["all"]}, indent=2))  # fmt: skip


if __name__ == "__main__":
    main()

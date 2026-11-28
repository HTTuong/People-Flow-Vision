"""CPU speed of a detector, PyTorch against ONNX Runtime, at several input sizes.

    python -m src.benchmark --weights weights/yolo26n.pt --sizes 320 640 --name speed_yolo26n

Writes `results/<name>/speed.json` and `speed.csv`: for each size and format, the time per frame
(mean, median, 90th percentile), frames per second, the model file size, and the CPU it ran on.

How it is measured:
- The ONNX file is exported from the same weights for each size (fixed input shape).
- Each configuration first runs `warmup` frames that are not timed: the first calls load and
  prepare the model (15.7 s against about 50 ms in docs/journal/01-environment.md).
- Then it runs `runs` frames, cycling over the given images, one frame at a time (batch 1),
  as a camera stream would. The time is the whole call: resize, inference and box decoding.
- Batch 1 measures latency. Throughput with batching would be higher and is not what a live
  camera gives.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

from src.data.checks import IMAGE_EXTS
from src.runinfo import environment, sha256


def images_from(source: Path | None) -> list[Path]:
    if source is None:
        import ultralytics

        source = Path(ultralytics.__file__).parent / "assets"
    paths = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not paths:
        raise SystemExit(f"no images in {source}")
    return paths


def export_onnx(weights: Path, imgsz: int, out_dir: Path) -> Path:
    from ultralytics import YOLO

    exported = Path(YOLO(str(weights)).export(format="onnx", imgsz=imgsz, simplify=False,
                                              dynamic=False, verbose=False))  # fmt: skip
    target = out_dir / f"{weights.stem}_{imgsz}.onnx"
    target.parent.mkdir(parents=True, exist_ok=True)
    exported.replace(target)
    return target


def time_model(model_path: Path, imgsz: int, images: list[Path], warmup: int, runs: int) -> dict:
    from ultralytics import YOLO

    model = YOLO(str(model_path), task="detect")
    frames = [str(images[i % len(images)]) for i in range(warmup + runs)]
    times: list[float] = []
    for i, frame in enumerate(frames):
        start = time.perf_counter()
        model.predict(frame, imgsz=imgsz, conf=0.25, classes=[0], device="cpu", verbose=False)
        if i >= warmup:
            times.append((time.perf_counter() - start) * 1000)
    times.sort()
    return {
        "ms_mean": statistics.fmean(times),
        "ms_median": statistics.median(times),
        "ms_p90": times[int(0.9 * (len(times) - 1))],
        "fps": 1000 / statistics.fmean(times),
        "frames_timed": len(times),
    }


def benchmark(weights: Path, sizes: list[int], images: list[Path], warmup: int, runs: int,
              out_dir: Path) -> list[dict]:  # fmt: skip
    rows: list[dict] = []
    for imgsz in sizes:
        onnx_path = export_onnx(weights, imgsz, out_dir / "models")
        for fmt, path in (("pytorch", weights), ("onnx", onnx_path)):
            timing = time_model(path, imgsz, images, warmup, runs)
            rows.append({"imgsz": imgsz, "format": fmt, "file": path.name,
                         "size_mb": path.stat().st_size / 1e6, **timing})  # fmt: skip
            print(f"{imgsz:>4} {fmt:<8} {timing['ms_mean']:7.1f} ms  {timing['fps']:6.1f} fps")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", type=Path, default=Path("weights/yolo26n.pt"))
    parser.add_argument("--sizes", type=int, nargs="+", default=[320, 640])
    parser.add_argument("--images", type=Path, default=None, help="folder of frames to time on")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--name", required=True)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    out_dir = args.out / args.name
    images = images_from(args.images)
    rows = benchmark(args.weights, args.sizes, images, args.warmup, args.runs, out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "speed.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "weights": str(args.weights),
        "weights_sha256": sha256(args.weights),
        "images": [p.name for p in images] if args.images is None else str(args.images),
        "image_count": len(images),
        "warmup": args.warmup,
        "runs": args.runs,
        "batch": 1,
        "rows": rows,
        "environment": environment(),
    }
    (out_dir / "speed.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Line counts on overhead fisheye videos (CEPDOF / WEPDTOF): the model against labelled tracks.

    python -m src.counting.overhead_crossings --root data/raw/CEPDOF \\
        --videos Lunch2 High_activity --line config/lines/overhead.yaml \\
        --weights weights/yolo26n.pt --name counting_overhead_baseline

Same idea as src/evaluate_counting.py for MOT17: every labelled person has a `person_id` kept
across frames, so the labelled boxes, fed through the same LineCounter as the model's tracks,
give the crossings a perfect detector and tracker would count. The camera looks down, so the
point compared with the line is the box centre (D-10).

The frames of each video are linked, in the order of the annotation file, into a work folder
named 000000.jpg, 000001.jpg, ...: the model and the labels then see the same frames with the
same numbers. `--stride` keeps every Nth frame for both.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from src.counting.config import LineConfig, load_line_config
from src.counting.line import LineCounter, anchor_point
from src.data.convert_overhead import (
    RotatedBox,
    find_videos,
    image_folder,
    image_size,
    read_video,
    upright_envelope,
)


def frames_of(root: Path, video: str, stride: int = 1) -> list[tuple[Path, dict, list[dict]]]:
    """(image path, image entry, its annotations) for every kept frame, in time order."""
    annotation = find_videos(root)[video]
    folder = image_folder(root, annotation, video)
    images, by_image = read_video(annotation)
    return [
        (folder / image["file_name"], image, by_image.get(image["id"], []))
        for index, image in enumerate(images)
        if index % stride == 0 and (folder / image["file_name"]).exists()
    ]


def gt_crossings(frames: list[tuple[Path, dict, list[dict]]], line_config: LineConfig) -> dict:
    if not frames:
        raise SystemExit("no frames")
    width, height = image_size(frames[0][1], frames[0][0])
    counter = LineCounter(line_config.to_line(width, height),
                          forget_after=line_config.forget_after_frames)  # fmt: skip
    for index, (_, _, labelled) in enumerate(frames):
        points = []
        for ann in labelled:
            if len(ann["bbox"]) < 5 or "person_id" not in ann:
                continue
            corners = upright_envelope(RotatedBox(*ann["bbox"][:5]))
            points.append((int(ann["person_id"]), anchor_point(corners, line_config.anchor)))
        counter.update_frame(index, points)
    return {
        "frames": len(frames),
        "counts": counter.counts,
        "crossings": [
            {"frame": c.frame, "track_id": c.track_id, "direction": c.direction}
            for c in counter.crossings
        ],
    }


def link_frames(frames: list[tuple[Path, dict, list[dict]]], folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.iterdir():
        old.unlink()
    for index, (source, _, _) in enumerate(frames):
        os.symlink(source.resolve(), folder / f"{index:06d}{source.suffix.lower()}")
    return folder


def main() -> None:
    from src.count_video import count
    from src.runinfo import environment, sha256

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--videos", nargs="+", required=True)
    parser.add_argument("--line", type=Path, default=Path("config/lines/overhead.yaml"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--fps", type=float, default=None, help="frame rate after the stride")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--work", type=Path, default=Path("data/overhead_frames"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    line_config = load_line_config(args.line)
    videos = {}
    for video in args.videos:
        frames = frames_of(args.root, video, args.stride)
        truth = gt_crossings(frames, line_config)
        folder = link_frames(frames, args.work / video)
        model = count(folder, line_config, weights=str(args.weights), device=args.device,
                      imgsz=args.imgsz, fps=args.fps or 10.0)  # fmt: skip
        t, m = truth["counts"], model["counts"]
        videos[video] = {
            "frames": truth["frames"],
            "ground_truth": t,
            "model": m,
            "in_error": m["in"] - t["in"],
            "out_error": m["out"] - t["out"],
            "abs_total_error": abs(m["in"] - t["in"]) + abs(m["out"] - t["out"]),
        }
        print(video, json.dumps(videos[video]))
    report = {
        "weights": str(args.weights),
        "weights_sha256": sha256(args.weights),
        "line": str(args.line),
        "stride": args.stride,
        "imgsz": args.imgsz,
        "videos": videos,
        "environment": environment(),
    }
    out_dir = args.out / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "counting.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out_dir / 'counting.json'}")


if __name__ == "__main__":
    main()

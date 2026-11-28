"""Count people who cross a line in a video. The output is counts, nothing else.

    python -m src.count_video --video clip.mp4 --line config/line.yaml
    python -m src.count_video --video data/raw/MOT17/train/MOT17-09-FRCNN/img1 --fps 30 \\
        --line config/lines/MOT17-09.yaml --out results/counting/MOT17-09.json
    python -m src.count_video --video clip.mp4 --line config/line.yaml --blur --save-video demo.mp4

Detection (YOLO) and tracking (ByteTrack, config/bytetrack.yaml) give each person a track id
from frame to frame; the line counter (src/counting/line.py) turns each track's side changes into
"in" and "out".

Privacy by design (docs/concepts.md):
- The JSON holds counts, crossing times and anonymous track ids (numbers that only live for
  one run). No image, no crop, no box coordinates.
- Frames are not stored. `--save-video` exists for a demo and refuses to run without `--blur`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.counting.config import LineConfig, load_line_config
from src.counting.line import LineCounter, anchor_point, per_window
from src.privacy import blur_boxes


def video_fps(source: Path, given: float | None) -> float:
    if given:
        return given
    if source.is_file():
        import cv2

        capture = cv2.VideoCapture(str(source))
        fps = capture.get(cv2.CAP_PROP_FPS)
        capture.release()
        if fps and fps > 0:
            return float(fps)
    return 30.0


def count(
    source: Path,
    line_config: LineConfig,
    weights: str = "weights/yolo26n.pt",
    tracker: str = "config/bytetrack.yaml",
    conf: float = 0.1,
    imgsz: int = 640,
    device: str = "cpu",
    fps: float | None = None,
    blur: bool = False,
    save_video: Path | None = None,
    max_frames: int | None = None,
) -> dict:
    if save_video is not None and not blur:
        raise SystemExit("--save-video stores frames of people: it only runs with --blur")
    from ultralytics import YOLO

    model = YOLO(weights)
    rate = video_fps(source, fps)
    counter: LineCounter | None = None
    writer = None
    frames = 0
    stream = model.track(
        source=str(source), stream=True, persist=True, tracker=tracker, conf=conf, imgsz=imgsz,
        classes=[0], device=device, verbose=False,
    )  # fmt: skip
    for index, result in enumerate(stream):
        if max_frames is not None and index >= max_frames:
            break
        height, width = result.orig_shape
        if counter is None:
            line = line_config.to_line(width, height)
            counter = LineCounter(line, forget_after=line_config.forget_after_frames)
        boxes = result.boxes
        tracks = []
        if boxes is not None and boxes.id is not None:
            for track_id, box in zip(boxes.id.int().tolist(), boxes.xyxy.tolist(), strict=True):
                tracks.append((track_id, anchor_point(tuple(box), line_config.anchor)))
        counter.update_frame(index, tracks)
        frames = index + 1
        if save_video is not None:
            writer = _write_frame(writer, save_video, result, counter, rate)
    if writer is not None:
        writer.release()
    if counter is None:
        raise SystemExit(f"no frames read from {source}")
    return {
        "source": source.name,
        "frames": frames,
        "fps": rate,
        "counts": counter.counts,
        "per_minute": per_window(counter.crossings, rate, 60.0),
        "crossings": [
            {"frame": c.frame, "track_id": c.track_id, "direction": c.direction}
            for c in counter.crossings
        ],
        "settings": {
            "weights": Path(weights).name,
            "tracker": Path(tracker).name,
            "conf": conf,
            "imgsz": imgsz,
            "line": _line_dict(line_config),
        },  # fmt: skip
    }


def _line_dict(config: LineConfig) -> dict:
    return {"start": list(config.start), "end": list(config.end), "band": config.band,
            "in_side": config.in_side, "anchor": config.anchor}  # fmt: skip


def _write_frame(writer, path: Path, result, counter: LineCounter, fps: float):  # noqa: ANN001
    """One demo frame: people pixelated, the line drawn, the counts written. Boxes are not drawn."""
    import cv2

    boxes = result.boxes.xyxy.tolist() if result.boxes is not None else []
    frame = blur_boxes(result.orig_img, boxes)
    line = counter.line
    start = tuple(int(v) for v in line.start)
    end = tuple(int(v) for v in line.end)
    cv2.line(frame, start, end, (0, 255, 255), 3)
    counts = counter.counts
    text = f"in {counts['in']}  out {counts['out']}"
    cv2.putText(frame, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 6)
    cv2.putText(frame, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 2)
    if writer is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        height, width = frame.shape[:2]
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    writer.write(frame)
    return writer


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", type=Path, required=True, help="video file or folder of frames")
    parser.add_argument("--line", type=Path, default=Path("config/line.yaml"))
    parser.add_argument("--weights", default="weights/yolo26n.pt")
    parser.add_argument("--tracker", default="config/bytetrack.yaml")
    parser.add_argument(
        "--conf", type=float, default=0.1, help="lowest box score given to the tracker"
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fps", type=float, default=None, help="needed for a folder of frames")
    parser.add_argument("--blur", action="store_true", help="pixelate people in a saved video")
    parser.add_argument("--save-video", type=Path, default=None, help="demo video; needs --blur")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None, help="write the JSON here")
    args = parser.parse_args(argv)
    result = count(
        args.video, load_line_config(args.line), args.weights, args.tracker, args.conf,
        args.imgsz, args.device, args.fps, args.blur, args.save_video, args.max_frames,
    )  # fmt: skip
    text = json.dumps(result, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    sys.stdout.write(text + "\n")


if __name__ == "__main__":
    main()

"""Take every Nth frame of a video, for labelling.

    python -m src.data.extract_frames --video data/own/videos/clip1.mp4 --every 10 --max 60

Writes `data/own/frames/clip1/clip1_000120.jpg` (the number is the frame index in the video).
The frames show real people, so they stay in `data/`, which git ignores. Only a few blurred
frames are ever committed, as test fixtures (docs/labelling_guide.md).

Why every Nth frame and not all: at 30 fps two frames next to each other are nearly the same
picture. Labelling both costs twice the time and teaches the model almost nothing new. One
frame every 10 (every third of a second) still catches each step of a person walking through.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def extract(video: Path, out_root: Path, every: int, max_frames: int | None = None) -> list[Path]:
    import cv2

    if every < 1:
        raise ValueError("every must be at least 1")
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise SystemExit(f"cannot open {video}")
    clip = video.stem
    out_dir = out_root / clip
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok or (max_frames is not None and len(written) >= max_frames):
            break
        if index % every == 0:
            path = out_dir / f"{clip}_{index:06d}.jpg"
            cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            written.append(path)
        index += 1
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    (out_dir / "extract_info.json").write_text(json.dumps({
        "video": video.name, "every": every, "fps": fps, "frames_read": index,
        "frames_written": len(written),
    }, indent=2), encoding="utf-8")  # fmt: skip
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/own/frames"))
    parser.add_argument("--every", type=int, default=10)
    parser.add_argument("--max", type=int, default=None, help="stop after this many frames")
    args = parser.parse_args()
    written = extract(args.video, args.out, args.every, args.max)
    print(f"{len(written)} frames in {args.out / args.video.stem}")


if __name__ == "__main__":
    main()

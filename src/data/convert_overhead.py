"""Overhead fisheye datasets (CEPDOF, WEPDTOF, same format) to YOLO labels, split by video.

    python -m src.data.convert_overhead --root data/raw/CEPDOF --out data/overhead_yolo \\
        --test Lunch2 High_activity --val Lunch3 --stride 5

The format (as read by the authors' own code, github.com/duanzhiihao/RAPiD):
- images: `<root>/<video>/<file_name>`; labels: `<root>/annotations/<video>.json`, COCO-like
- each box is `[cx, cy, w, h, angle]` in pixels and degrees: the box is turned clockwise by
  `angle` from upright, with `w < h`; each person has a `person_id` kept across frames.

YOLO detects upright boxes only, so each turned box becomes the smallest upright box around it.
That box is looser than the person, most of all near the edge of a fisheye image where people
lie at 45 degrees: mAP50-95, which rewards tight boxes, is lower for it than mAP50
(docs/decisions.md D-12).

Licence: CEPDOF and WEPDTOF "may be used for non-commercial purposes" (vip.bu.edu); cite the
RAPiD paper (CEPDOF) or the WEPDTOF paper (WACV 2022). Never committed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from src.data.checks import check_dataset


@dataclass(frozen=True)
class RotatedBox:
    cx: float
    cy: float
    w: float
    h: float
    angle: float  # degrees, clockwise from upright


def upright_envelope(box: RotatedBox) -> tuple[float, float, float, float]:
    """The smallest upright box (x1, y1, x2, y2) that contains the turned box."""
    theta = math.radians(box.angle)
    cos, sin = abs(math.cos(theta)), abs(math.sin(theta))
    half_w = (box.w * cos + box.h * sin) / 2
    half_h = (box.w * sin + box.h * cos) / 2
    return (box.cx - half_w, box.cy - half_h, box.cx + half_w, box.cy + half_h)


def to_yolo_line(corners: tuple[float, float, float, float], width: int, height: int,
                 min_box_px: float = 2.0) -> str | None:  # fmt: skip
    x1, y1, x2, y2 = corners
    x1, y1 = max(0.0, x1), max(0.0, y1)
    x2, y2 = min(float(width), x2), min(float(height), y2)
    w, h = x2 - x1, y2 - y1
    if w < min_box_px or h < min_box_px:
        return None
    return (f"0 {(x1 + w / 2) / width:.6f} {(y1 + h / 2) / height:.6f} "
            f"{w / width:.6f} {h / height:.6f}")  # fmt: skip


def mac_metadata(path: Path) -> bool:
    """Files a Mac adds to a zip: `__MACOSX/` folders and `._name` copies. Not data."""
    return "__MACOSX" in path.parts or any(part.startswith("._") for part in path.parts)


def find_videos(root: Path) -> dict[str, Path]:
    """Video name -> its annotation file, for every annotations/*.json under root."""
    files = sorted(p for p in root.rglob("annotations/*.json") if not mac_metadata(p))
    if not files:
        raise SystemExit(f"no annotations/*.json under {root}")
    return {path.stem: path for path in files}


def image_folder(root: Path, annotation: Path, video: str) -> Path:
    for candidate in (annotation.parent.parent / video, root / video):
        if candidate.is_dir():
            return candidate
    matches = [p for p in root.rglob(video) if p.is_dir() and not mac_metadata(p)]
    if not matches:
        raise SystemExit(f"no image folder for video {video} under {root}")
    return matches[0]


def read_video(annotation: Path) -> tuple[list[dict], dict[int, list[dict]]]:
    data = json.loads(annotation.read_text(encoding="utf-8"))
    images = sorted(data["images"], key=lambda im: (im["file_name"], im["id"]))
    by_image: dict[int, list[dict]] = {}
    for ann in data["annotations"]:
        by_image.setdefault(ann["image_id"], []).append(ann)
    return images, by_image


def image_size(image: dict, path: Path) -> tuple[int, int]:
    """Width and height from the annotation file, or from the image when the file has none."""
    if image.get("width") and image.get("height"):
        return int(image["width"]), int(image["height"])
    from PIL import Image

    with Image.open(path) as opened:
        return opened.size


def _place(source: Path, target: Path, link: bool) -> None:
    if target.exists() or target.is_symlink():
        target.unlink()
    if link:
        os.symlink(source.resolve(), target)
    else:
        shutil.copy2(source, target)


def convert(root: Path, out: Path, splits: dict[str, list[str]], stride: int = 1,
            link: bool = True) -> dict:  # fmt: skip
    if stride < 1:
        raise ValueError("stride must be at least 1")
    videos = find_videos(root)
    named = [v for vs in splits.values() for v in vs]
    unknown = sorted(set(named) - set(videos))
    if unknown:
        raise SystemExit(f"unknown videos {unknown}; found {sorted(videos)}")
    if len(named) != len(set(named)):
        raise SystemExit("a video is named in more than one split")
    summary: dict = {"stride": stride, "videos": {}}
    for split, names in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for video in names:
            folder = image_folder(root, videos[video], video)
            images, by_image = read_video(videos[video])
            stats: Counter[str] = Counter()
            for index, image in enumerate(images):
                if index % stride:
                    continue
                source = folder / image["file_name"]
                if not source.exists():
                    stats["missing_images"] += 1
                    continue
                width, height = image_size(image, source)
                lines = []
                for ann in by_image.get(image["id"], []):
                    stats["boxes"] += 1
                    box = RotatedBox(*ann["bbox"][:5]) if len(ann["bbox"]) >= 5 else None
                    if box is None:
                        stats["dropped_not_rotated"] += 1
                        continue
                    line = to_yolo_line(upright_envelope(box), width, height)
                    if line is None:
                        stats["dropped_too_small"] += 1
                        continue
                    lines.append(line)
                name = f"{video}_{index:06d}{source.suffix.lower()}"
                _place(source, out / "images" / split / name, link)
                (out / "labels" / split / f"{Path(name).stem}.txt").write_text(
                    "".join(line + "\n" for line in lines), encoding="utf-8"
                )
                stats["images"] += 1
                stats["kept_boxes"] += len(lines)
            summary["videos"][video] = {"split": split, **stats}
    (out / "dataset.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: person\n",
        encoding="utf-8",
    )
    (out / "conversion_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def combined_yaml(mot17: Path, overhead: Path, out: Path) -> Path:
    """Training data for "fine-tuned + overhead": MOT17 train and val with the overhead ones."""
    text = (
        "train:\n"
        f"  - {(mot17 / 'images' / 'train').resolve()}\n"
        f"  - {(overhead / 'images' / 'train').resolve()}\n"
        "val:\n"
        f"  - {(mot17 / 'images' / 'val').resolve()}\n"
        f"  - {(overhead / 'images' / 'val').resolve()}\n"
        "names:\n  0: person\n"
    )
    out.write_text(text, encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/overhead_yolo"))
    parser.add_argument("--test", nargs="+", default=[])
    parser.add_argument("--val", nargs="*", default=[])
    parser.add_argument("--train", nargs="*", default=None,
                        help="default: every video not in test or val")  # fmt: skip
    parser.add_argument("--stride", type=int, default=1, help="keep every Nth frame")
    parser.add_argument("--mot17", type=Path, default=None, help="also write the combined yaml")
    parser.add_argument("--list", action="store_true", help="only list the videos found")
    args = parser.parse_args()
    videos = find_videos(args.root)
    if args.list:
        print("\n".join(sorted(videos)))
        return
    if not args.test:
        parser.error("--test needs at least one video (see --list)")
    train = args.train if args.train is not None else [
        v for v in sorted(videos) if v not in args.test and v not in args.val
    ]  # fmt: skip
    splits = {"train": train, "val": args.val, "test": args.test}
    summary = convert(args.root, args.out, splits, args.stride)
    problems = [p for p in check_dataset(args.out) if "no images" not in p]  # empty splits allowed
    if problems:
        raise SystemExit("converted data failed the checks:\n" + "\n".join(problems[:20]))
    if args.mot17:
        print(f"combined: {combined_yaml(args.mot17, args.out, args.out / 'combined.yaml')}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

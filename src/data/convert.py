"""MOT17 ground truth to YOLO detection labels, person class only, split by sequence.

    python -m src.data.convert --config config/data_mot17.yaml

MOT17 `gt/gt.txt` has one line per box:

    frame, track_id, left, top, width, height, consider_flag, class_id, visibility

- `left, top, width, height` are pixels, 1-based (the top left pixel is 1, 1).
- `visibility` is the share of the person that is not hidden, from 0 to 1.
- `class_id`: 1 pedestrian, 2 person on vehicle, 7 static person, and others for cars,
  occluders and distractors.

YOLO wants one text file per image, one line per box: `class cx cy w h`, each value divided by
the image width or height so it is between 0 and 1.

The rules for which boxes are kept are in config/data_mot17.yaml and docs/decisions.md (D-03).
"""

from __future__ import annotations

import argparse
import configparser
import json
import os
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from src.config import DataConfig, load_data_config


@dataclass(frozen=True)
class GtBox:
    frame: int
    track_id: int
    left: float
    top: float
    width: float
    height: float
    flag: int
    class_id: int
    visibility: float


@dataclass(frozen=True)
class YoloBox:
    cx: float
    cy: float
    w: float
    h: float

    def line(self, class_index: int = 0) -> str:
        return f"{class_index} {self.cx:.6f} {self.cy:.6f} {self.w:.6f} {self.h:.6f}"


def parse_gt_line(line: str) -> GtBox:
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 9:
        raise ValueError(f"expected 9 values, got {len(parts)}: {line!r}")
    return GtBox(
        frame=int(parts[0]),
        track_id=int(parts[1]),
        left=float(parts[2]),
        top=float(parts[3]),
        width=float(parts[4]),
        height=float(parts[5]),
        flag=int(float(parts[6])),
        class_id=int(float(parts[7])),
        visibility=float(parts[8]),
    )


def read_gt(path: Path) -> list[GtBox]:
    with open(path, encoding="utf-8") as handle:
        return [parse_gt_line(line) for line in handle if line.strip()]


def keep_box(box: GtBox, person_classes: tuple[int, ...], min_visibility: float) -> bool:
    """The filter rule (D-03): a person class, and visible enough to be seen."""
    return box.class_id in person_classes and box.visibility >= min_visibility


def to_yolo(box: GtBox, image_w: int, image_h: int, min_box_px: float) -> YoloBox | None:
    """Clip a MOT box to the image and normalise it. None when too little of it is left.

    MOT boxes may reach outside the image (a person half out of the frame). YOLO labels must
    stay inside [0, 1], so the box is clipped first. MOT coordinates are 1-based: the pixel
    column `left` = 1 is the first column, which is x = 0 in a 0-based image.
    """
    x1 = max(0.0, box.left - 1.0)
    y1 = max(0.0, box.top - 1.0)
    x2 = min(float(image_w), box.left - 1.0 + box.width)
    y2 = min(float(image_h), box.top - 1.0 + box.height)
    w, h = x2 - x1, y2 - y1
    if w < min_box_px or h < min_box_px:
        return None
    return YoloBox(
        cx=(x1 + w / 2) / image_w,
        cy=(y1 + h / 2) / image_h,
        w=w / image_w,
        h=h / image_h,
    )


@dataclass(frozen=True)
class SequenceInfo:
    name: str  # e.g. MOT17-09 (without the detector suffix)
    folder: Path
    image_dir: Path
    width: int
    height: int
    length: int
    frame_rate: float
    image_ext: str


def read_seqinfo(folder: Path) -> SequenceInfo:
    parser = configparser.ConfigParser()
    parser.read(folder / "seqinfo.ini")
    section = parser["Sequence"]
    full_name = section["name"]  # MOT17-09-FRCNN
    name = "-".join(full_name.split("-")[:2])
    return SequenceInfo(
        name=name,
        folder=folder,
        image_dir=folder / section.get("imDir", "img1"),
        width=int(section["imWidth"]),
        height=int(section["imHeight"]),
        length=int(section["seqLength"]),
        frame_rate=float(section["frameRate"]),
        image_ext=section.get("imExt", ".jpg"),
    )


def find_sequence(raw_dir: Path, name: str, detector_copy: str) -> Path:
    folder = raw_dir / f"{name}-{detector_copy}"
    if not (folder / "seqinfo.ini").exists():
        raise FileNotFoundError(f"{folder} not found: run src/data/download.py first")
    return folder


def image_name(sequence: str, frame: int, ext: str) -> str:
    """One flat folder per split, so the sequence goes into the file name: MOT17-09_000001.jpg."""
    return f"{sequence}_{frame:06d}{ext}"


def _place_image(source: Path, target: Path, link: bool) -> None:
    if target.exists() or target.is_symlink():
        target.unlink()
    if link:
        os.symlink(source.resolve(), target)
    else:
        shutil.copy2(source, target)


def convert_sequence(info: SequenceInfo, split: str, config: DataConfig) -> dict[str, int]:
    images_out = config.out_dir / "images" / split
    labels_out = config.out_dir / "labels" / split
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)

    by_frame: dict[int, list[YoloBox]] = {frame: [] for frame in range(1, info.length + 1)}
    stats: Counter[str] = Counter()
    for box in read_gt(info.folder / "gt" / "gt.txt"):
        stats["gt_boxes"] += 1
        if not keep_box(box, config.person_classes, config.min_visibility):
            reason = "not_person" if box.class_id not in config.person_classes else "low_visibility"
            stats[f"dropped_{reason}"] += 1
            continue
        yolo = to_yolo(box, info.width, info.height, config.min_box_px)
        if yolo is None:
            stats["dropped_too_small"] += 1
            continue
        by_frame.setdefault(box.frame, []).append(yolo)
        stats["kept_boxes"] += 1

    for frame, boxes in sorted(by_frame.items()):
        source = info.image_dir / f"{frame:06d}{info.image_ext}"
        if not source.exists():
            stats["missing_images"] += 1
            continue
        name = image_name(info.name, frame, info.image_ext)
        _place_image(source, images_out / name, config.link_images)
        # An empty label file is how YOLO says "no person here", which is real information.
        label_path = labels_out / (Path(name).stem + ".txt")
        label_path.write_text("".join(b.line() + "\n" for b in boxes), encoding="utf-8")
        stats["images"] += 1
    return dict(stats)


def write_dataset_yaml(config: DataConfig) -> Path:
    path = config.out_dir / "dataset.yaml"
    lines = [
        f"path: {config.out_dir.resolve()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
        "  0: person",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def convert(config: DataConfig) -> dict[str, object]:
    summary: dict[str, object] = {
        "rule": {
            "person_classes": list(config.person_classes),
            "min_visibility": config.min_visibility,
            "min_box_px": config.min_box_px,
        },
        "sequences": {},
    }
    for split, sequences in config.splits.items():
        for name in sequences:
            info = read_seqinfo(find_sequence(config.raw_dir, name, config.detector_copy))
            stats = convert_sequence(info, split, config)
            summary["sequences"][name] = {
                "split": split,
                "width": info.width,  # type: ignore[index]
                "height": info.height,
                "fps": info.frame_rate,
                **stats,
            }
    write_dataset_yaml(config)
    (config.out_dir / "conversion_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="config/data_mot17.yaml")
    args = parser.parse_args()
    summary = convert(load_data_config(args.config))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

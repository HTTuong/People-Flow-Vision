"""Labels exported from Label Studio ("YOLO" export) into this project's YOLO layout.

    python -m src.data.import_labels --export data/own/labelstudio_export \\
        --frames data/own/frames --out data/own_yolo \\
        --train clip1 clip2 --val clip3 --test clip4

Label Studio puts a short id in front of each uploaded file name (`3f2a9c1e-clip1_000120.jpg`);
it is removed, so a label finds its frame again. The split is by clip, never by frame, for the
same reason as MOT17 (docs/decisions.md D-02): frames of one clip are near copies.

Checks on the way in:
- the export has exactly one class, and it is called "person";
- every label belongs to a frame that exists, and every frame of a labelled clip has a label;
- each clip is in one split.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

from src.data.checks import check_dataset, sequence_of

PREFIX = re.compile(r"^[0-9a-f]{8}-")


def original_name(exported: str) -> str:
    return PREFIX.sub("", exported)


def read_classes(export: Path) -> list[str]:
    classes = export / "classes.txt"
    if not classes.exists():
        raise SystemExit(f"{classes} not found: export with the YOLO format")
    return [line.strip() for line in classes.read_text().splitlines() if line.strip()]


def import_labels(
    export: Path, frames_root: Path, out: Path, splits: dict[str, list[str]]
) -> dict[str, int]:
    names = read_classes(export)
    if names != ["person"]:
        raise SystemExit(f"expected one class 'person', the export has {names}")
    clip_split = {clip: split for split, clips in splits.items() for clip in clips}
    if len(clip_split) != sum(len(c) for c in splits.values()):
        raise SystemExit("a clip is named in more than one split")

    labels = {original_name(p.stem): p for p in (export / "labels").glob("*.txt")}
    stats = {"images": 0, "boxes": 0, "skipped_clips": 0}
    seen_clips: set[str] = set()
    for stem, label in sorted(labels.items()):
        clip = sequence_of(stem + ".jpg")
        if clip not in clip_split:
            stats["skipped_clips"] += 1
            continue
        frame = frames_root / clip / f"{stem}.jpg"
        if not frame.exists():
            raise SystemExit(f"label {label.name} has no frame {frame}")
        split = clip_split[clip]
        for kind in ("images", "labels"):
            (out / kind / split).mkdir(parents=True, exist_ok=True)
        shutil.copy2(frame, out / "images" / split / frame.name)
        text = label.read_text(encoding="utf-8")
        (out / "labels" / split / f"{stem}.txt").write_text(text, encoding="utf-8")
        stats["images"] += 1
        stats["boxes"] += sum(1 for line in text.splitlines() if line.strip())
        seen_clips.add(clip)
    missing = sorted(set(clip_split) - seen_clips)
    if missing:
        raise SystemExit(f"no labels found for clips {missing}")
    # Frames of a labelled clip that have no label file: the labeller skipped them.
    for clip in seen_clips:
        unlabelled = [
            p.name for p in (frames_root / clip).glob("*.jpg")
            if p.stem not in labels and original_name(p.stem) not in labels
        ]  # fmt: skip
        if unlabelled:
            raise SystemExit(
                f"{clip}: {len(unlabelled)} frames have no label, e.g. {unlabelled[0]}"
            )
    (out / "dataset.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: person\n",
        encoding="utf-8",
    )
    problems = check_dataset(out)
    if problems:
        raise SystemExit("imported data failed the checks:\n" + "\n".join(problems[:20]))
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--frames", type=Path, default=Path("data/own/frames"))
    parser.add_argument("--out", type=Path, default=Path("data/own_yolo"))
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--val", nargs="+", required=True)
    parser.add_argument("--test", nargs="+", required=True)
    args = parser.parse_args()
    splits = {"train": args.train, "val": args.val, "test": args.test}
    print(json.dumps(import_labels(args.export, args.frames, args.out, splits), indent=2))


if __name__ == "__main__":
    main()

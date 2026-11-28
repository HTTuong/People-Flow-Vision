"""Checks a YOLO dataset before anyone trains on it or trusts a number from it.

    python -m src.data.checks --data data/mot17_yolo --config config/data_mot17.yaml

Returns a list of problems; an empty list means the dataset passed. Used by the data tests, by
the Colab notebook before training, and by hand after a conversion.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.config import DataConfig, load_data_config

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def sequence_of(image_name: str) -> str:
    """MOT17-09_000001.jpg -> MOT17-09; own_clip1_000120.jpg -> own_clip1."""
    return Path(image_name).stem.rsplit("_", 1)[0]


def check_label_file(path: Path) -> list[str]:
    problems: list[str] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        where = f"{path.name}:{number}"
        parts = line.split()
        if len(parts) != 5:
            problems.append(f"{where}: expected 5 values, got {len(parts)}")
            continue
        try:
            cls, cx, cy, w, h = int(parts[0]), *(float(v) for v in parts[1:])
        except ValueError:
            problems.append(f"{where}: not numbers: {line!r}")
            continue
        if cls != 0:
            problems.append(f"{where}: class {cls}, only 0 (person) exists")
        if not all(0.0 <= v <= 1.0 for v in (cx, cy, w, h)):
            problems.append(f"{where}: a value outside [0, 1]")
        if w <= 0 or h <= 0:
            problems.append(f"{where}: degenerate box (w={w}, h={h})")
        # A box must also stay inside the image, not only its centre.
        eps = 1e-6
        if cx - w / 2 < -eps or cx + w / 2 > 1 + eps or cy - h / 2 < -eps or cy + h / 2 > 1 + eps:
            problems.append(f"{where}: box reaches outside the image")
    return problems


def check_dataset(root: Path, config: DataConfig | None = None) -> list[str]:
    problems: list[str] = []
    seen_images: dict[str, str] = {}
    seen_sequences: dict[str, str] = {}
    for split in ("train", "val", "test"):
        image_dir, label_dir = root / "images" / split, root / "labels" / split
        if not image_dir.is_dir():
            problems.append(f"{split}: no images folder")
            continue
        images = {p.stem: p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS}
        labels = {p.stem: p for p in label_dir.glob("*.txt")} if label_dir.is_dir() else {}
        if not images:
            problems.append(f"{split}: no images")
        for stem in sorted(images.keys() - labels.keys()):
            problems.append(f"{split}/{stem}: image without a label file")
        for stem in sorted(labels.keys() - images.keys()):
            problems.append(f"{split}/{stem}: label file without an image")
        for stem, path in sorted(images.items()):
            if stem in seen_images:
                problems.append(f"{stem}: in both '{seen_images[stem]}' and '{split}'")
            seen_images[stem] = split
            sequence = sequence_of(path.name)
            if seen_sequences.setdefault(sequence, split) != split:
                problems.append(
                    f"sequence {sequence} is in both '{seen_sequences[sequence]}' and '{split}'"
                )
            if not path.exists():  # a symlink to a file that is gone
                problems.append(f"{split}/{path.name}: broken image link")
        for path in sorted(labels.values()):
            problems.extend(f"{split}/{p}" for p in check_label_file(path))
    if config is not None:
        for split, sequences in config.splits.items():
            for sequence in sequences:
                if seen_sequences.get(sequence) != split:
                    found = seen_sequences.get(sequence, "nowhere")
                    problems.append(f"sequence {sequence} should be in '{split}', found {found}")
    # Duplicates are reported once per stem and sequence; keep the list short to read.
    return list(dict.fromkeys(problems))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data/mot17_yolo"))
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    config = load_data_config(args.config) if args.config else None
    problems = check_dataset(args.data, config)
    for problem in problems[:50]:
        print(problem)
    print(f"{len(problems)} problem(s)" if problems else "dataset OK")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()

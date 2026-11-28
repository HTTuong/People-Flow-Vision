"""Ground-truth line crossings from MOT17 track ids, to check the counter against.

    python -m src.counting.gt_crossings --sequence data/raw/MOT17/train/MOT17-09-FRCNN \\
        --line config/lines/MOT17-09.yaml

MOT17 gives every person one id for the whole video, drawn by people, not by a tracker. Feeding
those boxes through the same LineCounter as the model's tracks gives the crossings a perfect
detector and tracker would count. The difference between the two is the error of detection plus
tracking, with the line and the counting rule held equal.

Every person box is used here, whatever its visibility: a person hidden behind another one is
still walking, and their track should cross the line where they really cross it.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from src.counting.config import LineConfig, load_line_config
from src.counting.line import LineCounter, anchor_point
from src.data.convert import read_gt, read_seqinfo

PERSON_CLASSES = (1, 2, 7)


def gt_crossings(sequence: Path, line_config: LineConfig) -> dict:
    info = read_seqinfo(sequence)
    line = line_config.to_line(info.width, info.height)
    counter = LineCounter(line, forget_after=line_config.forget_after_frames)
    by_frame: dict[int, list[tuple[int, tuple[float, float]]]] = defaultdict(list)
    for box in read_gt(sequence / "gt" / "gt.txt"):
        if box.class_id not in PERSON_CLASSES:
            continue
        x1, y1 = box.left - 1, box.top - 1
        corners = (x1, y1, x1 + box.width, y1 + box.height)
        by_frame[box.frame].append((box.track_id, anchor_point(corners, line_config.anchor)))
    # Frames are 1-based in MOT17; the model's stream counts from 0. Same offset everywhere.
    for frame in range(1, info.length + 1):
        counter.update_frame(frame - 1, by_frame.get(frame, []))
    return {
        "source": info.name,
        "frames": info.length,
        "fps": info.frame_rate,
        "counts": counter.counts,
        "crossings": [
            {"frame": c.frame, "track_id": c.track_id, "direction": c.direction}
            for c in counter.crossings
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sequence", type=Path, required=True)
    parser.add_argument("--line", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(gt_crossings(args.sequence, load_line_config(args.line)), indent=2))


if __name__ == "__main__":
    main()

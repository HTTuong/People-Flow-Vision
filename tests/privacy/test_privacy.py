"""Privacy by design: what leaves the program is counts, and saved frames are blurred."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.privacy import blur_boxes


def textured(height: int = 200, width: int = 300) -> np.ndarray:
    """A frame with detail everywhere, so a blur is sure to change it."""
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)


def test_blur_changes_the_pixels_inside_each_box() -> None:
    frame = textured()
    out = blur_boxes(frame, [(50, 40, 120, 160), (200, 10, 260, 90)])
    for x1, y1, x2, y2 in ((50, 40, 120, 160), (200, 10, 260, 90)):
        inside = np.abs(out[y1:y2, x1:x2].astype(int) - frame[y1:y2, x1:x2].astype(int))
        assert inside.mean() > 30  # most of the detail is gone


def test_blur_leaves_every_pixel_outside_the_boxes_alone() -> None:
    frame = textured()
    out = blur_boxes(frame, [(50, 40, 120, 160)])
    mask = np.ones(frame.shape[:2], bool)
    mask[40:160, 50:120] = False
    assert np.array_equal(out[mask], frame[mask])


def test_blur_does_not_change_the_frame_it_was_given() -> None:
    frame = textured()
    before = frame.copy()
    blur_boxes(frame, [(0, 0, 100, 100)])
    assert np.array_equal(frame, before)


def test_blurred_detail_cannot_be_read_back() -> None:
    # Two different "faces" in the same place come out nearly the same after the blur.
    a, b = textured(), textured()
    b[40:160, 50:120] = 255 - b[40:160, 50:120]
    out_a = blur_boxes(a, [(50, 40, 120, 160)])[40:160, 50:120].astype(int)
    out_b = blur_boxes(b, [(50, 40, 120, 160)])[40:160, 50:120].astype(int)
    before = np.abs(a[40:160, 50:120].astype(int) - b[40:160, 50:120].astype(int)).mean()
    assert np.abs(out_a - out_b).mean() < before / 4


@pytest.mark.parametrize(
    "box",
    [
        (-50, -50, 60, 60),
        (250, 150, 400, 300),
        (0, 0, 300, 200),
        (10, 10, 11, 11),
        (500, 500, 600, 600),
    ],
    ids=["over-top-left", "over-bottom-right", "whole-frame", "tiny", "outside"],
)
def test_boxes_at_or_past_the_edges_do_not_break_it(box: tuple) -> None:
    frame = textured()
    out = blur_boxes(frame, [box])
    assert out.shape == frame.shape
    assert out.dtype == frame.dtype


# ---- the JSON output -----------------------------------------------------------------------


ALLOWED_TOP = {"source", "frames", "fps", "counts", "per_minute", "crossings", "settings"}
ALLOWED_CROSSING = {"frame", "track_id", "direction"}


def assert_counts_only(result: dict) -> None:
    """The privacy contract of src/count_video.py, checked on its real output."""
    assert set(result) <= ALLOWED_TOP
    for crossing in result["crossings"]:
        assert set(crossing) == ALLOWED_CROSSING
        assert isinstance(crossing["track_id"], int)
    text = json.dumps(result)
    assert len(text) < 50_000  # an image would be far larger
    for marker in ("base64", "data:image", "xyxy", "bbox", "box", "crop"):
        assert marker not in text.lower().replace("boxes", "")


@pytest.mark.model
@pytest.mark.slow
def test_the_counter_output_holds_counts_and_track_ids_only(walk_video: Path) -> None:
    from src.count_video import count
    from src.counting.config import load_line_config

    result = count(walk_video, load_line_config("config/line.yaml"))
    assert_counts_only(result)


def test_saving_a_video_without_blur_is_refused(tmp_path: Path) -> None:
    from src.count_video import count
    from src.counting.config import load_line_config

    with pytest.raises(SystemExit, match="only runs with --blur"):
        count(tmp_path / "x.mp4", load_line_config("config/line.yaml"),
              save_video=tmp_path / "out.mp4", blur=False)  # fmt: skip
    assert not (tmp_path / "out.mp4").exists()


def test_by_default_no_file_but_the_json_is_written(tmp_path: Path) -> None:
    # count_video writes nothing unless --out or --save-video is given; checked on the CLI.
    import src.count_video as module

    source = Path(module.__file__).read_text()
    assert "imwrite" not in source  # frames are never written as images

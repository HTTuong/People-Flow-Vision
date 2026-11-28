"""Hiding people in frames that are saved, for a demo video. Nothing is saved by default.

Pixelation first, then a blur: pixelation removes the detail a face or a logo needs; the blur
hides the blocky edges. It hides who a person is from a casual viewer. It does not make a video
anonymous in a legal sense: body shape, clothes and context can still identify someone, and a
person the detector misses is not hidden at all (docs/concepts.md, privacy by design).
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

Box = tuple[float, float, float, float]


def blur_boxes(frame: np.ndarray, boxes: Iterable[Box], blocks: int = 8) -> np.ndarray:
    """A copy of `frame` with every box (x1, y1, x2, y2 in pixels) pixelated and blurred."""
    import cv2

    out = frame.copy()
    height, width = frame.shape[:2]
    for x1, y1, x2, y2 in boxes:
        left, top = max(0, int(x1)), max(0, int(y1))
        right, bottom = min(width, int(np.ceil(x2))), min(height, int(np.ceil(y2)))
        if right - left < 2 or bottom - top < 2:
            continue
        w, h = right - left, bottom - top
        # About `blocks` blocks across the box, and as many down as its shape needs.
        small_w = max(1, min(blocks, w))
        small_h = max(1, min(h, round(small_w * h / w)))
        region = out[top:bottom, left:right]
        small = cv2.resize(region, (small_w, small_h), interpolation=cv2.INTER_AREA)
        pixelated = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        kernel = max(3, (min(w, h) // 4) | 1)  # odd, as GaussianBlur needs
        out[top:bottom, left:right] = cv2.GaussianBlur(pixelated, (kernel, kernel), 0)
    return out

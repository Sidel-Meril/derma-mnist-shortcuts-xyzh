"""Overlay random letters and digits."""

from __future__ import annotations

import cv2
import numpy as np

from generator._image import batch, level, restore

_COUNTS = (2, 4, 6, 10, 15)
_ALPHABET = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")


def apply(
    images: np.ndarray,
    severity: int = 1,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    stack, single = batch(images)
    draw = rng or np.random.default_rng(0)
    count = level(severity, _COUNTS)
    out = stack.copy()
    for image in out:
        height, width = image.shape[:2]
        y0 = min(20, height)
        for _ in range(count):
            char = str(draw.choice(_ALPHABET))
            x = int(draw.integers(0, width))
            y = int(draw.integers(y0, height + 1)) if height > y0 else height
            color = tuple(int(channel) for channel in draw.integers(0, 256, size=3))
            cv2.putText(
                image,
                char,
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                float(draw.uniform(0.4, 1.2)),
                color,
                int(draw.integers(1, 3)),
                cv2.LINE_AA,
            )
    return restore(out, single)

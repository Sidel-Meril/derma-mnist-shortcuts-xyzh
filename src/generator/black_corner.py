"""Black rectangle in one image corner."""

from __future__ import annotations

import cv2
import numpy as np

from generator._image import batch, level, restore

_SIZES = (0.10, 0.15, 0.20, 0.25, 0.30)
_CORNERS = ("top_left", "top_right", "bottom_left", "bottom_right")


def apply(
    images: np.ndarray,
    severity: int = 1,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    stack, single = batch(images)
    draw = rng or np.random.default_rng(0)
    fraction = level(severity, _SIZES)
    out = stack.copy()
    for image in out:
        height, width = image.shape[:2]
        size = int(min(height, width) * fraction)
        mask = np.ones((height, width), dtype=np.uint8)
        corner = str(draw.choice(_CORNERS))
        if corner == "top_left":
            cv2.rectangle(mask, (0, 0), (size, size), 0, thickness=-1)
        elif corner == "top_right":
            cv2.rectangle(mask, (width - size, 0), (width, size), 0, thickness=-1)
        elif corner == "bottom_left":
            cv2.rectangle(mask, (0, height - size), (size, height), 0, thickness=-1)
        else:
            cv2.rectangle(mask, (width - size, height - size), (width, height), 0, thickness=-1)
        image *= mask[:, :, None]
    return restore(out, single)

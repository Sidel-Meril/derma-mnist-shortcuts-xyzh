"""Downscale and restore with nearest-neighbor upsampling."""

from __future__ import annotations

import cv2
import numpy as np

from generator._image import batch, level, restore

_SCALES = (0.5, 0.35, 0.25, 0.15, 0.10)


def apply(
    images: np.ndarray,
    severity: int = 1,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    del rng
    stack, single = batch(images)
    scale = level(severity, _SCALES)
    pixelated: list[np.ndarray] = []
    for image in stack:
        height, width = image.shape[:2]
        small = (
            max(1, int(width * scale)),
            max(1, int(height * scale)),
        )
        reduced = cv2.resize(image, small, interpolation=cv2.INTER_LINEAR)
        pixelated.append(cv2.resize(reduced, (width, height), interpolation=cv2.INTER_NEAREST))
    return restore(np.stack(pixelated, axis=0), single)

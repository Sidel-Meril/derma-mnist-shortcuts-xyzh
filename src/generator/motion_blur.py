"""Horizontal motion blur from a line kernel."""

from __future__ import annotations

import cv2
import numpy as np

from generator._image import batch, level, restore

_SIZES = (5, 9, 13, 17, 21)


def apply(
    images: np.ndarray,
    severity: int = 1,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    del rng
    stack, single = batch(images)
    size = level(severity, _SIZES)
    kernel = np.zeros((size, size), dtype=np.float32)
    kernel[size // 2, :] = 1.0 / size
    blurred = np.stack([cv2.filter2D(image, -1, kernel) for image in stack], axis=0)
    return restore(blurred, single)

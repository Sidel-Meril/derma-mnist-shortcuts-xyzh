"""Disk blur that approximates an out-of-focus lens."""

from __future__ import annotations

import cv2
import numpy as np

from generator._image import batch, level, restore

_RADII = (2, 3, 4, 5, 6)


def _kernel(radius: int) -> np.ndarray:
    size = radius * 2 + 1
    kernel = np.zeros((size, size), dtype=np.float32)
    cv2.circle(kernel, (radius, radius), radius, 1, thickness=-1)
    kernel /= kernel.sum()
    return kernel


def apply(
    images: np.ndarray,
    severity: int = 1,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    del rng
    stack, single = batch(images)
    kernel = _kernel(level(severity, _RADII))
    blurred = np.stack([cv2.filter2D(image, -1, kernel) for image in stack], axis=0)
    return restore(blurred, single)

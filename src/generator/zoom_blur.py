"""Average a short sequence of centered zooms."""

from __future__ import annotations

import cv2
import numpy as np

from generator._image import batch, level, restore

_LEVELS = (
    np.linspace(1.00, 1.05, 5),
    np.linspace(1.00, 1.10, 8),
    np.linspace(1.00, 1.15, 10),
    np.linspace(1.00, 1.20, 12),
    np.linspace(1.00, 1.30, 15),
)


def _one(image: np.ndarray, zooms: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    total = np.zeros(image.shape, dtype=np.float32)
    for zoom in zooms:
        new_w = max(width, int(round(width * float(zoom))))
        new_h = max(height, int(round(height * float(zoom))))
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        y = (new_h - height) // 2
        x = (new_w - width) // 2
        total += resized[y : y + height, x : x + width]
    return np.clip(total / len(zooms), 0, 255).astype(np.uint8)


def apply(
    images: np.ndarray,
    severity: int = 1,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    del rng
    stack, single = batch(images)
    zooms = level(severity, _LEVELS)
    blurred = np.stack([_one(image, zooms) for image in stack], axis=0)
    return restore(blurred, single)

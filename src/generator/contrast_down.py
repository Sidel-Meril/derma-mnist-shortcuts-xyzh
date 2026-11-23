"""Pull pixels toward the per-image mean."""

from __future__ import annotations

import numpy as np

from generator._image import batch, level, restore

_FACTORS = (0.8, 0.6, 0.45, 0.3, 0.2)


def apply(
    images: np.ndarray,
    severity: int = 1,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    del rng
    stack, single = batch(images)
    factor = np.float32(level(severity, _FACTORS))
    values = stack.astype(np.float32)
    mean = values.mean(axis=(1, 2), keepdims=True)
    scaled = np.clip((values - mean) * factor + mean, 0, 255).astype(np.uint8)
    return restore(scaled, single)

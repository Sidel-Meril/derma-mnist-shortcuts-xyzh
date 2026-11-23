"""Scale pixels down to simulate underexposure."""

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
    scaled = np.clip(stack.astype(np.float32) * factor, 0, 255).astype(np.uint8)
    return restore(scaled, single)

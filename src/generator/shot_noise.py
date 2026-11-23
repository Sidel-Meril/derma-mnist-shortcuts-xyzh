"""Poisson photon noise. Smaller scales are stronger."""

from __future__ import annotations

import numpy as np

from generator._image import batch, level, restore

_SCALES = (100, 60, 30, 15, 8)


def apply(
    images: np.ndarray,
    severity: int = 1,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    stack, single = batch(images)
    draw = rng or np.random.default_rng(0)
    scale = level(severity, _SCALES)
    counts = draw.poisson(stack.astype(np.float32) / np.float32(255.0) * scale)
    noisy = np.clip(counts / scale * 255.0, 0, 255).astype(np.uint8)
    return restore(noisy, single)

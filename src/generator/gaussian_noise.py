"""Add zero-mean Gaussian noise on the 0..255 scale."""

from __future__ import annotations

import numpy as np

from generator._image import batch, level, restore

_SIGMAS = (5, 10, 20, 30, 50)


def apply(
    images: np.ndarray,
    severity: int = 1,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    stack, single = batch(images)
    draw = rng or np.random.default_rng(0)
    sigma = level(severity, _SIGMAS)
    noise = draw.normal(0, sigma, size=stack.shape)
    noisy = np.clip(stack.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return restore(noisy, single)

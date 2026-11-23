"""Multiplicative Gaussian noise."""

from __future__ import annotations

import numpy as np

from generator._image import batch, level, restore

_SIGMAS = (0.05, 0.1, 0.15, 0.2, 0.3)


def apply(
    images: np.ndarray,
    severity: int = 1,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    stack, single = batch(images)
    draw = rng or np.random.default_rng(0)
    sigma = level(severity, _SIGMAS)
    values = stack.astype(np.float32) / np.float32(255.0)
    noise = draw.normal(0, sigma, size=stack.shape)
    noisy = np.clip((values + values * noise) * 255.0, 0, 255).astype(np.uint8)
    return restore(noisy, single)

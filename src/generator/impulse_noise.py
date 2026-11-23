"""Salt-and-pepper noise."""

from __future__ import annotations

import numpy as np

from generator._image import batch, level, restore

_PROBABILITIES = (0.01, 0.02, 0.04, 0.06, 0.10)


def apply(
    images: np.ndarray,
    severity: int = 1,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    stack, single = batch(images)
    draw = rng or np.random.default_rng(0)
    probability = level(severity, _PROBABILITIES)
    out = stack.copy()
    sample = draw.random(out.shape[:3])
    out[sample < probability / 2] = 255
    pepper = (sample >= probability / 2) & (sample < probability)
    out[pepper] = 0
    return restore(out, single)

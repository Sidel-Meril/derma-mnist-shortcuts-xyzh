"""Round-trip the image through JPEG at a falling quality."""

from __future__ import annotations

import cv2
import numpy as np

from generator._image import batch, level, restore

_QUALITIES = (80, 60, 40, 25, 10)


def apply(
    images: np.ndarray,
    severity: int = 1,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    del rng
    stack, single = batch(images)
    quality = level(severity, _QUALITIES)
    encoded: list[np.ndarray] = []
    for image in stack:
        success, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not success:
            raise RuntimeError("JPEG encoding failed")
        decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if decoded is None:
            raise RuntimeError("JPEG decoding failed")
        encoded.append(decoded)
    return restore(np.stack(encoded, axis=0), single)

"""Shared checks for uint8 RGB corruption batches."""

from __future__ import annotations

import numpy as np


def level[T](severity: int, values: tuple[T, ...]) -> T:
    if severity < 1 or severity > len(values):
        raise ValueError(f"severity must be 1..{len(values)}, got {severity}")
    return values[severity - 1]


def batch(images: np.ndarray) -> tuple[np.ndarray, bool]:
    array = np.asarray(images)
    single = array.ndim == 3
    if single:
        array = array[None, ...]
    if array.ndim != 4 or array.shape[-1] != 3 or array.dtype != np.uint8:
        raise TypeError(
            f"corruptions expect uint8 RGB HWC or NHWC, got {images.shape} {images.dtype}"
        )
    return np.ascontiguousarray(array), single


def restore(images: np.ndarray, single: bool) -> np.ndarray:
    if single:
        return np.ascontiguousarray(images[0])
    return np.ascontiguousarray(images)

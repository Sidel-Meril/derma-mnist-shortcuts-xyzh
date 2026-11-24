"""Overlay letters as tattoo ink under the epidermis."""

from __future__ import annotations

import cv2
import numpy as np

from generator._image import batch, level, restore

_COUNTS = (2, 4, 6, 10, 15)
_HEIGHTS = (10, 11, 12, 13, 14)
_DARKEN = (0.62, 0.68, 0.74, 0.80, 0.86)
_ALPHABET = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
_CANVAS = 128
# Equal darkening keeps the skin's own brown and red, the way healed ink looks.
_COOL = np.array([1.0, 1.0, 1.0], dtype=np.float32)
_INK = np.array([32.0, 24.0, 20.0], dtype=np.float32)


def _ink_mask(char: str, draw: np.random.Generator) -> np.ndarray:
    plate = np.zeros((_CANVAS, _CANVAS), np.uint8)
    thickness = int(draw.integers(2, 4))
    scale = float(draw.uniform(2.0, 2.6))
    font = cv2.FONT_HERSHEY_SIMPLEX
    (width, height), _baseline = cv2.getTextSize(char, font, scale, thickness)
    origin = ((_CANVAS - width) // 2, (_CANVAS + height) // 2)
    cv2.putText(plate, char, origin, font, scale, 255, thickness, cv2.LINE_AA)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    body = cv2.dilate(plate, kernel)
    speck = (draw.random((_CANVAS, _CANVAS)) * 255.0).astype(np.uint8)
    speck = cv2.GaussianBlur(speck, (0, 0), 1.8)
    _ok, speck_mask = cv2.threshold(speck, 60, 255, cv2.THRESH_BINARY)
    ragged = cv2.bitwise_or(cv2.bitwise_and(body, speck_mask), plate)
    center = (_CANVAS / 2.0, _CANVAS / 2.0)
    angle = float(draw.uniform(-22.0, 22.0))
    rotated = cv2.warpAffine(
        ragged,
        cv2.getRotationMatrix2D(center, angle, 1.0),
        (_CANVAS, _CANVAS),
        flags=cv2.INTER_LINEAR,
        borderValue=0,
    )
    distance = cv2.distanceTransform((rotated > 0).astype(np.uint8), cv2.DIST_L2, 3)
    peak = float(distance.max())
    if peak < 1.0:
        return np.zeros((8, 8), dtype=np.float32)
    distance /= peak
    diffused = cv2.GaussianBlur(distance, (0, 0), float(draw.uniform(2.4, 3.6)))
    clumps = cv2.GaussianBlur(draw.random((_CANVAS, _CANVAS), dtype=np.float32), (0, 0), 2.4)
    mask = np.clip(diffused * (0.58 + 0.42 * clumps), 0.0, 1.0)
    yy, xx = np.indices((_CANVAS, _CANVAS), dtype=np.float32)
    amp = float(draw.uniform(2.0, 5.0))
    bent = cv2.remap(
        mask,
        xx + amp * np.sin(yy / _CANVAS * np.pi),
        yy + amp * 0.35 * np.sin(xx / _CANVAS * np.pi),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    ys, xs = np.nonzero(bent > 0.05)
    if xs.size == 0:
        return np.zeros((8, 8), dtype=np.float32)
    pad = 3
    y0 = max(int(ys.min()) - pad, 0)
    y1 = min(int(ys.max()) + pad + 1, _CANVAS)
    x0 = max(int(xs.min()) - pad, 0)
    x1 = min(int(xs.max()) + pad + 1, _CANVAS)
    return np.clip(bent[y0:y1, x0:x1], 0.0, 1.0)


def _patch(
    image: np.ndarray,
    mask: np.ndarray,
    height_px: int,
    draw: np.random.Generator,
) -> tuple[int, int, np.ndarray]:
    image_h, image_w = image.shape[:2]
    scale = height_px / max(int(mask.shape[0]), 1)
    target_h = min(image_h, max(6, int(round(mask.shape[0] * scale))))
    target_w = min(image_w, max(4, int(round(mask.shape[1] * scale))))
    glyph = cv2.resize(mask, (target_w, target_h), interpolation=cv2.INTER_AREA)
    peak = float(glyph.max())
    if peak < 1e-4:
        return 0, 0, np.zeros((target_h, target_w), dtype=np.float32)
    body = np.clip(glyph / peak, 0.0, 1.0)
    dense = np.clip(body**0.55, 0.0, 1.0)
    halo = cv2.GaussianBlur(dense, (0, 0), 1.6)
    stipple = cv2.GaussianBlur(draw.random((target_h, target_w), dtype=np.float32), (0, 0), 0.7)
    alpha = np.clip(dense * 0.82 + halo * 0.28, 0.0, 1.0)
    alpha *= 0.84 + 0.16 * stipple
    y = int(draw.integers(0, image_h - target_h + 1))
    x = int(draw.integers(0, image_w - target_w + 1))
    return y, x, np.clip(alpha, 0.0, 1.0)


def _ink(image: np.ndarray, alpha: np.ndarray, darken: float) -> None:
    skin = image.astype(np.float32)
    low = cv2.GaussianBlur(skin, (0, 0), 1.05)
    grain = skin - low
    removed = alpha[..., None] * np.float32(darken) * _COOL
    dermis = low * (1.0 - removed)
    if float(skin.mean()) < 50.0:
        wash = alpha[..., None] * np.float32(0.22)
        dermis = dermis * (1.0 - wash) + _INK * wash
    image[...] = np.clip(dermis + grain, 0, 255).astype(np.uint8)


def apply(
    images: np.ndarray,
    severity: int = 1,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    stack, single = batch(images)
    draw = rng or np.random.default_rng(0)
    count = level(severity, _COUNTS)
    height_px = level(severity, _HEIGHTS)
    darken = level(severity, _DARKEN)
    out = stack.copy()
    for image in out:
        alpha = np.zeros(image.shape[:2], dtype=np.float32)
        for _ in range(count):
            char = str(draw.choice(_ALPHABET))
            y, x, patch = _patch(image, _ink_mask(char, draw), height_px, draw)
            view = alpha[y : y + patch.shape[0], x : x + patch.shape[1]]
            alpha[y : y + patch.shape[0], x : x + patch.shape[1]] = 1.0 - (1.0 - view) * (
                1.0 - patch
            )
        _ink(image, alpha, darken)
    return restore(out, single)

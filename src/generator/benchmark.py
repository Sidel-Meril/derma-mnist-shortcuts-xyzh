"""Write one npz per corruption from a clean DermaMNIST npz.

Each file stacks severities 1..5 and keeps the ``test`` images and labels.
Labels are copied. Only the pixels change. A PNG grid of five examples is
written beside each npz.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from generator import NAMES

SIDES = ("test",)
SEVERITIES = (1, 2, 3) #4, 5
_EXAMPLES = 3
N_PER_CLASS = 20


def apply(
    name: str,
    images: np.ndarray,
    severity: int,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    module = importlib.import_module(f"generator.{name}")
    return module.apply(images, severity, rng=rng)


def _sample_per_class(
    images: np.ndarray,
    labels: np.ndarray,
    n_per_class: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Up to ``n_per_class`` images per label, chosen with ``rng``."""
    chosen: list[int] = []
    for label in np.unique(labels):
        index = np.flatnonzero(labels == label)
        count = min(n_per_class, len(index))
        chosen.extend(rng.choice(index, size=count, replace=False).tolist())
    chosen.sort()
    return images[chosen], labels[chosen]


def _example_rows(n_images: int, n_clean: int) -> list[int]:
    """Five frames: the first image at each severity, then more images."""
    if n_images < 1 or n_clean < 1:
        return []
    n_severities = n_images // n_clean
    rows = [severity * n_clean for severity in range(min(n_severities, _EXAMPLES))]
    offset = 0
    while len(rows) < _EXAMPLES and offset < n_clean:
        if offset not in rows:
            rows.append(offset)
        offset += 1
    return rows


def _save_example_grid(
    name: str,
    images: np.ndarray,
    rows: list[int],
    n_clean: int,
    path: Path,
) -> None:
    plt.switch_backend("Agg")
    path.parent.mkdir(parents=True, exist_ok=True)
    count = len(rows)
    if count == 0:
        figure, axis = plt.subplots(figsize=(4, 2))
        axis.axis("off")
        figure.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(figure)
        return
    figure, axes = plt.subplots(1, count, figsize=(count * 2.4, 2.8), squeeze=False)
    for axis in axes.ravel():
        axis.axis("off")
    for cell, row in enumerate(rows):
        axis = axes.ravel()[cell]
        picture = np.asarray(images[row])
        if picture.dtype == np.uint8:
            picture = picture.astype(np.float32) / np.float32(255.0)
        if picture.ndim == 2:
            axis.imshow(picture, interpolation="nearest", vmin=0.0, vmax=1.0, cmap="gray")
        else:
            axis.imshow(picture, interpolation="nearest")
        axis.set_title(f"{name} {row // n_clean + 1}", fontsize=8)
    figure.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(figure)


def write(
    source: Path,
    out_dir: Path,
    *,
    severities: tuple[int, ...] = SEVERITIES,
    seed: int = 7,
    sides: tuple[str, ...] = SIDES,
    n_per_class: int = N_PER_CLASS,
) -> list[Path]:
    """Build ``<name>.npz`` files with ``{side}_images`` and ``{side}_labels``."""
    if not severities:
        raise ValueError("severities must include at least one level")
    rng = np.random.default_rng(seed)
    with np.load(source) as blob:
        loaded = {
            side: _sample_per_class(
                np.asarray(blob[f"{side}_images"]),
                np.asarray(blob[f"{side}_labels"]).reshape(-1),
                n_per_class,
                rng,
            )
            for side in sides
        }
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name in NAMES:
        arrays: dict[str, np.ndarray] = {}
        for side, (images, labels) in loaded.items():
            corrupted = [apply(name, images, severity, rng=rng) for severity in severities]
            arrays[f"{side}_images"] = np.concatenate(corrupted, axis=0)
            arrays[f"{side}_labels"] = np.tile(labels, len(severities))
        path = out_dir / f"{name}.npz"
        np.savez_compressed(path, **arrays)
        preview_side = sides[0]
        preview = arrays[f"{preview_side}_images"]
        n_clean = len(loaded[preview_side][1])
        _save_example_grid(
            name,
            preview,
            _example_rows(len(preview), n_clean),
            n_clean,
            out_dir / f"{name}.png",
        )
        print(f"wrote {name} {arrays['test_images'].shape} -> {path}")
        written.append(path)
    return written

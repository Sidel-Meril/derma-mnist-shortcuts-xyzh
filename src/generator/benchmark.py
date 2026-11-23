"""Write one npz per corruption from a clean DermaMNIST npz.

Each file stacks severities 1..5 and keeps the ``test`` images and labels.
Labels are copied. Only the pixels change.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np

from generator import NAMES

SIDES = ("test",)
SEVERITIES = (1, 2, 3, 4, 5)


def apply(
    name: str,
    images: np.ndarray,
    severity: int,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    module = importlib.import_module(f"generator.{name}")
    return module.apply(images, severity, rng=rng)


def write(
    source: Path,
    out_dir: Path,
    *,
    severities: tuple[int, ...] = SEVERITIES,
    seed: int = 7,
    sides: tuple[str, ...] = SIDES,
) -> list[Path]:
    """Build ``<name>.npz`` files with ``{side}_images`` and ``{side}_labels``."""
    if not severities:
        raise ValueError("severities must include at least one level")
    rng = np.random.default_rng(seed)
    with np.load(source) as blob:
        loaded = {
            side: (
                np.asarray(blob[f"{side}_images"]),
                np.asarray(blob[f"{side}_labels"]).reshape(-1),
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
        print(f"wrote {name} {arrays['test_images'].shape} -> {path}")
        written.append(path)
    return written

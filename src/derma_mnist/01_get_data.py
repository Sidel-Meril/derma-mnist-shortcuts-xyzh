"""Stage 01: load DermaMNIST.

Rows come from the 128x128 RGB DermaMNIST npz (MedMNIST+, HAM10000, seven
classes) published with MedMNIST under CC BY-NC 4.0. There is no database.
Its rows follow the same order as the 28x28 dermamnist.npz, so the official
split and the lesion map line up.

https://zenodo.org/records/10519652
https://github.com/MedMNIST/MedMNIST

Train, validation, and test are stacked in that order.

Usage::

    python src/derma_mnist/01_get_data.py \
        --out data/raw_images.parquet --images data/raw_images.npy
"""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from derma_mnist.config import CACHE, IMAGE_HWC

URL = "https://zenodo.org/records/10519652/files/dermamnist_128.npz?download=1"
MD5 = "2defd784463fa5243564e855ed717de1"
NPZ_NAME = "dermamnist_128.npz"
SIDES = ("train", "val", "test")


def load_data(
    out_path: Path,
    images_path: Path,
    *,
    sample: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> pd.DataFrame:
    """Return the image index.

    ``sample`` is ``(uint8 NHWC images, labels, splits)``. The pipeline leaves it
    unset and downloads DermaMNIST. Tests pass a small array instead.
    """
    images, labels, splits = _download() if sample is None else _as_arrays(sample)
    frame = _frame(images, labels, splits)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    images_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out_path, index=False)
    np.save(images_path, np.ascontiguousarray(images))
    print(f"loaded {len(frame)} rows -> {out_path}; images -> {images_path}")
    return frame


def download(dest: Path | None = None) -> Path:
    """Save the official npz under ``.cache/dermamnist`` and check its md5."""
    path = dest or (CACHE / NPZ_NAME)
    if path.is_file() and _md5(path) == MD5:
        print(f"derma mnist cache hit -> {path}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".npz.partial")
    print(f"downloading DermaMNIST -> {path}")
    urllib.request.urlretrieve(URL, partial)
    digest = _md5(partial)
    if digest != MD5:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"DermaMNIST md5 {digest} != {MD5}")
    partial.replace(path)
    print(f"saved {path}")
    return path


def load_arrays(path: Path | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return uint8 NHWC images, labels, and train/val/test side names."""
    with np.load(download(path)) as blob:
        images = [np.asarray(blob[f"{side}_images"]) for side in SIDES]
        labels = [np.asarray(blob[f"{side}_labels"]).reshape(-1) for side in SIDES]
        splits = [
            np.array([side] * len(label)) for side, label in zip(SIDES, labels, strict=True)
        ]
    return (
        np.concatenate(images, axis=0),
        np.concatenate(labels, axis=0).astype(np.int64, copy=False),
        np.concatenate(splits, axis=0),
    )


def _download() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return load_arrays()


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _as_arrays(
    sample: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    images, labels, splits = sample
    return np.asarray(images), np.asarray(labels), np.asarray(splits)


def _frame(images: np.ndarray, labels: np.ndarray, splits: np.ndarray) -> pd.DataFrame:
    if images.dtype != np.uint8 or images.ndim != 4 or tuple(images.shape[1:]) != IMAGE_HWC:
        raise TypeError(
            f"raw DermaMNIST images must be uint8 NHWC {IMAGE_HWC}, got {images.shape}"
        )
    if len(images) != len(labels) or len(images) != len(splits):
        raise ValueError("images, labels, and splits must have the same length")
    return pd.DataFrame(
        {
            "image_id": np.arange(1, len(images) + 1),
            "label": labels,
            "derma_split": pd.Series(splits, dtype="string"),
        }
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="01_get_data", description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    args = parser.parse_args(argv)
    load_data(args.out, args.images)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

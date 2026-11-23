"""Download DermaMNIST from the MedMNIST Zenodo release.

The npz is fetched by ``src/derma_mnist/01_get_data.py`` from
https://zenodo.org/records/10519652. This entry writes the cache and, unless
``--cache-only`` is set, ``data/raw_images.parquet`` and ``data/raw_images.npy``.

Usage::

    uv run python scripts/pull_dermamnist.py
    uv run python scripts/pull_dermamnist.py --cache-only
"""

from __future__ import annotations

import argparse
import runpy
from pathlib import Path

from derma_mnist.config import ROOT

_STAGE = runpy.run_path(str(ROOT / "src" / "derma_mnist" / "01_get_data.py"))
download = _STAGE["download"]
load_arrays = _STAGE["load_arrays"]
URL = _STAGE["URL"]
MD5 = _STAGE["MD5"]
NPZ_NAME = _STAGE["NPZ_NAME"]
SIDES = _STAGE["SIDES"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pull_dermamnist", description=__doc__)
    parser.add_argument("--dest", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "raw_images.parquet")
    parser.add_argument("--images", type=Path, default=ROOT / "data" / "raw_images.npy")
    parser.add_argument(
        "--cache-only",
        action="store_true",
        help="Download the npz and skip data/raw_images.parquet.",
    )
    args = parser.parse_args(argv)
    saved = download(args.dest)
    if not args.cache_only:
        _STAGE["load_data"](args.out, args.images, sample=load_arrays(saved))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

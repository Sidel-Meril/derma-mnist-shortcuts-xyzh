"""Generate the 15 DermaMNIST corruption npz files from the clean cache.

The clean 128x128 npz comes from ``01_get_data.download``. Each corruption is
applied to the test split at severities 1..5 and saved under
``data/pull_benchmark/dermamnist``. Each corruption also gets a five-cell
example PNG.

Usage::

    uv run python scripts/generating_benchmark.py
    uv run python scripts/generating_benchmark.py --source .cache/dermamnist/dermamnist_128.npz
"""

from __future__ import annotations

import argparse
import runpy
from pathlib import Path

from derma_mnist.config import RANDOM_SEED, ROOT
from generator.benchmark import write

_STAGE = runpy.run_path(str(ROOT / "src" / "derma_mnist" / "01_get_data.py"))
download = _STAGE["download"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="generating_benchmark", description=__doc__)
    parser.add_argument("--source", type=Path, default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data" / "pull_benchmark" / "dermamnist",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args(argv)
    source = args.source or download()
    write(source, args.out, seed=args.seed, sides=("test",))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

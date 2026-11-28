"""Download the Open Power System Data national generation capacity package.

Version 2020-10-01 (doi:10.25832/national_generation_capacity/2020-10-01).
The stacked table is written as parquet. The workbook is copied beside it.

Usage::

    uv run python src/get_test.py
    uv run python src/get_test.py --nrows 1000
    uv run python src/get_test.py --force
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import DATA_DIR, ROOT  # noqa: E402

PACKAGE_PAGE = "https://data.open-power-system-data.org/national_generation_capacity/2020-10-01"
CACHE_DIR = ROOT / ".cache" / "opsd"
STACKED_CSV = "national_generation_capacity_stacked.csv"
WORKBOOK = "national_generation_capacity.xlsx"
STACKED_PARQUET = "national_generation_capacity_stacked.parquet"
# SHA-256 values published in the 2020-10-01 datapackage.
FILE_SHA256 = {
    STACKED_CSV: "4890bf0e329499fbe22da29bd7a1c29418775dbf0f10cd38eff93e3035153d70",
    WORKBOOK: "c3deb84bded1cd25a0fa6b1d00b1b7cfd1c96d69de5db8a7a748f3457dd37191",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(name: str, dest: Path, *, force: bool = False) -> Path:
    """Stream one package file to ``dest`` and check the published SHA-256."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not (dest.is_file() and not force and dest.stat().st_size > 0):
        url = f"{PACKAGE_PAGE}/{name}"
        print(f"downloading {url} -> {dest}")
        with requests.get(url, stream=True, timeout=600) as response:
            response.raise_for_status()
            tmp = dest.with_suffix(dest.suffix + ".part")
            with tmp.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    if chunk:
                        handle.write(chunk)
            tmp.replace(dest)
        print(f"wrote {dest} ({dest.stat().st_size:,} bytes)")
    else:
        print(f"cached {dest}")
    digest = file_sha256(dest)
    expected = FILE_SHA256[name]
    if digest != expected:
        raise RuntimeError(f"{name} sha256 {digest} != {expected}")
    print(f"sha256 ok {name}")
    return dest


def run(
    *,
    force: bool = False,
    nrows: int | None = None,
    cache_dir: Path = CACHE_DIR,
    data_dir: Path = DATA_DIR,
) -> dict[str, Path]:
    """Download the package and write parquet plus the workbook under ``data/``."""
    data_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    stacked_csv = download_file(STACKED_CSV, cache_dir / STACKED_CSV, force=force)
    workbook_src = download_file(WORKBOOK, cache_dir / WORKBOOK, force=force)

    frame = pd.read_csv(stacked_csv, nrows=nrows, low_memory=False)
    stacked_out = data_dir / STACKED_PARQUET
    frame.to_parquet(stacked_out, index=False)
    print(f"stacked {len(frame):,} rows -> {stacked_out}")

    workbook_out = data_dir / WORKBOOK
    workbook_out.write_bytes(workbook_src.read_bytes())
    print(f"workbook -> {workbook_out}")
    return {"stacked": stacked_out, "workbook": workbook_out}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="get_test", description=__doc__)
    parser.add_argument(
        "--force", action="store_true", help="re-download even when cache files exist"
    )
    parser.add_argument(
        "--nrows",
        type=int,
        default=None,
        help="optional row cap when reading the stacked CSV",
    )
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args(argv)
    run(force=args.force, nrows=args.nrows, cache_dir=args.cache_dir, data_dir=args.data_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

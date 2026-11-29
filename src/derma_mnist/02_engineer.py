"""Stage 02: normalize DermaMNIST pixels, fix lesion leakage, build the modeling table.

HAM10000 often has several photos of one lesion. MedMNIST split DermaMNIST by
photo, so one lesion can sit in train and in test. With a lesion map, every
photo of a lesion found in more than one split moves to train, as in
DermaMNIST-C (Abhishek et al., Scientific Data 2025). Nothing is dropped.
``derma_split`` is the corrected split and ``derma_split_official`` keeps the
MedMNIST one. ``--official-split`` records lesion ids but keeps the MedMNIST split.

Usage::

    python src/derma_mnist/02_engineer.py \
        --raw data/raw_images.parquet --images data/raw_images.npy \
        --out data/images.parquet --pixels data/pixels.npy
"""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from tensordict import TensorDict

from derma_mnist.config import (
    CACHE,
    DATA_CONTRACT_PATH,
    LESION_MAP_BASE,
    LESION_MAP_FILES,
    MISSED_DUPLICATES_TO_TRAIN,
    MODELING_CONTRACT_PATH,
    PIXEL_MEAN,
    PIXEL_STD,
)
from derma_mnist.data_contract import DataContract
from derma_mnist.model_contract import ModelingContract

SIDES = ("train", "val", "test")


def run(
    raw_path: Path,
    images_path: Path,
    out_path: Path,
    pixels_path: Path,
    *,
    lesion_map: pd.DataFrame | None = None,
    fix_split: bool = True,
) -> TensorDict:
    """Apply the data contract and the lesion fix, then write NCHW pixels and the table.

    ``lesion_map`` has ``image_id``, ``isic_id``, and ``lesion_id`` (int) per row
    of the raw table. Without it every photo counts as its own lesion and the
    official split is kept. ``fix_split=False`` records lesion ids but keeps
    the official split.
    """
    raw = pd.read_parquet(raw_path)
    images = np.load(images_path)
    if len(images) != len(raw):
        raise ValueError(f"images rows {len(images)} do not match table rows {len(raw)}")
    data_contract = DataContract.load(DATA_CONTRACT_PATH)
    model_contract = ModelingContract.load(MODELING_CONTRACT_PATH)
    cleaned = data_contract.validate(data_contract.apply(raw))
    cleaned = fix_lesion_leakage(cleaned, lesion_map, move=fix_split)
    pixels = _normalize(images)
    modeled = cleaned.copy()
    modeled["pixel_mean"] = pd.Series(pixels.mean(axis=(1, 2, 3)), index=cleaned.index)
    arrays = {name: np.asarray(modeled[name].to_numpy()) for name in modeled.columns}
    checked = model_contract.validate(model_contract.from_columns(arrays))
    n = int(checked.batch_size[0])
    model_contract.feature_matrix(pixels, np.arange(n))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pixels_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(pixels_path, pixels)
    names = [column.name for column in model_contract.columns if column.storage != "npy"]
    modeled.loc[:, names].to_parquet(out_path, index=False)
    print(f"engineered {n} rows -> {out_path}; pixels -> {pixels_path}")
    return checked


def fix_lesion_leakage(
    frame: pd.DataFrame, lesion_map: pd.DataFrame | None, *, move: bool = True
) -> pd.DataFrame:
    """Add ``lesion_id`` and ``derma_split_official``.

    With ``move``, every photo of a lesion in 2+ splits, and every missed duplicate,
    goes to train.
    """
    out = frame.copy()
    out["derma_split_official"] = out["derma_split"].astype(str)
    if lesion_map is None:
        out["lesion_id"] = out["image_id"].astype("int64")
        return out
    lookup = lesion_map.set_index("image_id")
    missing = ~out["image_id"].isin(lookup.index)
    if missing.any():
        raise ValueError(f"lesion map has no row for {int(missing.sum())} images")
    out["lesion_id"] = lookup.loc[out["image_id"], "lesion_id"].to_numpy().astype("int64")
    isic = lookup.loc[out["image_id"], "isic_id"].to_numpy()

    sides_per_lesion = out.groupby("lesion_id")["derma_split"].transform("nunique")
    leaked = sides_per_lesion.to_numpy() > 1
    if not move:
        print(f"lesion fix skipped: {int(leaked.sum())} images belong to a lesion in 2+ splits")
        return out
    duplicate = np.isin(isic, MISSED_DUPLICATES_TO_TRAIN)
    out["derma_split"] = np.where(leaked | duplicate, "train", out["derma_split"].astype(str))

    if (out.groupby("lesion_id")["derma_split"].nunique() > 1).any():
        raise ValueError("a lesion still sits in more than one split")
    moved = (out["derma_split"] != out["derma_split_official"]).to_numpy()
    by_lesion = int((moved & leaked).sum())
    by_duplicate = int((moved & duplicate & ~leaked).sum())
    counts = out["derma_split"].value_counts().reindex(SIDES, fill_value=0)
    print(
        f"lesion fix: {int(moved.sum())} images moved to train "
        f"({by_lesion} leaked lesions, {by_duplicate} missed duplicates); "
        f"train={counts['train']} val={counts['val']} test={counts['test']}"
    )
    return out


def load_lesion_map(raw: pd.DataFrame, cache: Path = CACHE) -> pd.DataFrame:
    """Download the paper lesion map, align it to the raw table, and check it."""
    paths = {name: _download(name, cache) for name in LESION_MAP_FILES}
    split_info = pd.read_csv(paths["dermamnist_split_info.csv"])
    metadata = pd.read_csv(paths["HAM10000_metadata.csv"])
    order = {side: i for i, side in enumerate(SIDES)}
    ordered = (
        split_info.assign(_side=split_info["split"].map(order))
        .sort_values(["_side", "index"])
        .reset_index(drop=True)
        .merge(
            metadata[["image_id", "lesion_id", "dx"]],
            on="image_id",
            how="left",
            validate="one_to_one",
        )
    )
    if len(ordered) != len(raw):
        raise ValueError(f"lesion map has {len(ordered)} rows, raw table has {len(raw)}")
    if not (ordered["split"].to_numpy() == raw["derma_split"].astype(str).to_numpy()).all():
        raise ValueError("lesion map split order does not match derma_split")
    dx_codes = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
    if not (ordered["dx"].map(dx_codes.index).to_numpy() == raw["label"].to_numpy()).all():
        raise ValueError("lesion map diagnoses do not match labels")
    if ordered["lesion_id"].isna().any():
        raise ValueError("lesion map has images without a lesion id")
    return pd.DataFrame(
        {
            "image_id": raw["image_id"].to_numpy(),
            "isic_id": ordered["image_id"].to_numpy(),
            "lesion_id": ordered["lesion_id"].str.removeprefix("HAM_").astype("int64").to_numpy(),
        }
    )


def _download(name: str, cache: Path) -> Path:
    path = cache / name
    expected = LESION_MAP_FILES[name]
    if path.is_file() and _md5(path) == expected:
        return path
    cache.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(f"{LESION_MAP_BASE}/{name}", path)
    if _md5(path) != expected:
        raise ValueError(f"md5 mismatch for {path}")
    return path


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _normalize(images: np.ndarray) -> np.ndarray:
    if images.dtype != np.uint8:
        raise TypeError("engineer expects uint8 images in 0..255")
    scaled = images.astype(np.float32) / np.float32(255.0)
    normalized = (scaled - np.float32(PIXEL_MEAN)) / np.float32(PIXEL_STD)
    return np.ascontiguousarray(np.transpose(normalized, (0, 3, 1, 2)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="02_engineer", description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pixels", type=Path, required=True)
    parser.add_argument(
        "--official-split",
        action="store_true",
        help="keep the MedMNIST split and skip the lesion fix",
    )
    args = parser.parse_args(argv)
    lesion_map = load_lesion_map(pd.read_parquet(args.raw))
    run(
        args.raw,
        args.images,
        args.out,
        args.pixels,
        lesion_map=lesion_map,
        fix_split=not args.official_split,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

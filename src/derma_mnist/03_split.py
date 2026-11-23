"""Stage 03: holdout indices.

When ``derma_split`` contains official train and test rows, those sides stay
separate, and validation rows stay on ``val_idx``. A table that is only one
side, such as a test fixture, uses a stratified holdout and an empty val side.

Usage::

    python src/derma_mnist/03_split.py --data data/images.parquet --out data/split.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensordict import TensorDict

from derma_mnist.config import MODELING_CONTRACT_PATH, RANDOM_SEED
from derma_mnist.model_contract import ModelingContract


def run(
    data_path: Path,
    out_path: Path,
    *,
    test_size: float = 0.2,
) -> dict[str, list[int]]:
    frame = pd.read_parquet(data_path)
    official = _official_split(frame)
    if official is None:
        target_name = ModelingContract.load(MODELING_CONTRACT_PATH).target
        if isinstance(frame, TensorDict):
            target = frame[target_name].detach().cpu().numpy().astype(np.int64, copy=False)
            index = np.arange(int(frame.batch_size[0]))
            counts = np.unique(target, return_counts=True)[1]
        else:
            target = frame[target_name].astype("int64")
            index = frame.index.to_numpy()
            counts = target.value_counts()
        if counts.size == 0 or int(counts.min()) < 2:
            raise ValueError("stratified split needs at least two rows of each class")
        train_idx, test_idx = train_test_split(
            index,
            test_size=test_size,
            random_state=RANDOM_SEED,
            stratify=target,
        )
        official = (train_idx, np.array([], dtype=np.int64), test_idx)
    train_idx, val_idx, test_idx = official
    indices = {
        "train_idx": [int(i) for i in train_idx],
        "val_idx": [int(i) for i in val_idx],
        "test_idx": [int(i) for i in test_idx],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(indices), encoding="utf-8")
    print(
        f"split train={len(indices['train_idx'])} val={len(indices['val_idx'])} "
        f"test={len(indices['test_idx'])} -> {out_path}"
    )
    return indices


def _official_split(
    frame: pd.DataFrame | TensorDict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if isinstance(frame, TensorDict):
        return _official_batch_split(frame)
    if "derma_split" not in frame.columns:
        return None
    sides = frame["derma_split"].astype("string")
    train_idx = frame.index[sides.eq("train")].to_numpy()
    val_idx = frame.index[sides.eq("val")].to_numpy()
    test_idx = frame.index[sides.eq("test")].to_numpy()
    if len(train_idx) == 0 or len(test_idx) == 0:
        return None
    if len(train_idx) + len(val_idx) + len(test_idx) != len(frame):
        return None
    return train_idx, val_idx, test_idx


def _official_batch_split(
    batch: TensorDict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if "derma_split" not in batch:
        return None
    contract = ModelingContract.load(MODELING_CONTRACT_PATH)
    column = next(item for item in contract.columns if item.name == "derma_split")
    if not column.categories:
        return None
    levels = np.array([str(item) for item in column.categories], dtype=object)
    codes = batch["derma_split"].detach().cpu().numpy().astype(np.int64, copy=False)
    if codes.size and (int(codes.min()) < 0 or int(codes.max()) >= len(levels)):
        return None
    sides = levels[codes]
    train_idx = np.flatnonzero(sides == "train")
    val_idx = np.flatnonzero(sides == "val")
    test_idx = np.flatnonzero(sides == "test")
    if len(train_idx) == 0 or len(test_idx) == 0:
        return None
    if len(train_idx) + len(val_idx) + len(test_idx) != int(batch.batch_size[0]):
        return None
    return train_idx, val_idx, test_idx


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="03_split", description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args(argv)
    run(args.data, args.out, test_size=args.test_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

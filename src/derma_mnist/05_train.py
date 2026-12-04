"""Stage 05: fit the majority-class baseline on the train split.

``DummyClassifier(strategy="most_frequent")`` sees only the train labels. It
predicts the train majority class, the argmax of the train class prior, for
every row. The checkpoint is a joblib dict that ``MostFrequent.load`` reads.

Usage::

    python src/derma_mnist/05_train.py \
        --data data/images.parquet --split data/split.json \
        --model models/checkpoints/derma_most_frequent.joblib
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from derma_mnist.config import MODELING_CONTRACT_PATH
from derma_mnist.model import STRATEGY, MostFrequent
from derma_mnist.model_contract import ModelingContract
from derma_mnist.tracking import log_metrics, run_config, start


def _class_count(contract: ModelingContract) -> int:
    target = next(column for column in contract.columns if column.name == contract.target)
    if not target.categories:
        raise ValueError("target is missing categories")
    return len(target.categories)


def run(data_path: Path, split_path: Path, model_path: Path) -> Path:
    contract = ModelingContract.load(MODELING_CONTRACT_PATH)
    frame = pd.read_parquet(data_path, columns=[contract.target])
    labels = frame[contract.target].to_numpy(dtype=np.int64)
    split = json.loads(split_path.read_text(encoding="utf-8"))
    train_idx = np.asarray(split["train_idx"], dtype=np.int64)
    n_classes = _class_count(contract)
    model = MostFrequent(n_classes).fit(labels[train_idx])
    model.save(model_path, list(contract.features))
    prior = np.bincount(labels[train_idx], minlength=n_classes) / len(train_idx)
    print(
        f"fit {STRATEGY} on {len(train_idx)} train rows: class {model.majority} "
        f"(prior {prior[model.majority]:.3f}) -> {model_path}"
    )
    with start("train", run_config({"strategy": STRATEGY, "n_classes": n_classes})) as tracked:
        log_metrics(tracked, {"majority_class": model.majority}, prefix="train")
        log_metrics(
            tracked, {str(label): float(p) for label, p in enumerate(prior)}, prefix="train/prior"
        )
    return model_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="05_train", description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args(argv)
    run(args.data, args.split, args.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

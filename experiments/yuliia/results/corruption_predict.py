"""Predict every benchmark corruption file (and clean test) with one checkpoint.

Saves results/corruption/proba_<RUN>_<corruption>.npy (6015 x 7: severities
1, 2, 3 stacked, 2005 test images each) and proba_<RUN>_clean.npy (2005 x 7).
Uses the same preprocessing as stage 07.

Usage (from the repo):
    DERMA_DEVICE=cpu uv run python ../results/corruption_predict.py RUN_NAME [corruption ...]
"""

import runpy
import sys
import time
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(6)
from derma_mnist.config import MODELING_CONTRACT_PATH  # noqa: E402
from derma_mnist.model import load_checkpoint, training_device  # noqa: E402
from derma_mnist.model_contract import ModelingContract  # noqa: E402

bench = runpy.run_path("src/derma_mnist/07_benchmark.py")
OUT = Path("../results/corruption")
OUT.mkdir(exist_ok=True)
SRC = Path("data/pull_benchmark/dermamnist")

name = sys.argv[1]
only = sys.argv[2:]
shape = ModelingContract.load(MODELING_CONTRACT_PATH).tensor_feature().shape
model = load_checkpoint(f"../results/{name}/derma_cnn.pt")["model"].to(training_device()).eval()


def predict(images: np.ndarray) -> np.ndarray:
    x = bench["_normalize"](bench["_as_hwc"](images), shape)
    return model.predict_proba(x, 128)


jobs = [("clean", None)] + [(p.stem, p) for p in sorted(SRC.glob("*.npz"))]
for corr, path in jobs:
    if only and corr not in only:
        continue
    target = OUT / f"proba_{name}_{corr}.npy"
    if target.exists():
        continue
    start = time.time()
    if path is None:
        images = np.load(".cache/dermamnist/dermamnist.npz")["test_images"]
    else:
        images = np.load(path)["test_images"]
    np.save(target, predict(images))
    print(f"{name} {corr} {len(images)} images, {time.time() - start:.0f} s", flush=True)

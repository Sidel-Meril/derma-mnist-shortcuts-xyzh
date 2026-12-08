"""Predict every benchmark corruption file (and clean test) with a native-128 run.

Like corruption_predict.py, but for the team branches that train on the real
128 px DermaMNIST (worktrees in runs/). Runs inside the worktree, so it uses
that branch's own model code, checkpoint and 128 px benchmark files.

Saves results/corruption/proba_<TAG>_<corruption>.npy (6015 x 7: severities
1, 2, 3 stacked, 2005 test images each) and proba_<TAG>_clean.npy (2005 x 7).

Usage (from a worktree in runs/):
    uv run python ../../results/corruption_predict_native.py TAG
"""

import runpy
import sys
import time
from pathlib import Path

import numpy as np
import torch

from derma_mnist.config import MODELING_CONTRACT_PATH
from derma_mnist.model import load_checkpoint, training_device
from derma_mnist.model_contract import ModelingContract

bench = runpy.run_path("src/derma_mnist/07_benchmark.py")
OUT = Path("../../results/corruption")
OUT.mkdir(exist_ok=True)
SRC = Path("data/pull_benchmark/dermamnist")

tag = sys.argv[1]
shape = ModelingContract.load(MODELING_CONTRACT_PATH).tensor_feature().shape
model = load_checkpoint("models/checkpoints/derma_cnn.pt")["model"].to(training_device()).eval()


@torch.no_grad()
def predict(images: np.ndarray) -> np.ndarray:
    x = bench["_normalize"](bench["_as_hwc"](images), shape)
    return model.predict_proba(x, 128)


jobs = [("clean", None)] + [(p.stem, p) for p in sorted(SRC.glob("*.npz"))]
for corr, path in jobs:
    target = OUT / f"proba_{tag}_{corr}.npy"
    if target.exists():
        continue
    start = time.time()
    if path is None:
        images = np.load(".cache/dermamnist/dermamnist_128.npz")["test_images"]
    else:
        images = np.load(path)["test_images"]
    np.save(target, predict(images))
    print(f"{tag} {corr} {len(images)} images, {time.time() - start:.0f} s", flush=True)

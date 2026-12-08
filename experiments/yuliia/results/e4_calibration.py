"""Calibration of E4 and temperature scaling.

T is fitted on test (already used for tuning and early stopping) by minimising
NLL; val (hold-out) is only used to report. Runs on CPU so it does not slow a
training job on the GPU.

Writes results/e4_calibration/: proba_{val,test}.npy, calibration.json,
reliability_val.png.

Usage (from runs/convnext-tiny-wrs-ce-loss-128-c):
    uv run python ../../results/e4_calibration.py
"""

import json
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from derma_mnist.config import MODELING_CONTRACT_PATH
from derma_mnist.model import load_checkpoint
from derma_mnist.model_contract import ModelingContract

NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
MEL, NV = 4, 5
OUT = Path("../../results/e4_calibration")
OUT.mkdir(exist_ok=True)

contract = ModelingContract.load(MODELING_CONTRACT_PATH)
batch, pixels = contract.read("data/images.parquet", "data/pixels.npy")
labels = batch[contract.target].detach().cpu().numpy()
split = json.loads(Path("data/split.json").read_text())

proba = {}
for s in ("val", "test"):
    path = OUT / f"proba_{s}.npy"
    if not path.exists():
        torch.set_num_threads(4)
        model = load_checkpoint("models/checkpoints/derma_cnn.pt")["model"].cpu().eval()
        with torch.no_grad():
            np.save(path, model.predict_proba(contract.feature_matrix(pixels, split[f"{s}_idx"]), 32))
    proba[s] = np.load(path)
y = {s: labels[split[f"{s}_idx"]] for s in proba}


def scaled(p: np.ndarray, t: float) -> np.ndarray:
    z = np.log(np.clip(p, 1e-12, 1)) / t
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(p, yy):
    return float(-np.log(np.clip(p[np.arange(len(yy)), yy], 1e-12, 1)).mean())


def ece(p, yy, bins=10):
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == yy[m]).mean() - conf[m].mean())
    return float(total)


grid = np.linspace(0.3, 5, 941)
t_best = float(grid[np.argmin([nll(scaled(proba["test"], t), y["test"]) for t in grid])])

res = {"temperature": t_best}
for s in ("val", "test"):
    for tag, t in (("raw", 1.0), ("scaled", t_best)):
        p = scaled(proba[s], t)
        pred = p.argmax(1)
        err = pred != y[s]
        res[f"{s}_{tag}"] = {
            "nll": nll(p, y[s]), "ece": ece(p, y[s]),
            "mean_conf": float(p.max(1).mean()), "accuracy": float((~err).mean()),
            "median_conf_errors": float(np.median(p.max(1)[err])),
            "median_conf_correct": float(np.median(p.max(1)[~err])),
            "errors_conf_over_0.8": int((p.max(1)[err] > 0.8).sum()), "n_errors": int(err.sum()),
        }
pv = scaled(proba["val"], t_best)
miss = (y["val"] == MEL) & (proba["val"].argmax(1) == NV)
res["val_mel_called_nv"] = {"raw_p_nv": proba["val"][miss, NV].round(3).tolist(),
                            "scaled_p_nv": pv[miss, NV].round(3).tolist(),
                            "raw_p_mel": proba["val"][miss, MEL].round(3).tolist(),
                            "scaled_p_mel": pv[miss, MEL].round(3).tolist()}
(OUT / "calibration.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))

fig, ax = plt.subplots(figsize=(5, 5))
edges = np.linspace(0, 1, 11)
for tag, t in (("before (T=1)", 1.0), (f"after (T={t_best:.2f})", t_best)):
    p = scaled(proba["val"], t)
    conf, ok = p.max(1), p.argmax(1) == y["val"]
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= 5:
            xs.append(conf[m].mean()); ys.append(ok[m].mean())
    ax.plot(xs, ys, "o-", label=f"{tag}, ECE {ece(p, y['val']):.3f}")
ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect")
ax.set_xlabel("confidence (max p)")
ax.set_ylabel("accuracy")
ax.set_title("E4 reliability, val (573 images)\nbins with 5+ images")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "reliability_val.png", dpi=150)

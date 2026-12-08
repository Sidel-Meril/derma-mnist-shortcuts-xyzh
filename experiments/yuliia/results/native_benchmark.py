"""Benchmark of the real-128 px runs on images they did not train on.

The team benchmark corrupts the 2005 official test images. On the lesion-clean
split, 778 of them are in train, so only the 1227 images of the lesion-clean
test set are fair. This script compares all 2005 with those 1227.

Needs results/corruption/proba_<TAG>_<corruption>.npy from
corruption_predict_native.py.

Writes results/corruption/native_per_corruption.csv and
native_heatmap_bal_acc_drop.png.

Usage (from HW2/): python3 results/native_benchmark.py
"""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("results/corruption")
RUNS = {"ResNet-18": "N_resnet18_wrs_c", "ConvNeXt-Tiny (E4)": "N_convnext_wrs_c"}
WT = Path("runs/convnext-tiny-wrs-ce-loss-128-c")
N, K, FIRST_TEST_ROW = 2005, 7, 8010

y = np.load(WT / ".cache/dermamnist/dermamnist_128.npz")["test_labels"].ravel()
clean_test = set(json.loads((WT / "data/split.json").read_text())["test_idx"])
held = np.array([FIRST_TEST_ROW + i in clean_test for i in range(N)])
corruptions = sorted(p.stem for p in (WT / "data/pull_benchmark/dermamnist").glob("*.npz"))
print(f"held-out images: {held.sum()} of {N}")


def bal_acc(pred: np.ndarray, yy: np.ndarray) -> float:
    return float(np.mean([(pred[yy == k] == k).mean() for k in range(K) if (yy == k).any()]))


rows = []
for name, tag in RUNS.items():
    clean = np.load(OUT / f"proba_{tag}_clean.npy").argmax(1)
    for subset, m in (("all 2005", np.ones(N, bool)), ("held-out", held)):
        base_err, base_bal = (clean[m] != y[m]).mean(), bal_acc(clean[m], y[m])
        for corr in corruptions:
            pred = np.load(OUT / f"proba_{tag}_{corr}.npy").argmax(1).reshape(3, N)
            for sev in range(3):
                p = pred[sev][m]
                rows.append(dict(run=name, subset=subset, corruption=corr, severity=sev + 1,
                                 error=(p != y[m]).mean(), clean_error=base_err,
                                 bal_acc=bal_acc(p, y[m]), clean_bal_acc=base_bal,
                                 pred_nv=(p == 5).mean(), pred_mel=(p == 4).mean(),
                                 clean_pred_nv=(clean[m] == 5).mean(), clean_pred_mel=(clean[m] == 4).mean()))
df = pd.DataFrame(rows)
df.to_csv(OUT / "native_per_corruption.csv", index=False)

pd.set_option("display.width", 200)
print("\n== overall, severities and corruptions pooled (%)")
g = df.groupby(["run", "subset"]).mean(numeric_only=True)
print((g[["clean_error", "error", "clean_bal_acc", "bal_acc"]] * 100).round(1).to_string())

h = df[df.subset == "held-out"].groupby(["corruption", "run"]).mean(numeric_only=True).reset_index()
h["bal_drop"] = (h.clean_bal_acc - h.bal_acc) * 100
h["extra_error"] = (h.error - h.clean_error) * 100
h["d_nv"] = (h.pred_nv - h.clean_pred_nv) * 100
h["d_mel"] = (h.pred_mel - h.clean_pred_mel) * 100
for col in ("bal_drop", "extra_error", "d_nv", "d_mel"):
    print(f"\n== held-out, {col} (points)")
    print(h.pivot(index="corruption", columns="run", values=col)[list(RUNS)].round(1).to_string())

t = h.pivot(index="corruption", columns="run", values="bal_drop")[list(RUNS)]
order = t.mean(1).sort_values(ascending=False).index
fig, ax = plt.subplots(figsize=(5.5, 6.5))
im = ax.imshow(t.loc[order].values, cmap="Reds", aspect="auto", vmin=0)
ax.set_xticks(range(len(RUNS)), list(RUNS))
ax.set_yticks(range(len(order)), order)
for i, c in enumerate(order):
    for j, r in enumerate(RUNS):
        v = t.loc[c, r]
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=9,
                color="white" if v > t.values.max() * 0.6 else "black")
ax.set_title("Drop in balanced accuracy (points), real 128 px,\n1227 held-out images, severities 1-3 pooled")
fig.colorbar(im, ax=ax, shrink=0.7)
fig.tight_layout()
fig.savefig(OUT / "native_heatmap_bal_acc_drop.png", dpi=150)

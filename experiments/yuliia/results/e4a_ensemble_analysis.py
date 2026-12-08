"""Error and calibration analysis of the E4a ensemble (mean of seeds 7, 8, 9 with
augmentation), next to E4, on val (573 images). Uses the saved probabilities
only, no inference.

Writes results/e4a_ensemble/: summary.json, confusion_val.png, reliability_val.png,
errors_val.csv, proba_{val,test}.npy.

Usage (from runs/convnext-tiny-wrs-ce-loss-128-c):
    uv run python ../../results/e4a_ensemble_analysis.py
"""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from derma_mnist.config import MODELING_CONTRACT_PATH
from derma_mnist.model_contract import ModelingContract

N = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
MEL, NV = 4, 5
R = Path("../../results")
OUT = R / "e4a_ensemble"
OUT.mkdir(exist_ok=True)

c = ModelingContract.load(MODELING_CONTRACT_PATH)
b, _ = c.read("data/images.parquet", "data/pixels.npy")
labels = b[c.target].numpy()
split = json.loads(Path("data/split.json").read_text())
y = {s: labels[split[f"{s}_idx"]] for s in ("val", "test")}

models = {
    "E4": {s: np.load(R / "e4_variants/seed7" / f"proba_{s}.npy") for s in y},
    "E4a ens": {s: np.mean([np.load(R / f"e4_variants/seed{k}_aug/proba_{s}.npy")
                            for k in (7, 8, 9)], axis=0) for s in y},
}
for s in y:
    np.save(OUT / f"proba_{s}.npy", models["E4a ens"][s])


def scaled(p, t):
    z = np.log(np.clip(p, 1e-12, 1)) / t
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(p, yy):
    return float(-np.log(np.clip(p[np.arange(len(yy)), yy], 1e-12, 1)).mean())


def ece(p, yy, bins=10):
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    return float(sum(((conf > lo) & (conf <= hi)).mean()
                     * abs((pred[m] == yy[m]).mean() - conf[m].mean())
                     for lo, hi in zip(edges[:-1], edges[1:])
                     if (m := (conf > lo) & (conf <= hi)).any()))


summary = {}
grid = np.linspace(0.3, 5, 941)
for name, P in models.items():
    p, yy = P["val"], y["val"]
    pred = p.argmax(1)
    err = pred != yy
    conf = p.max(1)
    t = float(grid[np.argmin([nll(scaled(P["test"], g), y["test"]) for g in grid])])
    cm = confusion_matrix(yy, pred, labels=range(7))
    pig = [2, 4, 5]
    miss = (yy == MEL) & (pred == NV)
    summary[name] = {
        "f1_macro": f1_score(yy, pred, average="macro"),
        "balanced_accuracy": balanced_accuracy_score(yy, pred),
        "accuracy": float((~err).mean()),
        "auc_macro": roc_auc_score(yy, p, multi_class="ovr"),
        "auc_mel": roc_auc_score(yy == MEL, p[:, MEL]),
        "n_errors": int(err.sum()),
        "errors_within_pigmented": int(cm[np.ix_(pig, pig)].sum() - np.trace(cm[np.ix_(pig, pig)])),
        "recall": dict(zip(N, (np.diag(cm) / cm.sum(1)).round(3).tolist())),
        "mel_called_nv": int(miss.sum()),
        "mel_called_nv_p_nv": np.sort(p[miss, NV]).round(3).tolist(),
        "mel_called_nv_p_mel": np.sort(p[miss, MEL]).round(3).tolist(),
        "bkl_called_nv": int(cm[2, NV]),
        "errors_p_below_0.5": int((conf[err] < 0.5).sum()),
        "errors_p_over_0.8": int((conf[err] > 0.8).sum()),
        "median_conf_errors": float(np.median(conf[err])),
        "median_conf_correct": float(np.median(conf[~err])),
        "mean_conf": float(conf.mean()),
        "ece_raw": ece(p, yy),
        "temperature": t,
        "ece_scaled": ece(scaled(p, t), yy),
        "confusion": cm.tolist(),
    }

# Which E4 errors does the ensemble fix, and which new errors does it make?
pe, pa, yy = models["E4"]["val"].argmax(1), models["E4a ens"]["val"].argmax(1), y["val"]
summary["overlap"] = {"both_wrong": int(((pe != yy) & (pa != yy)).sum()),
                      "fixed_by_ens": int(((pe != yy) & (pa == yy)).sum()),
                      "new_in_ens": int(((pe == yy) & (pa != yy)).sum())}
e4_missed_mel = np.where((yy == MEL) & (pe == NV))[0]
summary["e4_missed_mel_in_ens"] = [
    {"val_pos": int(i), "ens_pred": N[pa[i]],
     "ens_p_mel": round(float(models["E4a ens"]["val"][i, MEL]), 3),
     "ens_p_nv": round(float(models["E4a ens"]["val"][i, NV]), 3)} for i in e4_missed_mel]

pd.DataFrame({"val_pos": np.where(pa != yy)[0], "true": [N[k] for k in yy[pa != yy]],
              "pred": [N[k] for k in pa[pa != yy]],
              "p_pred": models["E4a ens"]["val"].max(1)[pa != yy].round(3),
              "e4_also_wrong": (pe != yy)[pa != yy]}).to_csv(OUT / "errors_val.csv", index=False)
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "confusion"} if isinstance(v, dict) else v
                  for k, v in summary.items()}, indent=2))

fig, ax = plt.subplots(figsize=(5, 4.4))
cm = np.array(summary["E4a ens"]["confusion"])
ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
for i in range(7):
    for j in range(7):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                color="white" if cm[i, j] / cm[i].sum() > 0.5 else "black")
ax.set_xticks(range(7), N, rotation=45)
ax.set_yticks(range(7), N)
ax.set_xlabel("predicted")
ax.set_ylabel("true")
ax.set_title("E4a ensemble, val (573 images)")
fig.tight_layout()
fig.savefig(OUT / "confusion_val.png", dpi=150)

fig, ax = plt.subplots(figsize=(5, 5))
edges = np.linspace(0, 1, 11)
for name, P in models.items():
    p = P["val"]
    conf, ok = p.max(1), p.argmax(1) == y["val"]
    xs, ys = zip(*[(conf[m].mean(), ok[m].mean()) for lo, hi in zip(edges[:-1], edges[1:])
                   if (m := (conf > lo) & (conf <= hi)).sum() >= 5])
    ax.plot(xs, ys, "o-", label=f"{name}, ECE {summary[name]['ece_raw']:.3f}")
ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect")
ax.set_xlabel("confidence (max p)")
ax.set_ylabel("accuracy")
ax.set_title("Reliability on val, bins with 5+ images")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "reliability_val.png", dpi=150)

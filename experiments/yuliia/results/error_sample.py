"""Sample val errors of a saved model and draw them as numbered image sheets.

Usage (from the repo): DERMA_DEVICE=cpu uv run python ../results/error_sample.py RUN_DIR [N]
Writes RUN_DIR/error_analysis/: errors_sample.csv, sheet_*.png, confusion_val_named.png
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import laplace
from derma_mnist.config import MODELING_CONTRACT_PATH, PIXEL_MEAN, PIXEL_STD
from derma_mnist.model import load_checkpoint
from derma_mnist.model_contract import ModelingContract

run = Path(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 60
out = run / "error_analysis"; out.mkdir(exist_ok=True)
SHORT = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

c = ModelingContract.load(MODELING_CONTRACT_PATH)
batch, pixels = c.read("data/images.parquet", "data/pixels.npy")
y = batch[c.target].numpy()
idx = np.asarray(json.load(open("data/split.json"))["val_idx"])
b = load_checkpoint(run / "derma_cnn.pt")
X = c.feature_matrix(pixels, idx)
proba = b["model"].predict_proba(X, 64)
pred = proba.argmax(1); true = y[idx]

# named, row-normalised confusion matrix
cm = pd.crosstab(pd.Categorical(true, range(7)), pd.Categorical(pred, range(7)), dropna=False).to_numpy()
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
for ax, m, title, fmt in ((axes[0], cm, "counts", "d"), (axes[1], cm / cm.sum(1, keepdims=True), "share of true class (recall on diagonal)", ".2f")):
    ax.imshow(m, cmap="Blues")
    for i in range(7):
        for j in range(7):
            v = m[i, j]
            ax.text(j, i, format(v, fmt), ha="center", va="center", color="white" if v > m.max() * 0.6 else "black", fontsize=9)
    ax.set_xticks(range(7), SHORT); ax.set_yticks(range(7), [f"{s} (n={k})" for s, k in zip(SHORT, cm.sum(1))])
    ax.set_xlabel("predicted"); ax.set_ylabel("actual"); ax.set_title(title)
fig.suptitle(f"Val confusion matrix ({len(idx)} images, {int((pred != true).sum())} errors)")
fig.tight_layout(); fig.savefig(out / "confusion_val_named.png", dpi=130); plt.close(fig)

wrong = np.flatnonzero(pred != true)
rng = np.random.default_rng(42)
pick = np.sort(rng.choice(wrong, size=min(n, len(wrong)), replace=False))
rgb = np.clip(X * np.float32(PIXEL_STD) + np.float32(PIXEL_MEAN), 0, 1).transpose(0, 2, 3, 1)
rows = []
for k, i in enumerate(pick, 1):
    img = rgb[i]; gray = img.mean(2)
    rows.append(dict(id=k, row=int(idx[i]), true=SHORT[true[i]], pred=SHORT[pred[i]],
                     p_pred=round(float(proba[i, pred[i]]), 2), p_true=round(float(proba[i, true[i]]), 2),
                     sharpness=round(float(laplace(gray).var() * 1e3), 2),
                     contrast=round(float(gray.std()), 3), brightness=round(float(gray.mean()), 3)))
df = pd.DataFrame(rows); df.to_csv(out / "errors_sample.csv", index=False)

per = 12
for s in range(0, len(pick), per):
    chunk = list(enumerate(pick[s:s + per], s + 1))
    fig, axes = plt.subplots(3, 4, figsize=(12, 10))
    for ax in axes.flat: ax.axis("off")
    for ax, (k, i) in zip(axes.flat, chunk):
        ax.imshow(rgb[i], interpolation="nearest")
        ax.set_title(f"#{k}  {SHORT[true[i]]} → {SHORT[pred[i]]}  p={proba[i, pred[i]]:.2f}", fontsize=11)
    fig.tight_layout(); fig.savefig(out / f"sheet_{s // per + 1}.png", dpi=90); plt.close(fig)
print(f"val errors {len(wrong)} of {len(idx)}; sampled {len(pick)}")
print(df.groupby(["true", "pred"]).size().sort_values(ascending=False).head(12).to_string())

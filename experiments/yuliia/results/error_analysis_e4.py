"""Error analysis of E4 (ConvNeXt-Tiny, real 128 px, lesion-clean split) on val.

Writes results/e4_errors/:
  val_predictions.csv     row, image_id, lesion_id, true, pred, p_pred, p_true
  confusion_val.png       counts and recall-normalised confusion matrix
  errors_<k>.png          every val error at 128 px, 12 per sheet, sorted by p_pred

Usage (from runs/convnext-tiny-wrs-ce-loss-128-c):
    uv run python ../../results/error_analysis_e4.py
"""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from derma_mnist.config import MODELING_CONTRACT_PATH
from derma_mnist.model import load_checkpoint, training_device
from derma_mnist.model_contract import ModelingContract

NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
OUT = Path("../../results/e4_errors")
OUT.mkdir(exist_ok=True)

contract = ModelingContract.load(MODELING_CONTRACT_PATH)
batch, pixels = contract.read("data/images.parquet", "data/pixels.npy")
table = pd.read_parquet("data/images.parquet")
labels = batch[contract.target].detach().cpu().numpy()
split = json.loads(Path("data/split.json").read_text())
val = np.array(split["val_idx"])

model = load_checkpoint("models/checkpoints/derma_cnn.pt")["model"].to(training_device()).eval()
with torch.no_grad():
    proba = model.predict_proba(contract.feature_matrix(pixels, val), 64)
pred = proba.argmax(1)
y = labels[val]

df = pd.DataFrame({
    "row": val, "image_id": table.image_id.values[val], "lesion_id": table.lesion_id.values[val],
    "true": [NAMES[k] for k in y], "pred": [NAMES[k] for k in pred],
    "p_pred": proba.max(1), "p_true": proba[np.arange(len(y)), y],
})
df.to_csv(OUT / "val_predictions.csv", index=False)
err = df[df.true != df.pred].sort_values("p_pred", ascending=False)
print(f"val {len(df)}, errors {len(err)}, accuracy {1 - len(err) / len(df):.3f}")

cm = np.zeros((7, 7), int)
for t, p in zip(y, pred):
    cm[t, p] += 1
print("confusion (rows true, cols pred):")
print(pd.DataFrame(cm, index=NAMES, columns=NAMES).to_string())
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
norm = cm / cm.sum(1, keepdims=True)
for ax, m, title, fmt in ((axes[0], cm, "counts", "d"), (axes[1], norm, "share of true class", ".2f")):
    ax.imshow(m, cmap="Blues")
    ax.set_xticks(range(7), NAMES)
    ax.set_yticks(range(7), NAMES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"E4 val confusion matrix, {title}")
    for i in range(7):
        for j in range(7):
            v = m[i, j]
            ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=8,
                    color="white" if v > m.max() * 0.6 else "black")
fig.tight_layout()
fig.savefig(OUT / "confusion_val.png", dpi=150)
plt.close(fig)

# real 128 px images: official order is train, val, test, so row r is image_id - 1
raw = np.load(".cache/dermamnist/dermamnist_128.npz")
allimg = np.concatenate([raw["train_images"], raw["val_images"], raw["test_images"]])
for k, start in enumerate(range(0, len(err), 12)):
    part = err.iloc[start:start + 12]
    fig, axes = plt.subplots(2, 6, figsize=(15, 6.2))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (n, r) in zip(axes.ravel(), enumerate(part.itertuples(), start=start + 1)):
        ax.imshow(allimg[r.image_id - 1])
        ax.set_title(f"#{n} {r.true} -> {r.pred} {r.p_pred:.2f}", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / f"errors_{k + 1}.png", dpi=110)
    plt.close(fig)

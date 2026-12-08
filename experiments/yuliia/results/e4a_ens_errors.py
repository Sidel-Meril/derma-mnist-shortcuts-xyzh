"""Error analysis of the best model: the E4a ensemble (mean probability of the
three E4a runs, seeds 7, 8, 9; ConvNeXt-Tiny, real 128 px, lesion-clean split).

Val has only 31 errors, so for the taxonomy we pool val and test errors (106).
Test was used for early stopping, so test errors are on a tuning set; the
error kinds do not depend on that.

Writes results/e4a_ens_errors/:
  errors.csv              split, row, image_id, lesion_id, true, pred, p_pred,
                          p_true, seeds_disagree (kind is added by hand)
  sheet_<k>.png           all errors at 128 px, 12 per sheet, sorted by p_pred
  typical_errors.png      12 typical errors (most common confusions)
  grad_cam.png            ensemble Grad-CAM (mean of the three runs' maps) for
                          6 correct and 6 wrong val predictions
Runs on CPU.

Usage (from runs/convnext-tiny-wrs-ce-loss-128-c):
    uv run python ../../results/e4a_ens_errors.py
"""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from derma_mnist.config import MODELING_CONTRACT_PATH, PIXEL_MEAN, PIXEL_STD
from derma_mnist.model import ConvNeXtTiny
from derma_mnist.model_contract import ModelingContract

torch.set_num_threads(4)
N = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
R = Path("../../results")
OUT = R / "e4a_ens_errors"
OUT.mkdir(exist_ok=True)
SEEDS = (7, 8, 9)

c = ModelingContract.load(MODELING_CONTRACT_PATH)
b, px = c.read("data/images.parquet", "data/pixels.npy")
table = pd.read_parquet("data/images.parquet")
labels = b[c.target].numpy()
split = json.loads(Path("data/split.json").read_text())
mean, std = np.float32(PIXEL_MEAN), np.float32(PIXEL_STD)


def rgb(x: np.ndarray) -> np.ndarray:
    return np.clip(x * std + mean, 0, 1).transpose(1, 2, 0)


rows = []
feats = {}
for s in ("val", "test"):
    idx = np.array(split[f"{s}_idx"])
    per = np.stack([np.load(R / f"e4_variants/seed{k}_aug/proba_{s}.npy") for k in SEEDS])
    p = per.mean(0)
    pred, y = p.argmax(1), labels[idx]
    disagree = ~(per.argmax(2) == per.argmax(2)[0]).all(0)
    feats[s] = (idx, p, pred, y)
    for i in np.flatnonzero(pred != y):
        rows.append(dict(split=s, pos=int(i), row=int(idx[i]), image_id=int(table.image_id.iloc[idx[i]]),
                         lesion_id=table.lesion_id.iloc[idx[i]], true=N[y[i]], pred=N[pred[i]],
                         p_pred=round(float(p[i, pred[i]]), 3), p_true=round(float(p[i, y[i]]), 3),
                         seeds_disagree=bool(disagree[i])))
err = pd.DataFrame(rows).sort_values("p_pred", ascending=False).reset_index(drop=True)
err.insert(0, "n", np.arange(1, len(err) + 1))
err.to_csv(OUT / "errors.csv", index=False)
print(f"{len(err)} errors (val {int((err.split == 'val').sum())}, test {int((err.split == 'test').sum())})")
print(err.groupby(["true", "pred"]).size().sort_values(ascending=False).head(10).to_string())


def image(row: int) -> np.ndarray:
    return rgb(c.feature_matrix(px, [row])[0])


for k in range(0, len(err), 12):
    part = err.iloc[k:k + 12]
    fig, ax = plt.subplots(3, 4, figsize=(10, 8))
    for a, (_, r) in zip(ax.flat, part.iterrows()):
        a.imshow(image(r.row))
        a.set_title(f"#{r.n} {r.split}\n{r.true} -> {r.pred} ({r.p_pred:.2f})", fontsize=8)
    for a in ax.flat:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / f"sheet_{k // 12 + 1}.png", dpi=90)
    plt.close(fig)

# typical errors: the 4 most common confusions, 3 images each (median confidence)
top = err.groupby(["true", "pred"]).size().sort_values(ascending=False).index[:4]
fig, ax = plt.subplots(3, 4, figsize=(10, 8.2))
for j, (t, pr) in enumerate(top):
    g = err[(err.true == t) & (err.pred == pr)].sort_values("p_pred")
    pick = g.iloc[np.linspace(0, len(g) - 1, min(3, len(g))).round().astype(int)]
    for i, (_, r) in enumerate(pick.iterrows()):
        ax[i, j].imshow(image(r.row))
        ax[i, j].set_title(f"{r.true} -> {r.pred} ({r.p_pred:.2f})", fontsize=9)
for a in ax.flat:
    a.axis("off")
fig.tight_layout()
fig.savefig(OUT / "typical_errors.png", dpi=110)
plt.close(fig)

# Grad-CAM of the ensemble on val: mean of the three runs' maps for the ensemble's class
hp = json.loads(Path("reports/best_params.json").read_text())["params"]
models = []
for k in SEEDS:
    m = ConvNeXtTiny.from_hparams(hp)
    m.load_state_dict(torch.load(R / f"e4_variants/seed{k}_aug/model.pt", map_location="cpu"))
    models.append(m.cpu().eval())

idx, p, pred, y = feats["val"]
rng = np.random.default_rng(0)
correct, wrong = [], []
for k in (4, 5, 2, 1, 0, 6):          # one correct image per class, melanoma first
    cand = np.flatnonzero((pred == y) & (y == k))
    if len(cand):
        correct.append(int(rng.choice(cand)))
w = err[err.split == "val"]
for t, pr in [("mel", "nv"), ("mel", "nv"), ("akiec", "bkl"), ("bkl", "nv"), ("nv", "mel"), ("bkl", "mel")]:
    cand = [int(v) for v in w[(w.true == t) & (w.pred == pr)].pos if int(v) not in wrong]
    if cand:
        wrong.append(cand[0])
wrong = (wrong + [int(v) for v in w.pos if int(v) not in wrong])[:6]


def cam_map(i: int) -> np.ndarray:
    x = torch.from_numpy(np.ascontiguousarray(c.feature_matrix(px, [idx[i]]), dtype=np.float32))
    maps = []
    for m in models:
        with GradCAM(model=m, target_layers=[m.backbone.features[-1]]) as cam:
            maps.append(cam(input_tensor=x, targets=[ClassifierOutputTarget(int(pred[i]))])[0])
    h = np.mean(maps, 0)
    return (h - h.min()) / (h.max() - h.min() + 1e-8)


fig, ax = plt.subplots(4, 6, figsize=(12, 8.6))
for r0, (name, picks) in enumerate((("correct", correct), ("wrong", wrong))):
    for j, i in enumerate(picks):
        im = image(idx[i]).astype(np.float32)
        ax[2 * r0, j].imshow(im)
        ax[2 * r0, j].set_title(f"{name}: {N[y[i]]} -> {N[pred[i]]} ({p[i, pred[i]]:.2f})", fontsize=8)
        ax[2 * r0 + 1, j].imshow(show_cam_on_image(im, cam_map(i), use_rgb=True))
for a in ax.flat:
    a.axis("off")
fig.suptitle("E4a ensemble, val: Grad-CAM (mean of the three runs, 4x4 map) for the predicted class", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "grad_cam.png", dpi=110)
pd.DataFrame({"kind": ["correct"] * len(correct) + ["wrong"] * len(wrong),
              "val_pos": correct + wrong}).to_csv(OUT / "grad_cam_examples.csv", index=False)
print("done")

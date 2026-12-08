"""Vignette counterfactual for E4 (ConvNeXt-Tiny, real 128 px, lesion-clean split).

Same test as vignette_counterfactual.py (E1, E1b), at 128 px:
  add:     val+test images without a vignette are multiplied by the average real
           vignette profile (real_profile_28.npy, symmetric, upscaled to 128).
  control: the same mean darkening spread evenly over the image.
  remove:  images with a vignette get their corners filled with the lens colour.
The vignette flag comes from vignette/scores.csv (brightest corner < 0.75),
matched by image_id. Runs on CPU.

Usage (from runs/convnext-tiny-wrs-ce-loss-128-c):
    uv run python ../../results/vignette_e4.py
    uv run python ../../results/vignette_e4.py --tag E4a_ens \
        --models ../../results/e4_variants/seed{7,8,9}_aug/model.pt
With --models, the probabilities are the mean over those state dicts (ensemble).
"""

import argparse

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from derma_mnist.config import MODELING_CONTRACT_PATH, PIXEL_MEAN, PIXEL_STD
from derma_mnist.model import load_checkpoint
from derma_mnist.model_contract import ModelingContract

torch.set_num_threads(4)
N = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
MEL, NV = 4, 5
V = Path("../../results/vignette")
OFFSET = {"train": 0, "val": 7007, "test": 8010}   # official order: image_id = offset + i + 1

c = ModelingContract.load(MODELING_CONTRACT_PATH)
b, px = c.read("data/images.parquet", "data/pixels.npy")
table = pd.read_parquet("data/images.parquet")
y_all = b[c.target].numpy()
split = json.loads(Path("data/split.json").read_text())
ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="E4")
ap.add_argument("--models", nargs="*", default=[])
cli = ap.parse_args()
if cli.models:
    from derma_mnist.model import ConvNeXtTiny
    hp = json.loads(Path("reports/best_params.json").read_text())["params"]
    models = []
    for path in cli.models:
        mm = ConvNeXtTiny.from_hparams(hp)
        mm.load_state_dict(torch.load(path, map_location="cpu"))
        models.append(mm.cpu().eval())
else:
    models = [load_checkpoint("models/checkpoints/derma_cnn.pt")["model"].cpu().eval()]
mean, std = np.float32(PIXEL_MEAN), np.float32(PIXEL_STD)

sc = pd.read_csv(V / "scores.csv")
sc["image_id"] = [OFFSET[s] + int(n.split("_")[1]) + 1 for s, n in zip(sc.split, sc.image)]
brightest = sc.set_index("image_id").brightest_corner

idx = np.concatenate([split["val_idx"], split["test_idx"]])
X = np.clip(c.feature_matrix(px, idx) * std + mean, 0, 1).astype(np.float32)
Y = y_all[idx]
vig = (brightest.loc[table.image_id.values[idx]] < 0.75).values
print(f"val+test {len(idx)} images, {vig.sum()} with a vignette")

side = 128
f28 = np.load(V / "real_profile_28.npy")
f28 = (f28 + f28[::-1] + f28[:, ::-1] + f28[::-1, ::-1]) / 4
f = F.interpolate(torch.from_numpy(f28.astype(np.float32))[None, None], size=(side, side),
                  mode="bilinear", align_corners=False)[0, 0].numpy()
yy, xx = np.mgrid[:side, :side]
r = np.hypot(yy - (side - 1) / 2, xx - (side - 1) / 2) / (side / 2)
keep = np.clip((1.04 - r) / 0.12, 0, 1).astype(np.float32)


def predict(x01: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        z = ((x01 - mean) / std).astype(np.float32)
        return np.mean([mm.predict_proba(z, 32) for mm in models], axis=0)


base = predict(X)
clean = X[~vig]
added = clean * f
loss = (clean - added).mean(axis=(1, 2, 3), keepdims=True)
control = np.clip(clean - loss, 0, 1)
p_add, p_ctl = predict(added), predict(control)
vx = X[vig]
inner = (r > 0.6) & (r < 0.85)
fill = np.median(vx[:, :, inner], axis=2)[:, :, None, None]
removed = vx * keep + fill * (1 - keep)
p_rem = predict(removed)


def row(label, before, after, yy):
    pb, pa = before.argmax(1), after.argmax(1)
    d = dict(case=label, n=len(yy), changed=np.mean(pb != pa),
             err_before=np.mean(pb != yy), err_after=np.mean(pa != yy),
             mel_before=np.mean(pb == MEL), mel_after=np.mean(pa == MEL),
             nv_before=np.mean(pb == NV), nv_after=np.mean(pa == NV))
    if (yy == MEL).any():
        d.update(mel_recall_before=np.mean(pb[yy == MEL] == MEL), mel_recall_after=np.mean(pa[yy == MEL] == MEL))
    return d


yc = Y[~vig]
rows = [row("add, all", base[~vig], p_add, yc), row("control, all", base[~vig], p_ctl, yc)]
for k in (NV, MEL, 2):
    msk = yc == k
    rows.append(row(f"add, true {N[k]}", base[~vig][msk], p_add[msk], yc[msk]))
    rows.append(row(f"control, true {N[k]}", base[~vig][msk], p_ctl[msk], yc[msk]))
rows.append(row("remove, vignette images", base[vig], p_rem, Y[vig]))
df = pd.DataFrame(rows)
pd.set_option("display.width", 220)
print((df.set_index("case").drop(columns="n") * 100).round(1).assign(n=df.n.values).to_string())
df.to_csv(V / f"counterfactual_{cli.tag}_real.csv", index=False)
np.savez(V / f"counterfactual_{cli.tag}_real.npz", base=base, add=p_add, control=p_ctl, remove=p_rem, vig=vig, y=Y)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(2, 4, figsize=(10, 5.4))
for j, k in enumerate((0, 1)):
    ax[0, 2 * j].imshow(clean[k].transpose(1, 2, 0)); ax[0, 2 * j].set_title("original")
    ax[0, 2 * j + 1].imshow(added[k].transpose(1, 2, 0)); ax[0, 2 * j + 1].set_title("vignette added")
    ax[1, 2 * j].imshow(vx[k].transpose(1, 2, 0)); ax[1, 2 * j].set_title("original")
    ax[1, 2 * j + 1].imshow(removed[k].transpose(1, 2, 0)); ax[1, 2 * j + 1].set_title("vignette removed")
for a in ax.flat:
    a.axis("off")
fig.tight_layout()
fig.savefig(V / f"counterfactual_examples_{cli.tag}_128.png", dpi=90)

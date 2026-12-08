"""Counterfactual test for the dermatoscope vignette.

add:     clean val+test images (no vignette) get a round dark vignette.
control: the same images get the same mean darkening spread over the whole image.
remove:  val+test images with a vignette get their corners filled with skin colour.

Usage (from the repo): DERMA_DEVICE=cpu uv run python ../results/vignette_counterfactual.py RUN_NAME [strong|real]
"real" multiplies by the average darkening profile of the 203 real vignettes
(results/vignette/real_profile_28.npy, made symmetric over the 4 corners).
"""
import json, sys, numpy as np, pandas as pd, torch
torch.set_num_threads(6)
from derma_mnist.config import MODELING_CONTRACT_PATH, PIXEL_MEAN, PIXEL_STD
from derma_mnist.model import load_checkpoint
from derma_mnist.model_contract import ModelingContract

name = sys.argv[1]
mode = sys.argv[2] if len(sys.argv) > 2 else "strong"   # strong: black corners; real: average real profile
N = ["akiec","bcc","bkl","df","mel","nv","vasc"]
c = ModelingContract.load(MODELING_CONTRACT_PATH); b, px = c.read("data/images.parquet", "data/pixels.npy")
s = json.load(open("data/split.json"))
y_all = b[c.target].numpy()
sc = pd.read_csv("../results/vignette/scores.csv").set_index("image")
m = load_checkpoint(f"../results/{name}/derma_cnn.pt")["model"].cpu().eval()
mean, std = np.float32(PIXEL_MEAN), np.float32(PIXEL_STD)

side = 28
yy, xx = np.mgrid[:side, :side]
r = np.hypot(yy - (side - 1) / 2, xx - (side - 1) / 2) / (side / 2)   # 1.0 = edge midpoint
keep = np.clip((1.04 - r) / 0.12, 0, 1).astype(np.float32)             # 1 inside the lens, 0 in the corners
DARK = 0.06                                                            # corner brightness of real vignettes

def predict(x01):
    return m.predict_proba(((x01 - mean) / std).astype(np.float32), 64)

rows_clean, rows_vig = [], []
X, Y, names = [], [], []
for sp in ("val", "test"):
    idx = np.array(s[f"{sp}_idx"])
    X.append(c.feature_matrix(px, idx) * std + mean); Y.append(y_all[idx])
    names += [f"{sp}_{i:05d}" for i in range(len(idx))]
X = np.clip(np.concatenate(X), 0, 1).astype(np.float32); Y = np.concatenate(Y)
vig = np.array([sc.loc[n, "brightest_corner"] < 0.75 for n in names])

base = predict(X)
# add a vignette to clean images
clean = X[~vig]
if mode == "real":
    f = np.load("../results/vignette/real_profile_28.npy")
    f = (f + f[::-1] + f[:, ::-1] + f[::-1, ::-1]) / 4
    added = clean * f
else:
    added = clean * keep + DARK * (1 - keep)
loss = (clean - added).mean(axis=(1, 2, 3), keepdims=True)
control = np.clip(clean - loss, 0, 1)
p_add, p_ctl = predict(added), predict(control)
# remove the vignette from vignette images: fill the corners with the median colour of the lens area
vx = X[vig]
inner = (r > 0.6) & (r < 0.85)
fill = np.median(vx[:, :, inner], axis=2)[:, :, None, None]
removed = vx * keep + fill * (1 - keep)
p_rem = predict(removed)

def report(label, before, after, y):
    pb, pa = before.argmax(1), after.argmax(1)
    print(f"{label}: n={len(y)}  predictions changed {np.mean(pb != pa):.3f}  "
          f"error {np.mean(pb != y):.3f} -> {np.mean(pa != y):.3f}  "
          f"pred mel {np.mean(pb == 4):.3f} -> {np.mean(pa == 4):.3f}  "
          f"pred bkl {np.mean(pb == 2):.3f} -> {np.mean(pa == 2):.3f}  "
          f"pred nv {np.mean(pb == 5):.3f} -> {np.mean(pa == 5):.3f}  "
          f"mean p(mel) {before[:, 4].mean():.3f} -> {after[:, 4].mean():.3f}")
yc = Y[~vig]
print(f"== {name} ({mode})")
report("ADD vignette (clean images)", base[~vig], p_add, yc)
report("CONTROL same darkening, whole image", base[~vig], p_ctl, yc)
for k in (5, 4, 2):
    msk = yc == k
    report(f"  ADD, true {N[k]}", base[~vig][msk], p_add[msk], yc[msk])
report("REMOVE vignette (vignette images)", base[vig], p_rem, Y[vig])
# transitions for ADD
pb, pa = base[~vig].argmax(1), p_add.argmax(1)
t = pd.crosstab(pd.Series([N[i] for i in pb], name="before"), pd.Series([N[i] for i in pa], name="after"))
print("ADD: changed predictions, before -> after (counts)")
ch = pb != pa
print(pd.Series([f"{N[a]}->{N[b]}" for a, b in zip(pb[ch], pa[ch])]).value_counts().head(8).to_string())
np.savez(f"../results/vignette/counterfactual_{name}_{mode}.npz", base=base, add=p_add, control=p_ctl, remove=p_rem, vig=vig, y=Y)
# save example images
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(2, 4, figsize=(10, 5.4))
for j, i in enumerate(np.flatnonzero(~vig)[:2]):
    k = np.flatnonzero(~vig).tolist().index(i)
    ax[0, 2*j].imshow(clean[k].transpose(1, 2, 0)); ax[0, 2*j].set_title("original")
    ax[0, 2*j+1].imshow(added[k].transpose(1, 2, 0)); ax[0, 2*j+1].set_title("vignette added")
for j in range(2):
    ax[1, 2*j].imshow(vx[j].transpose(1, 2, 0)); ax[1, 2*j].set_title("original")
    ax[1, 2*j+1].imshow(removed[j].transpose(1, 2, 0)); ax[1, 2*j+1].set_title("vignette removed")
for a in ax.flat: a.axis("off")
fig.tight_layout(); fig.savefig(f"../results/vignette/counterfactual_examples_{mode}.png", dpi=90)

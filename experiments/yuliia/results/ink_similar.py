"""Rank images by how much they hold pixels with the colour of confirmed pen marks.

Positive pixels: blue-violet pixels outside the lesion in confirmed ink images.
Negative pixels: the same kind of pixels in reviewed images without ink.
A 3D HSV histogram ratio (positive / negative) scores each pixel; an image
score is the number of pixels with a ratio above 4, in parts of 6+ pixels.
Leave-one-out ranks show how well each known mark would be found.

Usage (from the repo): uv run python ../results/ink_similar.py
"""
import numpy as np, pandas as pd
from pathlib import Path
from matplotlib.colors import rgb_to_hsv
from scipy import ndimage as ndi
import importlib.util

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ic", HERE / "ink_candidates.py")
ic = importlib.util.module_from_spec(spec); spec.loader.exec_module(ic)
OUT = HERE / "ink_candidates"
d = np.load(".cache/dermamnist/dermamnist_128.npz")
imgs = {s: d[f"{s}_images"] for s in ("train", "val", "test")}
labels = {s: d[f"{s}_labels"].ravel() for s in imgs}
reviewed = pd.read_csv(OUT / "reviewed.csv")
POS = list(reviewed[reviewed.call == "ink"].image)
top60 = pd.read_csv(OUT / "scores.csv").sort_values("purple", ascending=False).head(60)
NEG = [f"{r.split}_{r.index:05d}" for r in top60.itertuples() if f"{r.split}_{r.index:05d}" not in POS]
BINS = (24, 10, 10)


def candidate_pixels(img):
    rgb = img.astype(np.float32) / 255
    hsv = rgb_to_hsv(rgb)
    h, s, v = np.moveaxis(hsv, -1, 0)
    gray = rgb.mean(2)
    dark = gray < ic.otsu(gray[ic.INSIDE])
    parts, _ = ndi.label(dark)
    keep = np.unique(parts[ic.CENTRE & dark])
    lesion = ndi.binary_dilation(np.isin(parts, keep[keep > 0]), iterations=4)
    mask = ~lesion & (v > 0.25) & (h > 0.5) & (h < 0.95) & (s > 0.2)
    return hsv, mask


def get(name):
    split, i = name.split("_")
    return imgs[split][int(i)]


def hist(names):
    total = np.zeros(BINS)
    for n in names:
        hsv, m = candidate_pixels(get(n))
        hh, _ = np.histogramdd(hsv[m], bins=BINS, range=((0, 1), (0, 1), (0, 1)))
        total += hh
    return total / max(total.sum(), 1)


def scorer(pos_names):
    ratio = (hist(pos_names) + 1e-4) / (hist(NEG) + 1e-4)

    def score(img):
        hsv, m = candidate_pixels(img)
        if not m.any():
            return 0.0
        idx = [np.clip((hsv[..., k] * BINS[k]).astype(int), 0, BINS[k] - 1) for k in range(3)]
        good = m & (ratio[idx[0], idx[1], idx[2]] > 4)
        parts, n = ndi.label(good)
        if not n:
            return 0.0
        sizes = ndi.sum(good, parts, range(1, n + 1))
        return float(sum(x for x in sizes if x >= 6))
    return score


names = [f"{s}_{i:05d}" for s in imgs for i in range(len(imgs[s]))]
# leave-one-out: how high would each known mark rank if we had not seen it?
for held in POS:
    sc = scorer([p for p in POS if p != held])
    all_scores = np.array([sc(get(n)) for n in names])
    rank = int((all_scores > all_scores[names.index(held)]).sum()) + 1
    print(f"leave-one-out {held}: score {all_scores[names.index(held)]:.0f}, rank {rank}")
sc = scorer(POS)
rows = []
for n in names:
    split, i = n.split("_")
    rows.append(dict(image=n, label=ic.NAMES[labels[split][int(i)]], ink_like=sc(get(n))))
df = pd.DataFrame(rows).sort_values("ink_like", ascending=False)
df.to_csv(OUT / "scores_similar.csv", index=False)
print("images with ink_like > 0:", int((df.ink_like > 0).sum()))

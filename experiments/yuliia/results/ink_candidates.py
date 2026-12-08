"""Rank DermaMNIST 128 px images by how likely they hold pen / ink marks.

This only finds candidates. Every candidate must be checked by eye.

Per image:
1. Lesion mask: dark pixels under an Otsu threshold, the connected part that
   touches the image centre, grown by 6 px. Marks on the lesion are missed.
2. Corner mask: pixels outside a centred circle (radius 58 px), where the dark
   dermatoscope vignette sits.
3. In what is left:
   - purple score: pixels with a blue-violet hue (0.58-0.90) whose saturation
     is clearly above the background;
   - black score: dark, almost grey pixels (value < 0.35, saturation < 0.35),
     only in connected parts thicker than a hair (distance transform >= 2 px)
     and with at least 15 px.

Usage (from the repo): uv run python ../results/ink_candidates.py
Writes results/ink_candidates/: scores.csv, top_purple_*.png, top_black_*.png
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import rgb_to_hsv
from scipy import ndimage as ndi

NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
OUT = Path(__file__).resolve().parent / "ink_candidates"
OUT.mkdir(exist_ok=True)
SIDE = 128
yy, xx = np.mgrid[:SIDE, :SIDE]
INSIDE = (yy - SIDE / 2 + 0.5) ** 2 + (xx - SIDE / 2 + 0.5) ** 2 < 58**2
CENTRE = np.zeros((SIDE, SIDE), bool)
CENTRE[44:84, 44:84] = True


def otsu(values: np.ndarray) -> float:
    hist, edges = np.histogram(values, bins=64, range=(0, 1))
    w = hist.cumsum()
    m = (hist * edges[:-1]).cumsum()
    total, mean_all = w[-1], m[-1]
    between = (mean_all * w / total - m) ** 2 / (w * (total - w) + 1e-9)
    return float(edges[int(np.nanargmax(between))])


def scores(img: np.ndarray) -> tuple[float, float]:
    rgb = img.astype(np.float32) / 255.0
    hsv = rgb_to_hsv(rgb)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    gray = rgb.mean(2)
    dark = gray < otsu(gray[INSIDE])
    parts, n = ndi.label(dark)
    keep = np.unique(parts[CENTRE & dark])
    lesion = np.isin(parts, keep[keep > 0])
    lesion = ndi.binary_dilation(lesion, iterations=6)
    area = INSIDE & ~lesion
    if area.sum() < 500:
        return 0.0, 0.0
    bg_sat = float(np.median(sat[area]))
    purple = area & (hue > 0.58) & (hue < 0.90) & (sat > bg_sat + 0.15) & (val < 0.85)
    purple_score = float(purple.sum())
    black = area & (val < 0.35) & (sat < 0.35)
    black = ndi.binary_opening(black)
    parts, n = ndi.label(black)
    black_score = 0.0
    if n:
        thick = ndi.distance_transform_edt(black)
        sizes = ndi.sum(black, parts, range(1, n + 1))
        widths = ndi.maximum(thick, parts, range(1, n + 1))
        black_score = float(sum(s for s, w in zip(sizes, widths) if s >= 15 and w >= 2))
    return purple_score, black_score


def sheet(df: pd.DataFrame, images: dict, column: str, name: str, per: int = 30) -> None:
    for page, start in enumerate(range(0, len(df), per), 1):
        chunk = df.iloc[start : start + per]
        fig, axes = plt.subplots(5, 6, figsize=(15, 13.5))
        for ax in axes.flat:
            ax.axis("off")
        for ax, (rank, row) in zip(axes.flat, enumerate(chunk.itertuples(), start + 1)):
            ax.imshow(images[row.split][row.index])
            ax.set_title(f"#{rank} {row.split}_{row.index:05d}\n{row.label} {column}={getattr(row, column):.0f}", fontsize=9)
        fig.tight_layout()
        fig.savefig(OUT / f"{name}_{page}.png", dpi=80)
        plt.close(fig)


def main() -> None:
    data = np.load(Path.cwd() / ".cache/dermamnist/dermamnist_128.npz")
    images, rows = {}, []
    for split in ("train", "val", "test"):
        X, y = data[f"{split}_images"], data[f"{split}_labels"].ravel()
        images[split] = X
        for i, (img, lab) in enumerate(zip(X, y)):
            p, b = scores(img)
            rows.append(dict(split=split, index=i, label=NAMES[lab], purple=p, black=b))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "scores.csv", index=False)
    top = 60
    sheet(df.sort_values("purple", ascending=False).head(top), images, "purple", "top_purple")
    sheet(df.sort_values("black", ascending=False).head(top), images, "black", "top_black")
    for col in ("purple", "black"):
        best = df.sort_values(col, ascending=False).head(top)
        print(f"top {top} by {col}: {best.label.value_counts().to_dict()}")
    print("base rate:", (df.label.value_counts(normalize=True).round(3)).to_dict())


if __name__ == "__main__":
    main()

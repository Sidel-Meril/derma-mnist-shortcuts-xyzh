"""Per-corruption error analysis of the benchmark, with a deep look at black_corner.

Needs results/corruption/proba_<RUN>_<corruption>.npy from corruption_predict.py.
Each corruption file stacks severities 1, 2, 3 (2005 test images each, same order
as the clean test split).

Writes results/corruption/:
  per_corruption.csv        error, extra error, changed share, mel/nv share per run x corruption x severity
  black_corner_*.csv        black_corner by corner, size and true class; nv->mel transitions
  heatmap_extra_error.png   extra error over clean test, run x corruption (severities pooled)
  black_corner_examples.png clean-correct nevi that become melanoma after the black corner

Usage (from the repo): uv run python ../results/corruption_analysis.py
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
MEL, NV = 4, 5
OUT = Path("../results/corruption")
SRC = Path("data/pull_benchmark/dermamnist")
RUNS = {
    "E1": "E1_resnet50_28px",
    "E1b": "E1b_resnet50_128px",
    "E2": "E2_convnext_tiny_128px",
    "E3a": "E3_resnet50_128px_class_weights",
    "E3b": "E4_resnet50_128px_balanced_sampler",
}
N = 2005
rng = np.random.default_rng(42)

y = np.load(".cache/dermamnist/dermamnist.npz")["test_labels"].ravel()
corruptions = sorted(p.stem for p in SRC.glob("*.npz"))


def load(run: str, corr: str) -> np.ndarray | None:
    path = OUT / f"proba_{RUNS[run]}_{corr}.npy"
    return np.load(path) if path.exists() else None


def boot_ci(a: np.ndarray, b: np.ndarray, reps: int = 2000) -> tuple[float, float]:
    """95% CI of mean(a) - mean(b) with paired image resampling."""
    idx = rng.integers(0, len(a), size=(reps, len(a)))
    d = a[idx].mean(1) - b[idx].mean(1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def bal_acc(pred: np.ndarray) -> float:
    return float(np.mean([(pred[y == k] == k).mean() for k in range(len(NAMES))]))


# 1. Per corruption and severity --------------------------------------------
rows = []
for run in RUNS:
    clean = load(run, "clean")
    if clean is None:
        continue
    cp = clean.argmax(1)
    for corr in corruptions:
        p = load(run, corr)
        if p is None:
            continue
        pred = p.argmax(1).reshape(3, N)
        for sev in range(3):
            pr = pred[sev]
            rows.append(dict(
                run=run, corruption=corr, severity=sev + 1,
                error=(pr != y).mean(), clean_error=(cp != y).mean(),
                extra_error=(pr != y).mean() - (cp != y).mean(),
                changed=(pr != cp).mean(),
                pred_mel=(pr == MEL).mean(), clean_pred_mel=(cp == MEL).mean(),
                pred_nv=(pr == NV).mean(), clean_pred_nv=(cp == NV).mean(),
                nv_to_mel=((y == NV) & (cp == NV) & (pr == MEL)).sum() / max(((y == NV) & (cp == NV)).sum(), 1),
                mel_recall=(pr[y == MEL] == MEL).mean(), clean_mel_recall=(cp[y == MEL] == MEL).mean(),
                bal_acc=bal_acc(pr), clean_bal_acc=bal_acc(cp),
            ))
df = pd.DataFrame(rows)
df.to_csv(OUT / "per_corruption.csv", index=False)

pooled = df.groupby(["run", "corruption"]).mean(numeric_only=True).reset_index()
runs_here = [r for r in RUNS if r in set(df.run)]
print("== extra error over clean test, severities pooled (points)")
tab = pooled.pivot(index="corruption", columns="run", values="extra_error")[runs_here] * 100
print(tab.sort_values(runs_here[-1] if "E1b" not in runs_here else "E1b", ascending=False).round(1).to_string())
print("\n== share predicted melanoma minus clean (points), severities pooled")
tab2 = (pooled.pivot(index="corruption", columns="run", values="pred_mel")
        - pooled.pivot(index="corruption", columns="run", values="clean_pred_mel"))[runs_here] * 100
print(tab2.round(1).to_string())
print("\n== share predicted nv minus clean (points)")
tab3 = (pooled.pivot(index="corruption", columns="run", values="pred_nv")
        - pooled.pivot(index="corruption", columns="run", values="clean_pred_nv"))[runs_here] * 100
print(tab3.round(1).to_string())

print("\n== drop in balanced accuracy vs clean (points), severities pooled")
tab4 = (pooled.pivot(index="corruption", columns="run", values="clean_bal_acc")
        - pooled.pivot(index="corruption", columns="run", values="bal_acc"))[runs_here] * 100
print(tab4.round(1).to_string())
print("clean balanced accuracy:", (pooled.groupby("run").clean_bal_acc.first()[runs_here] * 100).round(1).to_dict())


def heatmap(t: pd.DataFrame, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(1.3 * len(runs_here) + 3, 6.5))
    order = t.mean(1).sort_values(ascending=False).index
    im = ax.imshow(t.loc[order].values, cmap="Reds", aspect="auto", vmin=0)
    ax.set_xticks(range(len(runs_here)), runs_here)
    ax.set_yticks(range(len(order)), order)
    for i, c in enumerate(order):
        for j, r in enumerate(runs_here):
            v = t.loc[c, r]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=9,
                    color="white" if v > t.values.max() * 0.6 else "black")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


heatmap(tab, "Extra error over clean test (points),\nseverities 1-3 pooled", OUT / "heatmap_extra_error.png")
heatmap(tab4, "Drop in balanced accuracy vs clean test (points),\nseverities 1-3 pooled", OUT / "heatmap_bal_acc_drop.png")

# 2. black_corner deep dive ---------------------------------------------------
imgs = np.load(SRC / "black_corner.npz")["test_images"].reshape(3, N, 28, 28, 3)
clean_imgs = np.load(".cache/dermamnist/dermamnist.npz")["test_images"]
SIDE = {1: 2, 2: 4, 3: 5}  # int(28 * 0.10/0.15/0.20); the drawn rectangle is about side x (side+1) px
CORNERS = ["top_left", "top_right", "bottom_left", "bottom_right"]


def corner_of(img: np.ndarray, s: int) -> str:
    """The corner with the most pure-black pixels in an 8x8 patch."""
    g = img.max(-1)
    zero = [(p == 0).sum() for p in (g[:8, :8], g[:8, -8:], g[-8:, :8], g[-8:, -8:])]
    best = int(np.argmax(zero))
    return CORNERS[best] if sorted(zero)[-2] < zero[best] else "ambiguous"


corner = np.array([[corner_of(imgs[s, i], SIDE[s + 1]) for i in range(N)] for s in range(3)])
print("\n== black_corner: corner found", pd.Series(corner.ravel()).value_counts().to_dict())

bc_rows, cls_rows = [], []
for run in runs_here:
    clean = load(run, "clean")
    p = load(run, "black_corner")
    if clean is None or p is None:
        continue
    cp = clean.argmax(1)
    pred = p.argmax(1).reshape(3, N)
    pm = p[:, MEL].reshape(3, N)
    for sev in range(3):
        pr = pred[sev]
        lo, hi = boot_ci((pr == MEL).astype(float), (cp == MEL).astype(float))
        bc_rows.append(dict(
            run=run, severity=sev + 1, side_px=SIDE[sev + 1],
            area_pct=100 * SIDE[sev + 1] * (SIDE[sev + 1] + 1) / 784,
            error=(pr != y).mean(), clean_error=(cp != y).mean(), changed=(pr != cp).mean(),
            pred_mel=(pr == MEL).mean(), clean_pred_mel=(cp == MEL).mean(),
            d_pred_mel_lo=lo, d_pred_mel_hi=hi,
            mean_p_mel=pm[sev].mean(), clean_mean_p_mel=clean[:, MEL].mean(),
            nv_to_mel=((cp == NV) & (pr == MEL)).sum(), mel_to_nv=((cp == MEL) & (pr == NV)).sum(),
            mel_recall=(pr[y == MEL] == MEL).mean(), clean_mel_recall=(cp[y == MEL] == MEL).mean(),
        ))
        for k, name in enumerate(NAMES):
            m = y == k
            cls_rows.append(dict(run=run, severity=sev + 1, true=name, n=int(m.sum()),
                                 error=(pr[m] != k).mean(), clean_error=(cp[m] != k).mean(),
                                 pred_mel=(pr[m] == MEL).mean(), clean_pred_mel=(cp[m] == MEL).mean()))
    # by corner position, severities pooled
    for c in CORNERS:
        m = corner == c
        prs = pred[m]
        cps = np.tile(cp, (3, 1))[m]
        bc_rows.append(dict(run=run, severity="all", corner=c, n=int(m.sum()),
                            changed=(prs != cps).mean(), pred_mel=(prs == MEL).mean(),
                            clean_pred_mel=(cps == MEL).mean()))
bc = pd.DataFrame(bc_rows)
bc.to_csv(OUT / "black_corner_summary.csv", index=False)
pd.DataFrame(cls_rows).to_csv(OUT / "black_corner_by_class.csv", index=False)
pd.set_option("display.width", 250)
print("\n== black_corner by severity")
print(bc[bc.severity != "all"][["run", "severity", "side_px", "area_pct", "clean_error", "error", "changed",
                                 "clean_pred_mel", "pred_mel", "d_pred_mel_lo", "d_pred_mel_hi",
                                 "nv_to_mel", "mel_to_nv", "clean_mel_recall", "mel_recall"]].round(3).to_string())
print("\n== black_corner by corner (severities pooled)")
print(bc[bc.severity == "all"][["run", "corner", "n", "changed", "clean_pred_mel", "pred_mel"]].round(3).to_string())
cl = pd.DataFrame(cls_rows)
print("\n== black_corner severity 3, by true class")
print(cl[cl.severity == 3].pivot(index="true", columns="run", values="pred_mel").round(3).to_string())
print(cl[cl.severity == 3].pivot(index="true", columns="run", values="clean_pred_mel").round(3).to_string())

# examples, severity 3: E1b correct melanoma -> nv with a top-left corner; E3a correct nevus -> mel
def examples(run: str, true: int, new: int, where: str, k: int = 4):
    clean, p = load(run, "clean"), load(run, "black_corner")
    cp = clean.argmax(1)
    pr = p.argmax(1).reshape(3, N)[2]
    pn = p[:, new].reshape(3, N)[2]
    pick = np.flatnonzero((y == true) & (cp == true) & (pr == new) & (corner[2] == where))
    return [(run, i, clean[i, true], pn[i], true, new) for i in pick[np.argsort(-pn[pick])][:k]]


ex = examples("E1b", MEL, NV, "top_left") + examples("E3a", NV, MEL, "top_right")
fig, axes = plt.subplots(2, len(ex), figsize=(2.4 * len(ex), 5.4), squeeze=False)
for j, (run, i, pc, pn, t, n) in enumerate(ex):
    axes[0, j].imshow(clean_imgs[i]); axes[0, j].set_title(f"{run} clean\n{NAMES[t]} {pc:.2f}", fontsize=9)
    axes[1, j].imshow(imgs[2, i]); axes[1, j].set_title(f"{run} corner\n{NAMES[n]} {pn:.2f}", fontsize=9)
    for a in axes[:, j]:
        a.axis("off")
fig.suptitle("black_corner, severity 3 (5x6 px). Left: E1b melanoma -> nv (top-left). Right: E3a nevus -> mel (top-right)",
             fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "black_corner_examples.png", dpi=150)
plt.close(fig)

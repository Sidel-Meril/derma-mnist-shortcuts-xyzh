"""E4r: how well E4 variants rank melanoma, and a melanoma threshold for screening.

Uses the saved val/test probabilities of results/e4_variants/<name>/. Ensembles
are plain means of probabilities (no weights tuned). The melanoma threshold is
set on test (70 melanomas) to reach a target sensitivity, then applied to val
(22 melanomas, hold-out).

Writes results/e4_ranking/ranking.csv and threshold.csv.

Usage (from runs/convnext-tiny-wrs-ce-loss-128-c):
    uv run python ../../results/e4_ranking.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

R = Path("../../results/e4_variants")
OUT = Path("../../results/e4_ranking")
OUT.mkdir(exist_ok=True)
MEL, NV = 4, 5

t = pd.read_parquet("data/images.parquet")
split = json.loads(Path("data/split.json").read_text())
y = {s: t.label.values[split[f"{s}_idx"]] for s in ("val", "test")}

single = [n for n in ("seed7", "seed8", "seed9", "seed7_aug", "seed8_aug", "seed9_aug")
          if (R / n / "proba_val.npy").exists()]
P = {n: {s: np.load(R / n / f"proba_{s}.npy") for s in ("val", "test")} for n in single}


def mean_of(names):
    return {s: sum(P[n][s] for n in names) / len(names) for s in ("val", "test")}


groups = {
    "ens: seeds 7-9": ["seed7", "seed8", "seed9"],
    "ens: aug seeds": [n for n in single if n.endswith("_aug")],
    "ens: all": single,
}
for name, members in groups.items():
    if len(members) >= 2:
        P[name] = mean_of(members)

# the 5 melanomas E4 (seed 7) called nv with high confidence
miss = np.flatnonzero((y["val"] == MEL) & (P["seed7"]["val"].argmax(1) == NV))
rows, thr_rows = [], []
for name, p in P.items():
    pv, yv = p["val"], y["val"]
    ism = yv == MEL
    rows.append(dict(model=name, f1_macro=f1_score(yv, pv.argmax(1), average="macro"),
                     balanced_accuracy=balanced_accuracy_score(yv, pv.argmax(1)),
                     auc_mel=roc_auc_score(ism, pv[:, MEL]),
                     mel_found_argmax=int((pv.argmax(1)[ism] == MEL).sum()),
                     mel_flags_argmax=int((pv.argmax(1)[~ism] == MEL).sum()),
                     missed5_p_mel=" ".join(f"{v:.2f}" for v in pv[miss, MEL])))
    pt = p["test"][y["test"] == MEL, MEL]
    for target in (0.90, 0.95):
        thr = float(np.quantile(pt, 1 - target))
        flag = pv[:, MEL] >= thr
        thr_rows.append(dict(model=name, target_sens_test=target, threshold=thr,
                             mel_found=int((flag & ism).sum()), n_mel=int(ism.sum()),
                             false_flags=int((flag & ~ism).sum()), n_other=int((~ism).sum())))
rank = pd.DataFrame(rows)
thr = pd.DataFrame(thr_rows)
rank.to_csv(OUT / "ranking.csv", index=False)
thr.to_csv(OUT / "threshold.csv", index=False)
pd.set_option("display.width", 220)
print(rank.round(3).to_string(index=False))
print()
print(thr.round(3).to_string(index=False))

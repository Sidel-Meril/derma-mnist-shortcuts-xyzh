"""Summary of the overnight runs next to E4s and E4a: mean and std over seeds,
and the ensemble (mean probability) of each group. Labels come from
data/images.parquet and data/split.json of the worktree (both worktrees use the
same lesion-clean split).

Usage (from runs/convnext-tiny-wrs-ce-loss-128-c):
    uv run python ../../results/night_summary.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

N = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
MEL = 4
R = Path("../../results")

groups = {
    "E4s (none, wrs, ce)": [R / f"e4_variants/seed{s}" for s in (7, 8, 9)],
    "E4a (dihedral, wrs, ce)": [R / f"e4_variants/seed{s}_aug" for s in (7, 8, 9)],
}
for d in sorted((R / "night_variants").glob("*/metrics.json")):
    m = json.loads(d.read_text())
    key = f"{m['tag']} {m['arch']} ({m['aug']}, {m['sampler']}, {m['loss']})"
    groups.setdefault(key, []).append(d.parent)

labels = {}


def y_of(arch: str, s: str) -> np.ndarray:
    wt = "convnext-tiny-wrs-ce-loss-128-c" if arch == "ConvNeXtTiny" else "resnet-50-wrs-ce-loss-128-c"
    if (arch, s) not in labels:
        root = R.parent / "runs" / wt
        table = pd.read_parquet(root / "data/images.parquet")
        split = json.loads((root / "data/split.json").read_text())
        labels[(arch, s)] = table["label"].to_numpy()[split[f"{s}_idx"]]
    return labels[(arch, s)]


rows = []
for g, dirs in groups.items():
    dirs = [d for d in dirs if (d / "proba_val.npy").exists()]
    if not dirs:
        continue
    arch = "ResNet18" if "ResNet18" in g else "ConvNeXtTiny"
    per = []
    for d in dirs:
        m = json.loads((d / "metrics.json").read_text())
        yv = y_of(arch, "val")
        pv = np.load(d / "proba_val.npy")
        per.append({"val_f1": m["val"]["f1_macro"], "val_bacc": m["val"]["balanced_accuracy"],
                    "test_f1": m["test"]["f1_macro"], "gap": m["train"]["f1_macro"] - m["val"]["f1_macro"],
                    "best_epoch": m["best_epoch"], "mel_auc": roc_auc_score(yv == MEL, pv[:, MEL]),
                    "val_acc": m["val"]["accuracy"]})
    df = pd.DataFrame(per)
    row = {"group": g, "n": len(dirs)}
    for k in df.columns:
        row[k] = f"{df[k].mean():.3f}±{df[k].std(ddof=1):.3f}" if k != "best_epoch" else "/".join(map(str, df[k]))
    row["val_f1_each"] = "/".join(f"{v:.3f}" for v in df.val_f1)
    yv = y_of(arch, "val")
    pe = np.mean([np.load(d / "proba_val.npy") for d in dirs], axis=0)
    pr = pe.argmax(1)
    row["ens_val_f1"] = round(f1_score(yv, pr, average="macro"), 3)
    row["ens_val_bacc"] = round(balanced_accuracy_score(yv, pr), 3)
    row["ens_mel_auc"] = round(roc_auc_score(yv == MEL, pe[:, MEL]), 3)
    row["ens_mel_found"] = f"{int(((yv == MEL) & (pr == MEL)).sum())}/{int((yv == MEL).sum())}"
    row["ens_false_mel"] = int(((yv != MEL) & (pr == MEL)).sum())
    rec = [((yv == k) & (pr == k)).sum() / (yv == k).sum() for k in range(7)]
    row["ens_recall"] = " ".join(f"{N[k]}:{r:.2f}" for k, r in enumerate(rec))
    rows.append(row)

out = pd.DataFrame(rows)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 80)
print(out.drop(columns="ens_recall").to_string(index=False))
print()
print(out[["group", "ens_recall"]].to_string(index=False))
out.to_csv(R / "night_variants/summary.csv", index=False)

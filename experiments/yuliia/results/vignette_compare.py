"""Compare model errors on images with and without the dermatoscope vignette.
Usage: python3 ../vignette_compare.py RUN_NAME   (from results/vignette)
"""
import sys, numpy as np, pandas as pd
name = sys.argv[1]
N = ["akiec","bcc","bkl","df","mel","nv","vasc"]
sc = pd.read_csv("scores.csv").set_index("image")
rng = np.random.default_rng(0)
rows = []
for sp in ("val","test"):
    P = np.load(f"proba_{name}_{sp}.npy")
    for i, p in enumerate(P):
        r = sc.loc[f"{sp}_{i:05d}"]
        rows.append(dict(split=sp, true=r.label, pred=N[p.argmax()], p_mel=p[4], vig=r.brightest_corner < 0.75))
df = pd.DataFrame(rows); df["err"] = df.true != df.pred
def boot(a, b, k=2000):
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(k)]
    return np.percentile(d, [2.5, 97.5])
for sub, lab in ((df[df.split=="val"], "val"), (df, "val+test")):
    v, n = sub[sub.vig], sub[~sub.vig]
    lo, hi = boot(v.err.values.astype(float), n.err.values.astype(float))
    print(f"[{lab}] vignette n={len(v)} error {v.err.mean():.3f} | no vignette n={len(n)} error {n.err.mean():.3f} | diff 95% CI [{lo:+.3f}, {hi:+.3f}]")
d = df
print("\nWithin true class (val+test): share predicted mel, and error rate")
for c in ["nv","mel","bkl"]:
    v = d[(d.true==c)&d.vig]; n = d[(d.true==c)&~d.vig]
    print(f"  true {c}: vignette n={len(v)} pred-mel {(v.pred=='mel').mean():.2f} err {v.err.mean():.2f} | no vignette n={len(n)} pred-mel {(n.pred=='mel').mean():.2f} err {n.err.mean():.2f}")
v, n = d[d.vig], d[~d.vig]
print(f"\nall val+test: share predicted mel  vignette {(v.pred=='mel').mean():.3f}  no {(n.pred=='mel').mean():.3f};  true mel share  vignette {(v.true=='mel').mean():.3f}  no {(n.true=='mel').mean():.3f}")

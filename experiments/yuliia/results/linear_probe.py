"""Linear probe on the lesion-clean split: frozen backbone + logistic regression.

Features are computed once (CPU, so a GPU training job is not slowed) and
cached. Inputs are the stored 128 px pixels, mapped back to 0..1 and normalised
with ImageNet mean/std, as the frozen backbones expect.

C and class weighting are chosen on test macro F1 (test is the tuning split in
this project); val is the hold-out and is only reported.

Backbones:
  convnext   torchvision ConvNeXt-Tiny ImageNet-1k, 768-d pooled features, 128 px
  dinov2     DINOv2 ViT-S/14 (torch.hub), 384-d CLS token, images resized to 224
             (needs the hub repo and weights in ~/.cache/torch/hub)

Writes results/linear_probe/feat_<bb>.npy, metrics_<bb>.json, proba_val_<bb>.npy.

Usage (from runs/convnext-tiny-wrs-ce-loss-128-c):
    uv run python ../../results/linear_probe.py convnext
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from derma_mnist.config import MODELING_CONTRACT_PATH, PIXEL_MEAN, PIXEL_STD
from derma_mnist.model_contract import ModelingContract

bb = sys.argv[1]
OUT = Path("../../results/linear_probe")
OUT.mkdir(exist_ok=True)
IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

contract = ModelingContract.load(MODELING_CONTRACT_PATH)
batch, pixels = contract.read("data/images.parquet", "data/pixels.npy")
labels = batch[contract.target].detach().cpu().numpy()
split = json.loads(Path("data/split.json").read_text())

if bb == "convnext":
    from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

    net = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    net.classifier[2] = torch.nn.Identity()
    size = None
elif bb == "dinov2":
    net = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    size = 224
else:
    raise SystemExit("backbone must be convnext or dinov2")
net.eval()
torch.set_num_threads(4)

feat_path = OUT / f"feat_{bb}.npy"
if not feat_path.exists():
    start, chunks = time.time(), []
    with torch.no_grad():
        for i in range(0, len(pixels), 64):
            x = torch.from_numpy(np.ascontiguousarray(pixels[i:i + 64])) * PIXEL_STD + PIXEL_MEAN
            if size:
                x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
            chunks.append(net((x - IMNET_MEAN) / IMNET_STD).numpy())
            if i % 1280 == 0:
                print(f"{bb}: {i}/{len(pixels)} images, {time.time() - start:.0f} s", flush=True)
    np.save(feat_path, np.concatenate(chunks))
feats = np.load(feat_path)
print(f"{bb}: features {feats.shape}")

idx = {s: np.array(split[f"{s}_idx"]) for s in ("train", "val", "test")}
scaler = StandardScaler().fit(feats[idx["train"]])
X = {s: scaler.transform(feats[r]) for s, r in idx.items()}
y = {s: labels[r] for s, r in idx.items()}

best = None
for weight in (None, "balanced"):
    for c in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0):
        clf = LogisticRegression(C=c, class_weight=weight, max_iter=3000).fit(X["train"], y["train"])
        score = f1_score(y["test"], clf.predict(X["test"]), average="macro")
        print(f"  C={c:<6} weight={weight}: test macro F1 {score:.3f}", flush=True)
        if best is None or score > best[0]:
            best = (score, c, weight, clf)

_, c, weight, clf = best
res = {"backbone": bb, "C": c, "class_weight": weight, "feature_dim": int(feats.shape[1])}
for s in ("train", "val", "test"):
    proba = clf.predict_proba(X[s])
    pred = proba.argmax(1)
    res[s] = {"f1_macro": f1_score(y[s], pred, average="macro"),
              "balanced_accuracy": balanced_accuracy_score(y[s], pred),
              "accuracy": float((pred == y[s]).mean()),
              "auc_macro": roc_auc_score(y[s], proba, multi_class="ovr", average="macro")}
    if s == "val":
        np.save(OUT / f"proba_val_{bb}.npy", proba)
(OUT / f"metrics_{bb}.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))

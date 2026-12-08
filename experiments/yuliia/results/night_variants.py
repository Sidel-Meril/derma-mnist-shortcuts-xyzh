"""Overnight variants of the team recipe on the lesion-clean 128 px split.

Same loop as e4_variants.py (05_train settings, record_scores=True, early
stopping on test loss, patience 5, best epoch restored). Changes one factor:

--aug none|dihedral|strong
    dihedral: random flip + rot90 (as E4a).
    strong:   dihedral + random resized crop (scale 0.7-1, ratio 3/4-4/3,
              resized back to the input size) + brightness and contrast
              factors in [0.8, 1.2]. No hue or saturation change.
--sampler wrs|shuffle
    wrs: team WeightedRandomSampler, weight 1/sqrt(n_c) (default).
    shuffle: plain shuffled loader, every image once per epoch.
--loss ce|ce_w
    ce_w: class weights 1/sqrt(n_c) in the loss, scaled to mean 1 over the
          train rows, so the rebalancing strength matches the sampler.
          The test loss used for early stopping is the same weighted loss.

The architecture comes from the worktree: run it from the ConvNeXt worktree
for ConvNeXt-Tiny, from resnet-50-wrs-ce-loss-128-c for ResNet-18 (that
worktree's model is ResNet-18; the folder name is old).

Writes results/night_variants/<name>/ like e4_variants.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

import derma_mnist.model as M
from derma_mnist.config import EARLY_STOPPING_PATIENCE, MODELING_CONTRACT_PATH
from derma_mnist.model import training_device
from derma_mnist.model_contract import ModelingContract

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--aug", choices=["none", "dihedral", "strong"], default="none")
parser.add_argument("--sampler", choices=["wrs", "shuffle"], default="wrs")
parser.add_argument("--loss", choices=["ce", "ce_w"], default="ce")
parser.add_argument("--tag", required=True, help="experiment name, e.g. E5")
args = parser.parse_args()

Arch = getattr(M, "ConvNeXtTiny", None) or getattr(M, "ResNet18")
arch = Arch.__name__
name = f"{args.tag}_{arch}_{args.aug}_{args.sampler}_{args.loss}_seed{args.seed}"
out = Path("../../results/night_variants") / name
out.mkdir(parents=True, exist_ok=True)


class Augment:
    """Wraps the train loader and changes the batch tensor (pixels in [-1, 1])."""

    def __init__(self, loader, seed: int, strong: bool):
        self.loader = loader
        self.gen = torch.Generator().manual_seed(seed)
        self.strong = strong

    def __len__(self):
        return len(self.loader)

    def _rand(self, lo, hi):
        return lo + (hi - lo) * float(torch.rand(1, generator=self.gen))

    def _crop(self, img):
        c, h, w = img.shape
        for _ in range(10):
            area = self._rand(0.7, 1.0) * h * w
            ratio = float(np.exp(self._rand(np.log(3 / 4), np.log(4 / 3))))
            ch = int(round((area / ratio) ** 0.5))
            cw = int(round((area * ratio) ** 0.5))
            if ch <= h and cw <= w:
                top = int(torch.randint(0, h - ch + 1, (1,), generator=self.gen))
                left = int(torch.randint(0, w - cw + 1, (1,), generator=self.gen))
                patch = img[:, top:top + ch, left:left + cw].unsqueeze(0)
                return F.interpolate(patch, size=(h, w), mode="bilinear",
                                     align_corners=False, antialias=True)[0]
        return img

    def _colour(self, img):
        u = (img + 1) / 2
        u = u * self._rand(0.8, 1.2)
        mean = u.mean()
        u = (u - mean) * self._rand(0.8, 1.2) + mean
        return u.clamp(0, 1) * 2 - 1

    def __iter__(self):
        for x, y in self.loader:
            x = x.clone()
            n, side = len(x), int(np.sqrt(x.shape[1] // 3)) if x.dim() == 2 else None
            imgs = x.view(n, 3, side, side) if side else x
            k = torch.randint(0, 4, (n,), generator=self.gen)
            flip = torch.rand(n, generator=self.gen) < 0.5
            for i in range(n):
                img = torch.flip(imgs[i], dims=(2,)) if flip[i] else imgs[i]
                img = torch.rot90(img, int(k[i]), dims=(1, 2))
                if self.strong:
                    img = self._colour(self._crop(img))
                imgs[i] = img
            yield (imgs.reshape(x.shape) if side else imgs), y


contract = ModelingContract.load(MODELING_CONTRACT_PATH)
batch, pixels = contract.read("data/images.parquet", "data/pixels.npy")
labels = batch[contract.target].detach().cpu().numpy()
split = json.loads(Path("data/split.json").read_text())
hparams = json.loads(Path("reports/best_params.json").read_text())["params"]
idx = {s: split[f"{s}_idx"] for s in ("train", "val", "test")}
train_y = labels[idx["train"]]

if args.loss == "ce_w":
    counts = np.bincount(train_y, minlength=7).astype(np.float64)
    w = 1.0 / np.sqrt(counts)
    w = w / (w[train_y].mean())
    weight = torch.tensor(w, dtype=torch.float32, device=training_device())
    base_ce = torch.nn.CrossEntropyLoss

    def weighted_ce(*a, **kw):
        return base_ce(*a, weight=weight, **kw)

    M.nn.CrossEntropyLoss = weighted_ce  # used inside fit_from_dataset only
    print("class weights:", np.round(w, 3).tolist(), flush=True)

model = Arch.from_hparams(hparams)
train_loader, test_loader = model.data_loaders(
    contract.feature_matrix(pixels, idx["train"]), train_y,
    contract.feature_matrix(pixels, idx["test"]), labels[idx["test"]],
    batch_size=int(hparams["batch_size"]), seed=args.seed,
)
if args.sampler == "shuffle":
    gen = torch.Generator().manual_seed(args.seed)
    ds = train_loader.dataset
    bs = int(hparams["batch_size"])
    train_loader = DataLoader(ds, batch_size=bs, shuffle=True, generator=gen,
                              drop_last=len(ds) > bs)
if args.aug != "none":
    train_loader = Augment(train_loader, args.seed, strong=args.aug == "strong")

start = time.time()
print(f"{name}: training on {training_device()}", flush=True)
history = model.fit_from_dataset(
    train_loader, test_loader, hparams, epochs=100, seed=args.seed,
    record_scores=True, patience=EARLY_STOPPING_PATIENCE, monitor="loss",
)
minutes = (time.time() - start) / 60
torch.save(model.state_dict(), out / "model.pt")

metrics = {"name": name, "arch": arch, **vars(args),
           "epochs_run": len(history["eval"]),
           "best_epoch": int(np.argmin(history["eval"])) + 1, "minutes": round(minutes, 1)}
for s, rows in idx.items():
    proba = model.predict_proba(contract.feature_matrix(pixels, rows), 64)
    np.save(out / f"proba_{s}.npy", proba)
    y, pred = labels[rows], proba.argmax(1)
    metrics[s] = {
        "f1_macro": f1_score(y, pred, average="macro"),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "accuracy": float((y == pred).mean()),
        "auc_macro": roc_auc_score(y, proba, multi_class="ovr", average="macro"),
        "recall": [float(r) for r in
                   (np.bincount(y[pred == y], minlength=7) / np.bincount(y, minlength=7))],
    }
(out / "history.json").write_text(json.dumps(history))
(out / "metrics.json").write_text(json.dumps(metrics, indent=2))
print(json.dumps({k: v for k, v in metrics.items() if k in ("val", "test", "best_epoch")}, indent=2), flush=True)

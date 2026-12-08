"""Retrain E4 (ConvNeXt-Tiny, real 128 px, lesion-clean split) with the same
best params, changing one thing: the seed, or geometric augmentation on train.

Same as stage 05_train: WRS loader, AdamW, label-smoothed CE, early stopping
on test loss (patience 5, best epoch restored), and record_scores=True as in
05_train: scoring the train loader each epoch moves the sampler generator, so
without it the same seed draws other batches. No W&B, no DVC outputs touched.

--augment: each train image gets a random flip and a random 90-degree turn
(the 8 symmetries of a square). No colour change, no resampling. Val and test
are never augmented.

Writes results/e4_variants/<name>/: proba_{train,val,test}.npy, history.json,
metrics.json, model.pt.

Usage (from runs/convnext-tiny-wrs-ce-loss-128-c):
    uv run python ../../results/e4_variants.py --seed 8
    uv run python ../../results/e4_variants.py --seed 7 --augment
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from derma_mnist.config import EARLY_STOPPING_PATIENCE, MODELING_CONTRACT_PATH
from derma_mnist.model import ConvNeXtTiny, training_device
from derma_mnist.model_contract import ModelingContract

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--augment", action="store_true")
args = parser.parse_args()
name = f"seed{args.seed}" + ("_aug" if args.augment else "")
out = Path("../../results/e4_variants") / name
out.mkdir(parents=True, exist_ok=True)


class Dihedral:
    """Wraps the train loader: random flip + rot90 per image, on the batch tensor."""

    def __init__(self, loader, seed: int):
        self.loader = loader
        self.gen = torch.Generator().manual_seed(seed)

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        for x, y in self.loader:
            x = x.clone()
            k = torch.randint(0, 4, (len(x),), generator=self.gen)
            flip = torch.rand(len(x), generator=self.gen) < 0.5
            for i in range(len(x)):
                img = torch.flip(x[i], dims=(2,)) if flip[i] else x[i]
                x[i] = torch.rot90(img, int(k[i]), dims=(1, 2))
            yield x, y


contract = ModelingContract.load(MODELING_CONTRACT_PATH)
batch, pixels = contract.read("data/images.parquet", "data/pixels.npy")
labels = batch[contract.target].detach().cpu().numpy()
split = json.loads(Path("data/split.json").read_text())
hparams = json.loads(Path("reports/best_params.json").read_text())["params"]
idx = {s: split[f"{s}_idx"] for s in ("train", "val", "test")}

model = ConvNeXtTiny.from_hparams(hparams)
train_loader, test_loader = model.data_loaders(
    contract.feature_matrix(pixels, idx["train"]), labels[idx["train"]],
    contract.feature_matrix(pixels, idx["test"]), labels[idx["test"]],
    batch_size=int(hparams["batch_size"]), seed=args.seed,
)
if args.augment:
    train_loader = Dihedral(train_loader, args.seed)

start = time.time()
print(f"{name}: training on {training_device()}", flush=True)
history = model.fit_from_dataset(
    train_loader, test_loader, hparams, epochs=100, seed=args.seed,
    record_scores=True, patience=EARLY_STOPPING_PATIENCE, monitor="loss",
)
minutes = (time.time() - start) / 60
torch.save(model.state_dict(), out / "model.pt")

model.to(training_device())
metrics = {"name": name, "seed": args.seed, "augment": args.augment,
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
    }
(out / "history.json").write_text(json.dumps(history))
(out / "metrics.json").write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2), flush=True)

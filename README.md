# DermaMNIST CNN demo

A deep-learning copy of [dl-model-template-smbo](../dl-model-template-smbo). The task is [DermaMNIST](https://github.com/MedMNIST/MedMNIST): 10,015 dermatoscopic images from HAM10000, resized to 3×128×128 and labeled with seven diagnoses. The release is CC BY-NC 4.0. `scripts/pull_dermamnist.py` downloads the official npz from [Zenodo record 10519652](https://zenodo.org/records/10519652).

The network keeps each 3×128×128 image. Each hidden block is a 3×3 convolution, ReLU, dropout, and a 2×2 pool, then a linear layer with 7 logits. Channel width follows [CIFAR-10: CNN, CNN, ResNet9 Classifier](https://www.kaggle.com/code/nghihuynh/cifar-10-mlp-cnn-resnet9-classifier) (Apache 2.0). Optuna picks depth, width, dropout, and batch size. Learning rate stays at 0.0001 and weight decay at 0.05.

Pixels are scaled with mean 0.5 and standard deviation 0.5. Two hidden layers at width 512 are 3 → 512 → 256, then a 32×32 map and 7 logits. The search also tries one or three hidden layers and widths 128, 256, and 512.

## Pipeline

```text
01 get data     Zenodo DermaMNIST npz
02 engineer     label names, per-image mean, NCHW pixels in [-1, 1]
03 split        train, val, and test stay separate
04 tune         Optuna on stratified cross-validation of train and test
05 train        AdamW and label-smoothed cross-entropy on the train split only; curves at reports/plots/loss.png, accuracy.png, and f1.png
06 eval         train, test, and val macro and micro accuracy and ROC AUC, and confusion matrices
06 grad-cam     test-split original, Grad-CAM, and overlay for a few correct and incorrect predictions
```

Nothing connects to a database. The npz holds 7,007 train, 1,003 validation, and 2,005 test images. Stage 03 keeps those three sides separate. Tuning cross-validates train and test and does not read val. DVC remote `demo` is the local directory `dvc-remote/`. It is not an S3 bucket.

Demo defaults are 5 Optuna trials of 2 epochs, then 8 training epochs. That is a short CPU run, not a fully trained DermaMNIST score. Raise `--n-trials` and `--epochs` on stages 04 and 05 for a longer fit.

## Saved model

```python
from derma_mnist import CNN

CNN.load()
```

The fitted network is not in the wheel. `CNN.load()` uses a local `models/checkpoints/derma_mlp.pt` when that file is already present. This checkout gets it with `dvc pull`. When the file is absent, the package reads the latest fit from this Git repo with `dvc.api.open` and the remote named in `.dvc/config`, then stores it in the user cache under its md5.

The checkpoint is a torch dict with `state_dict`, `columns`, and `hparams`. `CNN.load()` rebuilds the CNN and returns `model`, `columns`, and `hparams`. `CNN.save` writes that checkpoint.

The demo remote is the local directory `dvc-remote/`. A rolled repo that points `.dvc/config` at an `s3://` URL needs `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` in the environment or in `.env` (see `.env.example`).

Set `DERMA_MODEL` to force a local checkpoint and skip the remote. Set `DERMA_REV` to a branch, tag, or commit when the default branch is the wrong fit. The first `CNN.load` in a process resolves the file; later calls in that process reuse it.

`make dvc-push` publishes the DVC outs. Copy `.env.example` to `.env` first so the target can pass `--env-file .env`.

## Run

```text
uv sync
uv run python scripts/pull_dermamnist.py
uv run python scripts/generating_benchmark.py
make all
uv run pytest
uv run dvc repro
```

`scripts/pull_dermamnist.py` downloads `dermamnist_128.npz` into `.cache/dermamnist` and writes `data/raw_images.parquet` and `data/raw_images.npy`. `make get-data` uses that same file. `scripts/generating_benchmark.py` builds the 15 corruption npz files from the cached 128×128 images and writes `data/pull_benchmark/dermamnist/<corruption>.npz` plus a five-cell example grid `<corruption>.png`. `notebooks/dermamnist_cnn.ipynb` walks through the network. Open it from the repo root after `uv sync`.

# DermaMNIST majority-class baseline

A deep-learning copy of [dl-model-template-smbo](../dl-model-template-smbo). The task is [DermaMNIST](https://github.com/MedMNIST/MedMNIST): 10,015 dermatoscopic images from HAM10000, resized to 3×128×128 and labeled with seven diagnoses. The release is CC BY-NC 4.0. `scripts/pull_dermamnist.py` downloads the official npz from [Zenodo record 10519652](https://zenodo.org/records/10519652).

The model is `sklearn.dummy.DummyClassifier(strategy="most_frequent")`. It is fit on the train labels only and ignores the pixels: every image is predicted as the train majority class, the argmax of the train class prior. On the lesion-fixed split that class is melanocytic nevi (5,309 of 8,215 train images). Its scores are the floor a trained model has to beat.

## Pipeline

```text
01 get data     Zenodo DermaMNIST npz
02 engineer     label names, per-image mean, NCHW pixels in [-1, 1]
03 split        train, val, and test stay separate
05 train        DummyClassifier(most_frequent) on the train labels -> models/checkpoints/derma_most_frequent.joblib
06 eval         train, test, and val metrics, per-class metrics, confusion matrices, ROC and precision-recall curves, typical errors
```

Nothing connects to a database. The npz holds 7,007 train, 1,003 validation, and 2,005 test images, split by photo, so some lesions appear in more than one split. Stage 02 downloads the lesion map of Abhishek et al. 2025 and moves every photo of such a lesion to train, giving the DermaMNIST-C split of 8,215 train, 573 validation, and 1,227 test images (`--official-split` keeps the MedMNIST split). Stage 03 keeps those three sides separate. DVC remote `demo` is the local directory `dvc-remote/`. It is not an S3 bucket.

`dvc repro` logs one Weights & Biases run. Each stage prints its name and URL, and `python -m derma_mnist.tracking` prints them again after the repro (`make dvc-repro` and the Colab notebook run it).

## Saved model

```python
from derma_mnist import MostFrequent

MostFrequent.load()
```

The fitted model is not in the wheel. `MostFrequent.load()` uses a local `models/checkpoints/derma_most_frequent.joblib` when that file is already present. This checkout gets it with `dvc pull`. When the file is absent, the package reads the latest fit from this Git repo with `dvc.api.open` and the remote named in `.dvc/config`, then stores it in the user cache under its md5.

The checkpoint is a joblib dict with `classifier`, `n_classes`, and `columns`. `MostFrequent.load()` returns `model`, `columns`, and `hparams`. `MostFrequent.save` writes that checkpoint.

The demo remote is the local directory `dvc-remote/`. A rolled repo that points `.dvc/config` at an `s3://` URL needs `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` in the environment or in `.env` (see `.env.example`).

Set `DERMA_MODEL` to force a local checkpoint and skip the remote. Set `DERMA_REV` to a branch, tag, or commit when the default branch is the wrong fit. The first `MostFrequent.load` in a process resolves the file; later calls in that process reuse it.

`make dvc-push` publishes the DVC outs. Copy `.env.example` to `.env` first so the target can pass `--env-file .env`.

## Run

```text
uv sync
uv run python scripts/pull_dermamnist.py
make all
uv run pytest
uv run dvc repro
```

`scripts/pull_dermamnist.py` downloads `dermamnist_128.npz` into `.cache/dermamnist` and writes `data/raw_images.parquet` and `data/raw_images.npy`. `make get-data` uses that same file.

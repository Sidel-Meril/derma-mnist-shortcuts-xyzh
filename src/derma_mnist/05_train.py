"""Stage 05: fit the tuned pretrained backbone on the train split.

The backbone, input size, class weights, and sampler come from the params
file (``arch``, ``input_size``, ``class_weights``, ``sampler``; older files
without them mean a plain ResNet-18). ``--performance`` gets the wall-clock
training time and the mean single-image inference latency on the training
device, measured on test images after the fit.

Weights are updated on the train split only. Training stops early when the
test focal loss has not improved for ``patience`` epochs, and the checkpoint
keeps that best epoch. Macro and micro accuracy and F1 are scored for the
curves and do not stop training.

Usage::

    python src/derma_mnist/05_train.py \
        --data data/images.parquet --pixels data/pixels.npy \
        --split data/split.json --params reports/best_params.json \
        --model models/checkpoints/derma_cnn.pt --plot reports/plots/loss.png \
        --accuracy-plot reports/plots/accuracy.png \
        --f1-plot reports/plots/f1.png
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from derma_mnist.config import EARLY_STOPPING_PATIENCE, MODELING_CONTRACT_PATH, RANDOM_SEED
from derma_mnist.model import Pretrained, option, training_device
from derma_mnist.model_contract import ModelingContract
from derma_mnist.tracking import log_charts, log_history, run_config, start


def _save_curve(
    series: list[tuple[str, list[float]]],
    plot_path: Path,
    ylabel: str,
) -> None:
    plt.switch_backend("Agg")
    fig, ax = plt.subplots()
    for label, values in series:
        ax.plot(values, label=label)
    ax.set_xlabel("epoch")
    ax.set_ylabel(ylabel)
    ax.legend()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _save_loss(history: dict[str, list[float]], plot_path: Path) -> None:
    _save_curve(
        [("train", history["train"]), ("test", history["eval"])],
        plot_path,
        "focal_loss",
    )


def _averaged(history: dict[str, list[float]], metric: str) -> list[tuple[str, list[float]]]:
    return [
        ("train macro", history[f"{metric}_macro_train"]),
        ("train micro", history[f"{metric}_micro_train"]),
        ("test macro", history[f"{metric}_macro_eval"]),
        ("test micro", history[f"{metric}_micro_eval"]),
    ]


def _save_accuracy(history: dict[str, list[float]], plot_path: Path) -> None:
    _save_curve(_averaged(history, "accuracy"), plot_path, "accuracy")


def _save_f1(history: dict[str, list[float]], plot_path: Path) -> None:
    _save_curve(_averaged(history, "f1"), plot_path, "f1")


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def inference_latency_ms(model: torch.nn.Module, pixels: np.ndarray, *, n: int = 100) -> float:
    """Mean ms to classify one image (batch of 1) on the training device.

    Ten warm-up calls run first so kernel compilation and caching are not timed.
    """
    device = training_device()
    model.to(device)
    model.eval()
    images = torch.from_numpy(np.ascontiguousarray(pixels[:n])).to(device)
    with torch.inference_mode():
        for index in range(min(10, len(images))):
            model(images[index : index + 1])
        _sync(device)
        started = time.perf_counter()
        for index in range(len(images)):
            model(images[index : index + 1])
        _sync(device)
    model.cpu()
    return (time.perf_counter() - started) * 1000.0 / len(images)


def run(
    data_path: Path,
    pixels_path: Path,
    split_path: Path,
    params_path: Path,
    model_path: Path,
    *,
    epochs: int = 100,
    patience: int = EARLY_STOPPING_PATIENCE,
    plot_path: Path,
    accuracy_path: Path,
    f1_path: Path,
    performance_path: Path | None = None,
) -> Path:
    print(f"training on {training_device()}")
    contract = ModelingContract.load(MODELING_CONTRACT_PATH)
    batch, pixels = contract.read(data_path, pixels_path)
    split = json.loads(split_path.read_text(encoding="utf-8"))
    hparams = json.loads(params_path.read_text(encoding="utf-8"))["params"]
    labels = batch[contract.target].detach().cpu().numpy()
    train_idx = split["train_idx"]
    test_idx = split["test_idx"]
    arch = str(option(hparams, "arch"))
    model = Pretrained.from_hparams(hparams)
    train_loader, test_loader = model.data_loaders(
        contract.feature_matrix(pixels, train_idx),
        labels[train_idx],
        contract.feature_matrix(pixels, test_idx),
        labels[test_idx],
        batch_size=int(hparams["batch_size"]),
        seed=RANDOM_SEED,
        sampler=str(option(hparams, "sampler")),
    )
    started = time.perf_counter()
    history = model.fit_from_dataset(
        train_loader,
        test_loader,
        hparams,
        epochs=epochs,
        seed=RANDOM_SEED,
        record_scores=True,
        patience=patience,
        monitor="loss",
    )
    training_time_seconds = time.perf_counter() - started
    model.save(model_path, list(contract.features), hparams)
    performance: dict[str, float | int | str] = {
        "training_time_seconds": round(training_time_seconds, 1),
        "epochs_run": len(history["train"]),
        "device": training_device().type,
    }
    if performance_path is not None:
        test_pixels = contract.feature_matrix(pixels, split["test_idx"])
        performance["inference_latency_ms"] = round(inference_latency_ms(model, test_pixels), 2)
        performance_path.parent.mkdir(parents=True, exist_ok=True)
        performance_path.write_text(
            json.dumps({"performance": performance}, indent=2), encoding="utf-8"
        )
        print(f"performance -> {performance_path}: {performance}")
    _save_loss(history, plot_path)
    _save_accuracy(history, accuracy_path)
    _save_f1(history, f1_path)
    print(
        f"trained {len(train_idx)} rows -> {model_path}; "
        f"loss -> {plot_path}; accuracy -> {accuracy_path}; f1 -> {f1_path}"
    )
    with start(
        "train",
        run_config(hparams, architecture=arch, epochs=epochs, patience=patience),
    ) as tracked:
        log_history(tracked, history)
        tracked.log({f"performance/{key}": value for key, value in performance.items()})
        log_charts(
            tracked,
            {
                "charts/loss": plot_path,
                "charts/accuracy": accuracy_path,
                "charts/f1": f1_path,
            },
        )
    return model_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="05_train", description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--pixels", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--params", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--plot", type=Path, required=True)
    parser.add_argument("--accuracy-plot", type=Path, required=True)
    parser.add_argument("--f1-plot", type=Path, required=True)
    parser.add_argument("--performance", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE)
    args = parser.parse_args(argv)
    run(
        args.data,
        args.pixels,
        args.split,
        args.params,
        args.model,
        epochs=args.epochs,
        patience=args.patience,
        plot_path=args.plot,
        accuracy_path=args.accuracy_plot,
        f1_path=args.f1_plot,
        performance_path=args.performance,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

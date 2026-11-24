"""Stage 06b: Grad-CAM panels for four test-split examples.

The panels are a correct prediction, an incorrect prediction, a minority-class
prediction, and a majority-class prediction. Minority and majority are the
least and most common true labels on the test split. Each panel shows the
original image, the Grad-CAM heatmap, and the heatmap overlay. The heatmap
explains the predicted class from the last convolutional layer.

Usage::

    python src/derma_mnist/06_eval_grad_cam.py \
        --data data/images.parquet --pixels data/pixels.npy \
        --split data/split.json --model models/checkpoints/derma_cnn.pt \
        --correct reports/plots/grad_cam_correct.png \
        --incorrect reports/plots/grad_cam_incorrect.png \
        --minority reports/plots/grad_cam_minority.png \
        --majority reports/plots/grad_cam_majority.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from derma_mnist.config import MODELING_CONTRACT_PATH, PIXEL_MEAN, PIXEL_STD
from derma_mnist.model import CNN
from derma_mnist.model_contract import ModelingContract
from derma_mnist.tracking import log_charts, run_config, start


def _class_name(contract: ModelingContract, label: int) -> str:
    named = next(
        (
            column.categories
            for column in contract.columns
            if column.name == "label_name" and column.categories
        ),
        None,
    )
    if named is not None and 0 <= label < len(named):
        return str(named[label])
    target = next(column for column in contract.columns if column.name == contract.target)
    if target.categories is not None and 0 <= label < len(target.categories):
        return str(target.categories[label])
    return str(label)


def _pick(mask: np.ndarray) -> int | None:
    hits = np.flatnonzero(mask)
    if hits.size == 0:
        return None
    return int(hits[0])


def _examples(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    """First matching row for each panel. A missing predicted class falls back to the true class."""
    counts = np.bincount(np.asarray(y_true, dtype=np.int64))
    present = np.flatnonzero(counts)
    if present.size == 0:
        raise ValueError("test split has no labels")
    majority = int(present[np.argmax(counts[present])])
    minority = int(present[np.argmin(counts[present])])
    chosen = {
        "correct": _pick(y_true == y_pred),
        "incorrect": _pick(y_true != y_pred),
        "minority": _pick(y_pred == minority),
        "majority": _pick(y_pred == majority),
    }
    if chosen["minority"] is None:
        chosen["minority"] = _pick(y_true == minority)
    if chosen["majority"] is None:
        chosen["majority"] = _pick(y_true == majority)
    missing = [name for name, index in chosen.items() if index is None]
    if missing:
        raise ValueError(f"test split has no {', '.join(missing)} example")
    return {name: int(index) for name, index in chosen.items() if index is not None}


def _rgb(image: np.ndarray) -> np.ndarray:
    shown = np.clip(
        image.astype(np.float32) * np.float32(PIXEL_STD) + np.float32(PIXEL_MEAN),
        0.0,
        1.0,
    )
    return np.transpose(shown, (1, 2, 0))


def _save_panel(
    rgb: np.ndarray,
    heatmap: np.ndarray,
    overlay: np.ndarray,
    path: Path,
    title: str,
) -> None:
    plt.switch_backend("Agg")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(rgb)
    axes[0].set_title("Original image")
    axes[1].imshow(heatmap, cmap="jet")
    axes[1].set_title("Grad-CAM")
    axes[2].imshow(overlay)
    axes[2].set_title("Heatmap overlay")
    figure.suptitle(title)
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(figure)


def run(
    data_path: Path,
    pixels_path: Path,
    split_path: Path,
    model_path: Path,
    correct_path: Path,
    incorrect_path: Path,
    minority_path: Path,
    majority_path: Path,
) -> dict[str, Path]:
    """Score the test split and write one three-panel Grad-CAM figure per example."""
    contract = ModelingContract.load(MODELING_CONTRACT_PATH)
    batch, pixels = contract.read(data_path, pixels_path)
    split = json.loads(split_path.read_text(encoding="utf-8"))
    rows = np.asarray(split["test_idx"], dtype=np.int64)
    if rows.size == 0:
        raise ValueError("test split is empty")
    labels = np.asarray(batch[contract.target].detach().cpu().numpy(), dtype=np.int64)
    bundle = CNN.load(model_path)
    if list(bundle["columns"]) != list(contract.features):
        raise ValueError("checkpoint columns do not match the model contract features")
    model = bundle["model"]
    if not isinstance(model, CNN) or len(model.hidden) == 0:
        raise TypeError("Grad-CAM needs the convolutional stack in CNN.hidden")
    features = contract.feature_matrix(pixels, rows)
    proba = model.predict_proba(features, int(bundle["hparams"]["batch_size"]))
    y_true = labels[rows]
    y_pred = proba.argmax(axis=1).astype(np.int64, copy=False)
    chosen = _examples(y_true, y_pred)
    paths = {
        "correct": correct_path,
        "incorrect": incorrect_path,
        "minority": minority_path,
        "majority": majority_path,
    }
    model.eval()
    with GradCAM(model=model, target_layers=[model.hidden[-1]]) as cam:
        for name, index in chosen.items():
            image = np.ascontiguousarray(features[index], dtype=np.float32)
            tensor = torch.from_numpy(image).unsqueeze(0)
            heatmap = cam(
                input_tensor=tensor,
                targets=[ClassifierOutputTarget(int(y_pred[index]))],
            )[0]
            rgb = _rgb(image)
            overlay = show_cam_on_image(rgb, heatmap, use_rgb=True)
            actual = _class_name(contract, int(y_true[index]))
            predicted = _class_name(contract, int(y_pred[index]))
            _save_panel(
                rgb,
                heatmap,
                overlay,
                paths[name],
                f"{name} | true: {actual} | predicted: {predicted}",
            )
            print(f"{name} -> {paths[name]}")
    with start("eval_grad_cam", run_config(bundle["hparams"])) as tracked:
        log_charts(
            tracked,
            {f"charts/grad_cam_{name}": path for name, path in paths.items()},
        )
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="06_eval_grad_cam", description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--pixels", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--correct", type=Path, required=True)
    parser.add_argument("--incorrect", type=Path, required=True)
    parser.add_argument("--minority", type=Path, required=True)
    parser.add_argument("--majority", type=Path, required=True)
    args = parser.parse_args(argv)
    run(
        args.data,
        args.pixels,
        args.split,
        args.model,
        args.correct,
        args.incorrect,
        args.minority,
        args.majority,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

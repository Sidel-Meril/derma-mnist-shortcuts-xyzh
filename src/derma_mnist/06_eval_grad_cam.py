"""Stage 06b: Grad-CAM grids for correct and incorrect test predictions.

Each grid holds a few test-split examples. A correct example is a row whose
predicted label matches the true label. An incorrect example is a row whose
predicted label does not. One row is kept per true/predicted pair, the pair
that occurs most often first, and within a pair the row with the highest
predicted-class probability. Each row shows the original image, the Grad-CAM
heatmap, and the heatmap overlay. The heatmap explains the predicted class
from the last convolutional stage that still has a spatial grid.

Usage::

    python src/derma_mnist/06_eval_grad_cam.py \
        --data data/images.parquet --pixels data/pixels.npy \
        --split data/split.json --model models/checkpoints/derma_mlp.pt \
        --correct reports/plots/grad_cam_correct.png \
        --incorrect reports/plots/grad_cam_incorrect.png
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
from derma_mnist.model import CNN, load_checkpoint
from derma_mnist.model_contract import ModelingContract
from derma_mnist.tracking import log_charts, run_config, start

_EXAMPLE_LIMIT = 4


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


def _select(
    mask: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: np.ndarray,
) -> np.ndarray:
    """One row per class pair: highest predicted-class probability, frequent pairs first."""
    hits = np.flatnonzero(mask)
    if hits.size == 0:
        return np.asarray(hits, dtype=np.int64)
    confidence = np.asarray(proba)[np.arange(len(y_pred)), y_pred]
    ranked = hits[np.argsort(-confidence[hits], kind="mergesort")]
    pairs = np.column_stack((y_true[ranked], y_pred[ranked]))
    _, first, counts = np.unique(pairs, axis=0, return_index=True, return_counts=True)
    chosen = ranked[first]
    order = np.lexsort((chosen, -confidence[chosen], -counts.astype(np.float64)))
    return chosen[order][:_EXAMPLE_LIMIT]


def _examples(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: np.ndarray,
) -> dict[str, np.ndarray]:
    """A few correct rows and a few incorrect rows. An empty group is an error."""
    chosen = {
        "correct": _select(y_true == y_pred, y_true, y_pred, proba),
        "incorrect": _select(y_true != y_pred, y_true, y_pred, proba),
    }
    missing = [name for name, index in chosen.items() if index.size == 0]
    if missing:
        raise ValueError(f"test split has no {', '.join(missing)} example")
    return chosen


def _rgb(image: np.ndarray) -> np.ndarray:
    shown = np.clip(
        image.astype(np.float32) * np.float32(PIXEL_STD) + np.float32(PIXEL_MEAN),
        0.0,
        1.0,
    )
    return np.transpose(shown, (1, 2, 0))


def _save_grid(
    panels: list[tuple[np.ndarray, np.ndarray, np.ndarray, str]],
    path: Path,
    heading: str,
) -> None:
    plt.switch_backend("Agg")
    path.parent.mkdir(parents=True, exist_ok=True)
    count = len(panels)
    figure, axes = plt.subplots(count, 3, figsize=(12, 3.6 * count), squeeze=False)
    figure.suptitle(heading)
    for row, (rgb, heatmap, overlay, title) in enumerate(panels):
        axes[row, 0].imshow(rgb)
        axes[row, 0].set_title("Original image")
        axes[row, 1].imshow(heatmap, cmap="jet")
        axes[row, 1].set_title("Grad-CAM")
        axes[row, 2].imshow(overlay)
        axes[row, 2].set_title("Heatmap overlay")
        axes[row, 1].set_xlabel(title)
        for axis in axes[row]:
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
    figure.tight_layout()
    figure.subplots_adjust(top=0.88 if count == 1 else 0.94)
    figure.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(figure)


def _conv_layer(model: CNN) -> torch.nn.Module:
    """Last convolutional stage that still has a spatial grid.

    On a 28×28 input, ResNet ``layer4`` is 1×1. Grad-CAM min-max scales that
    single cell to zeros, so the hook is ``layer3`` (2×2). The vanilla CNN uses
    its last convolution, which keeps the input resolution.
    """
    backbone = getattr(model, "backbone", None)
    layer3 = getattr(backbone, "layer3", None)
    if layer3 is not None:
        return layer3
    features = getattr(backbone, "features", None)
    if features is not None:
        # ConvNeXt-Tiny: the last stage is 4x4 at 128 px.
        return features[-1]
    hidden = getattr(model, "hidden", None)
    if hidden is None or len(hidden) == 0:
        raise TypeError("Grad-CAM needs a convolutional layer")
    return hidden[-1]


def run(
    data_path: Path,
    pixels_path: Path,
    split_path: Path,
    model_path: Path,
    correct_path: Path,
    incorrect_path: Path,
) -> dict[str, Path]:
    """Score the test split and write a Grad-CAM grid for correct and incorrect rows."""
    contract = ModelingContract.load(MODELING_CONTRACT_PATH)
    batch, pixels = contract.read(data_path, pixels_path)
    split = json.loads(split_path.read_text(encoding="utf-8"))
    rows = np.asarray(split["test_idx"], dtype=np.int64)
    if rows.size == 0:
        raise ValueError("test split is empty")
    labels = np.asarray(batch[contract.target].detach().cpu().numpy(), dtype=np.int64)
    bundle = load_checkpoint(model_path)
    if list(bundle["columns"]) != list(contract.features):
        raise ValueError("checkpoint columns do not match the model contract features")
    model = bundle["model"]
    target_layer = _conv_layer(model)
    features = contract.feature_matrix(pixels, rows)
    proba = model.predict_proba(features, int(bundle["hparams"]["batch_size"]))
    y_true = labels[rows]
    y_pred = proba.argmax(axis=1).astype(np.int64, copy=False)
    chosen = _examples(y_true, y_pred, proba)
    paths = {"correct": correct_path, "incorrect": incorrect_path}
    headings = {
        "correct": "Correct predictions",
        "incorrect": "Incorrect predictions",
    }
    model.eval()
    with GradCAM(model=model, target_layers=[target_layer]) as cam:
        for name, indices in chosen.items():
            panels: list[tuple[np.ndarray, np.ndarray, np.ndarray, str]] = []
            for index in indices.tolist():
                image = np.ascontiguousarray(features[index], dtype=np.float32)
                tensor = torch.from_numpy(image).unsqueeze(0)
                heatmap = cam(
                    input_tensor=tensor,
                    targets=[ClassifierOutputTarget(int(y_pred[index]))],
                )[0]
                rgb = _rgb(image)
                actual = _class_name(contract, int(y_true[index]))
                predicted = _class_name(contract, int(y_pred[index]))
                panels.append(
                    (
                        rgb,
                        heatmap,
                        show_cam_on_image(rgb, heatmap, use_rgb=True),
                        f"{actual}\n→ {predicted}",
                    )
                )
            _save_grid(panels, paths[name], headings[name])
            print(f"{name} -> {paths[name]} ({len(panels)} examples)")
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
    args = parser.parse_args(argv)
    run(
        args.data,
        args.pixels,
        args.split,
        args.model,
        args.correct,
        args.incorrect,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

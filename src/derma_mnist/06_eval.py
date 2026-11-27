"""Stage 06: score train, test, and val, and write metrics, curves, and typical errors.

``roc_auc_macro`` is macro one-vs-rest and ``roc_auc_micro`` is micro one-vs-rest.
A split with one class stores both as null and still writes the ROC and
precision-recall charts with no curves.
Image inputs (a feature with ``storage: npy`` and a three-axis ``shape``) write a
typical-error grid. Any other inputs write a typical-error JSON list instead.

Usage::

    python src/derma_mnist/06_eval.py \
        --data data/images.parquet --pixels data/pixels.npy \
        --split data/split.json --model models/checkpoints/derma_cnn.pt \
        --train-metrics reports/evaluation_train.json \
        --test-metrics reports/evaluation_test.json \
        --val-metrics reports/evaluation_val.json \
        --per-class-train reports/per_class_metrics_train.json \
        --per-class-test reports/per_class_metrics_test.json \
        --per-class-val reports/per_class_metrics_val.json \
        --confusion-train reports/plots/confusion_matrix_train.png \
        --confusion-test reports/plots/confusion_matrix_test.png \
        --confusion-val reports/plots/confusion_matrix_val.png \
        --confusion-pred-norm-train reports/plots/confusion_matrix_pred_norm_train.png \
        --confusion-pred-norm-test reports/plots/confusion_matrix_pred_norm_test.png \
        --confusion-pred-norm-val reports/plots/confusion_matrix_pred_norm_val.png \
        --roc-curve-train reports/plots/roc_curve_train.png \
        --roc-curve-test reports/plots/roc_curve_test.png \
        --roc-curve-val reports/plots/roc_curve_val.png \
        --precision-recall-train reports/plots/precision_recall_train.png \
        --precision-recall-test reports/plots/precision_recall_test.png \
        --precision-recall-val reports/plots/precision_recall_val.png \
        --typical-errors-train reports/plots/typical_errors_train.png \
        --typical-errors-test reports/plots/typical_errors_test.png \
        --typical-errors-val reports/plots/typical_errors_val.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from derma_mnist.config import MODELING_CONTRACT_PATH, PIXEL_MEAN, PIXEL_STD
from derma_mnist.model import classification_scores, load_checkpoint
from derma_mnist.model_contract import ModelingContract
from derma_mnist.tracking import finish, log_charts, log_metrics, log_per_class, run_config, start

_TYPICAL_LIMIT = 12


def _roc_auc(y_true: np.ndarray, proba: np.ndarray, average: str) -> float | None:
    if np.unique(y_true).size < 2:
        return None
    try:
        score = roc_auc_score(y_true, proba, multi_class="ovr", average=average)
    except ValueError:
        return None
    return float(score)


def _log_loss(y_true: np.ndarray, proba: np.ndarray) -> float | None:
    labels = np.asarray(y_true, dtype=np.int64).reshape(-1)
    scores = np.asarray(proba, dtype=np.float64)
    if labels.size == 0 or scores.ndim != 2 or scores.shape[0] != labels.size:
        return None
    if int(labels.min()) < 0 or int(labels.max()) >= scores.shape[1]:
        return None
    totals = scores.sum(axis=1, keepdims=True)
    scores = np.divide(scores, totals, out=np.zeros_like(scores), where=totals > 0)
    try:
        return float(log_loss(labels, scores, labels=np.arange(scores.shape[1])))
    except ValueError:
        return None


def _average_precision(y_true: np.ndarray, proba: np.ndarray, average: str) -> float | None:
    labels = np.asarray(y_true, dtype=np.int64).reshape(-1)
    scores = np.asarray(proba, dtype=np.float64)
    if labels.size == 0 or np.unique(labels).size < 2:
        return None
    if scores.ndim != 2 or scores.shape[0] != labels.size or int(labels.max()) >= scores.shape[1]:
        return None
    present = np.zeros(scores.shape[1], dtype=bool)
    present[np.unique(labels)] = True
    indicator = np.zeros((labels.size, scores.shape[1]), dtype=np.int64)
    indicator[np.arange(labels.size), labels] = 1
    try:
        if average == "macro":
            columns = np.flatnonzero(present)
            per_class = [
                average_precision_score(indicator[:, column], scores[:, column])
                for column in columns
            ]
            return float(np.mean(per_class))
        return float(
            average_precision_score(indicator[:, present], scores[:, present], average="micro")
        )
    except ValueError:
        return None


def _metrics(
    y_true: np.ndarray,
    proba: np.ndarray,
    pred: np.ndarray,
    n_train: int,
    n_val: int,
    n_test: int,
) -> dict[str, float | int | None]:
    scored = classification_scores(y_true, pred)
    return {
        "accuracy_macro": scored["accuracy_macro"],
        "accuracy_micro": scored["accuracy_micro"],
        "roc_auc_macro": _roc_auc(y_true, proba, "macro"),
        "roc_auc_micro": _roc_auc(y_true, proba, "micro"),
        "f1_macro": scored["f1_macro"],
        "f1_micro": scored["f1_micro"],
        "precision_macro": scored["precision_macro"],
        "precision_micro": scored["precision_micro"],
        "recall_macro": scored["recall_macro"],
        "recall_micro": scored["recall_micro"],
        "balanced_accuracy": scored["balanced_accuracy"],
        "matthews_corrcoef": scored["matthews_corrcoef"],
        "log_loss": _log_loss(y_true, proba),
        "average_precision_macro": _average_precision(y_true, proba, "macro"),
        "average_precision_micro": _average_precision(y_true, proba, "micro"),
        "true_negative_rate_macro": scored["true_negative_rate_macro"],
        "true_negative_rate_micro": scored["true_negative_rate_micro"],
        "n_train": n_train,
        "n_val": n_val,
        "n_test": n_test,
    }


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _save_confusion(
    y_true: np.ndarray, y_pred: np.ndarray, path: Path, *, normalize: str | None
) -> None:
    if np.asarray(y_true).size == 0:
        _save_blank(path)
        return
    plt.switch_backend("Agg")
    labels = np.unique(np.concatenate([np.asarray(y_true), np.asarray(y_pred)]))
    matrix = confusion_matrix(y_true, y_pred, labels=labels, normalize=normalize)
    if normalize is not None:
        matrix = np.nan_to_num(matrix)
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=labels)
    display.plot(cmap="Blues", values_format=".2f" if normalize else "d")
    display.ax_.set_xlabel("predicted")
    display.ax_.set_ylabel("actual")
    path.parent.mkdir(parents=True, exist_ok=True)
    display.figure_.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(display.figure_)


def _is_image(contract: ModelingContract) -> bool:
    shapes = [
        column.shape
        for column in contract.columns
        if column.name in contract.features
        and column.storage == "npy"
        and column.shape is not None
        and len(column.shape) == 3
    ]
    return len(shapes) == 1


def _category_count(contract: ModelingContract) -> int:
    named = next(
        (
            column.categories
            for column in contract.columns
            if column.name == "label_name" and column.categories
        ),
        None,
    )
    if named is not None:
        return len(named)
    target = next(column for column in contract.columns if column.name == contract.target)
    if target.categories:
        return len(target.categories)
    return 0


def _per_class_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    contract: ModelingContract,
) -> list[dict[str, float | str]]:
    """Precision, recall, and F1 for each class on one split.

    Precision is true positives over predicted rows, and 0 when that class has
    no predicted rows. Recall is true positives over labeled rows, and 0 when
    that class has no labeled rows. F1 is their harmonic mean, and 0 when the
    denominator is 0.
    """
    labels = np.asarray(y_true, dtype=np.int64).reshape(-1)
    guessed = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    width = _category_count(contract)
    if labels.size:
        width = max(width, int(labels.max()) + 1, int(guessed.max()) + 1)
    confusion = np.zeros((width, width), dtype=np.int64)
    if labels.size:
        np.add.at(confusion, (labels, guessed), 1)
    true_positive = np.diag(confusion).astype(np.float64)
    support = confusion.sum(axis=1).astype(np.float64)
    predicted = confusion.sum(axis=0).astype(np.float64)
    precision = np.divide(
        true_positive, predicted, out=np.zeros_like(true_positive), where=predicted > 0
    )
    recall = np.divide(true_positive, support, out=np.zeros_like(true_positive), where=support > 0)
    denom = precision + recall
    f1 = np.divide(
        2.0 * precision * recall, denom, out=np.zeros_like(true_positive), where=denom > 0
    )
    return [
        {
            "label_name": _class_name(contract, label),
            "precision": float(precision[label]),
            "recall": float(recall[label]),
            "f1": float(f1[label]),
        }
        for label in range(width)
    ]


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


_CURVE_GRID = np.linspace(0.0, 1.0, 101)


def _one_vs_rest(
    y_true: np.ndarray, proba: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    labels = np.asarray(y_true, dtype=np.int64).reshape(-1)
    scores = np.asarray(proba, dtype=np.float64)
    if labels.size == 0 or np.unique(labels).size < 2:
        return None
    if scores.ndim != 2 or scores.shape[0] != labels.size:
        return None
    if int(labels.min()) < 0 or int(labels.max()) >= scores.shape[1]:
        return None
    present = np.zeros(scores.shape[1], dtype=bool)
    present[np.unique(labels)] = True
    indicator = np.zeros((labels.size, scores.shape[1]), dtype=np.int64)
    indicator[np.arange(labels.size), labels] = 1
    return indicator, scores, np.flatnonzero(present)


def _on_grid(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    order = np.argsort(np.asarray(x, dtype=np.float64), kind="mergesort")
    xs = np.asarray(x, dtype=np.float64)[order]
    ys = np.asarray(y, dtype=np.float64)[order]
    starts = np.unique(xs, return_index=True)[1]
    ends = np.r_[starts[1:] - 1, xs.size - 1]
    return np.interp(_CURVE_GRID, xs[ends], ys[ends])


def _save_blank(path: Path) -> None:
    plt.switch_backend("Agg")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(4, 2))
    axis.axis("off")
    figure.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(figure)


def _save_roc_curve(
    y_true: np.ndarray, proba: np.ndarray, path: Path, contract: ModelingContract
) -> None:
    prepared = _one_vs_rest(y_true, proba)
    if prepared is None:
        _save_blank(path)
        return
    indicator, scores, columns = prepared
    plt.switch_backend("Agg")
    figure, axis = plt.subplots()
    axis.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="0.6")
    rates = []
    for column in columns:
        false_positive, true_positive, _ = roc_curve(indicator[:, column], scores[:, column])
        axis.plot(false_positive, true_positive, label=_class_name(contract, int(column)))
        rates.append(_on_grid(false_positive, true_positive))
    axis.plot(_CURVE_GRID, np.mean(rates, axis=0), label="macro", linewidth=2)
    false_positive, true_positive, _ = roc_curve(
        indicator[:, columns].ravel(), scores[:, columns].ravel()
    )
    axis.plot(false_positive, true_positive, label="micro", linewidth=2)
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.set_xlabel("false positive rate")
    axis.set_ylabel("true positive rate")
    axis.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(figure)


def _save_precision_recall(
    y_true: np.ndarray, proba: np.ndarray, path: Path, contract: ModelingContract
) -> None:
    prepared = _one_vs_rest(y_true, proba)
    if prepared is None:
        _save_blank(path)
        return
    indicator, scores, columns = prepared
    plt.switch_backend("Agg")
    figure, axis = plt.subplots()
    rates = []
    for column in columns:
        precision, recall, _ = precision_recall_curve(indicator[:, column], scores[:, column])
        axis.plot(recall, precision, label=_class_name(contract, int(column)))
        rates.append(_on_grid(recall, precision))
    axis.plot(_CURVE_GRID, np.mean(rates, axis=0), label="macro", linewidth=2)
    precision, recall, _ = precision_recall_curve(
        indicator[:, columns].ravel(), scores[:, columns].ravel()
    )
    axis.plot(recall, precision, label="micro", linewidth=2)
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.05)
    axis.set_xlabel("recall")
    axis.set_ylabel("precision")
    axis.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(figure)


def _plain_key(value: object) -> int | float | str:
    array = np.asarray(value)
    if np.issubdtype(array.dtype, np.integer):
        return int(array)
    if np.issubdtype(array.dtype, np.floating):
        return float(array)
    text = array.item()
    return text if isinstance(text, str) else str(text)


def _typical_positions(y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray) -> np.ndarray:
    """One row per mistake pair: highest predicted-class probability, frequent pairs first."""
    wrong = np.flatnonzero(np.asarray(y_true) != np.asarray(y_pred))
    if wrong.size == 0:
        return np.asarray(wrong, dtype=np.int64)
    confidence = np.asarray(proba)[np.arange(len(y_pred)), y_pred]
    ranked = wrong[np.argsort(-confidence[wrong], kind="mergesort")]
    pairs = np.column_stack((y_true[ranked], y_pred[ranked]))
    _, first, counts = np.unique(pairs, axis=0, return_index=True, return_counts=True)
    chosen = ranked[first]
    order = np.lexsort((chosen, -confidence[chosen], -counts.astype(np.float64)))
    return chosen[order][:_TYPICAL_LIMIT]


def _display_images(images: np.ndarray) -> np.ndarray:
    shown = np.clip(
        images.astype(np.float32) * np.float32(PIXEL_STD) + np.float32(PIXEL_MEAN),
        0.0,
        1.0,
    )
    if int(images.shape[1]) in (1, 3):
        shown = np.transpose(shown, (0, 2, 3, 1))
    if shown.shape[-1] == 1:
        return shown[..., 0]
    return shown


def _title_pixel_width(figure: plt.Figure, text: str, fontsize: float) -> float:
    font = FontProperties(size=fontsize)
    width, _height, _descent = figure.canvas.get_renderer().get_text_width_height_descent(
        text,
        font,
        False,
    )
    return float(width)


def _wrap_column_title(figure: plt.Figure, text: str, width: float, fontsize: float) -> str:
    words = text.split(" ")
    if len(words) < 2:
        return text
    limit = max(width - 4.0, 1.0)
    lines: list[str] = []
    pending: list[str] = []
    for word in words:
        trial = " ".join([*pending, word])
        if pending and _title_pixel_width(figure, trial, fontsize) > limit:
            lines.append(" ".join(pending))
            pending = [word]
            continue
        pending.append(word)
    lines.append(" ".join(pending))
    return "\n".join(lines)


def _column_pixel_width(axis: plt.Axes, figure: plt.Figure) -> float:
    cell = axis.get_subplotspec().get_position(figure)
    return float(cell.width * figure.get_figwidth() * figure.dpi)


def _spread_title_rows(figure: plt.Figure, axes: np.ndarray) -> None:
    rows = int(axes.shape[0])
    if rows < 2:
        return
    for _ in range(4):
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        needed = 0.0
        for axis in axes.ravel():
            if not axis.title.get_text():
                continue
            title_box = axis.title.get_window_extent(renderer)
            axes_box = axis.get_window_extent(renderer)
            needed = max(needed, float(title_box.y1 - axes_box.y1) + 6.0)
        top_box = axes[0, 0].get_window_extent(renderer)
        below = axes[1, 0].get_window_extent(renderer)
        shortfall = needed - float(top_box.y0 - below.y1)
        if shortfall <= 1.0:
            return
        pars = figure.subplotpars
        cell_h = (pars.top - pars.bottom) / (rows + pars.hspace * (rows - 1))
        pixels = cell_h * figure.get_figheight() * figure.dpi
        figure.subplots_adjust(hspace=pars.hspace + shortfall / max(pixels, 1.0))


def _save_typical_grid(
    positions: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: np.ndarray,
    images: np.ndarray,
    path: Path,
    contract: ModelingContract,
) -> None:
    plt.switch_backend("Agg")
    path.parent.mkdir(parents=True, exist_ok=True)
    count = int(positions.size)
    if count == 0:
        figure, axis = plt.subplots(figsize=(4, 2))
        axis.axis("off")
        figure.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(figure)
        return
    shown = _display_images(images[positions])
    columns = min(4, count)
    rows = int(np.ceil(count / columns))
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(columns * 2.4, rows * 2.6),
        squeeze=False,
    )
    for axis in axes.ravel():
        axis.axis("off")
    for cell, pos in enumerate(positions.tolist()):
        picture = shown[cell]
        axis = axes.ravel()[cell]
        if picture.ndim == 2:
            axis.imshow(picture, interpolation="nearest", vmin=0.0, vmax=1.0, cmap="gray")
        else:
            axis.imshow(picture, interpolation="nearest")
    fontsize = 8.0
    figure.canvas.draw()
    for cell, pos in enumerate(positions.tolist()):
        axis = axes.ravel()[cell]
        predicted_label = int(y_pred[pos])
        actual = _class_name(contract, int(y_true[pos]))
        predicted = _class_name(contract, predicted_label)
        confidence = float(proba[pos, predicted_label])
        title = _wrap_column_title(
            figure,
            f"{actual} → {predicted} ({confidence:.2f})",
            _column_pixel_width(axis, figure),
            fontsize,
        )
        axis.set_title(title, fontsize=fontsize)
    _spread_title_rows(figure, axes)
    figure.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(figure)


def _typical_payload(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: np.ndarray,
    keys: np.ndarray,
    contract: ModelingContract,
) -> list[dict[str, int | float | str]]:
    payload: list[dict[str, int | float | str]] = []
    for pos in _typical_positions(y_true, y_pred, proba).tolist():
        predicted = int(y_pred[pos])
        payload.append(
            {
                "key": _plain_key(keys[pos]),
                "actual": _class_name(contract, int(y_true[pos])),
                "predicted": _class_name(contract, predicted),
                "confidence": float(proba[pos, predicted]),
            }
        )
    return payload


def _save_typical_errors(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: np.ndarray,
    keys: np.ndarray,
    path: Path,
    contract: ModelingContract,
    images: np.ndarray | None,
) -> None:
    if images is None:
        _write(path, _typical_payload(y_true, y_pred, proba, keys, contract))
        return
    _save_typical_grid(
        _typical_positions(y_true, y_pred, proba),
        y_true,
        y_pred,
        proba,
        images,
        path,
        contract,
    )


def run(
    data_path: Path,
    pixels_path: Path,
    split_path: Path,
    model_path: Path,
    train_metrics_path: Path,
    test_metrics_path: Path,
    *,
    val_metrics_path: Path,
    confusion_train_path: Path,
    confusion_test_path: Path,
    confusion_val_path: Path,
    confusion_pred_norm_train_path: Path,
    confusion_pred_norm_test_path: Path,
    confusion_pred_norm_val_path: Path,
    roc_curve_train_path: Path,
    roc_curve_test_path: Path,
    roc_curve_val_path: Path,
    precision_recall_train_path: Path,
    precision_recall_test_path: Path,
    precision_recall_val_path: Path,
    typical_errors_train_path: Path,
    typical_errors_test_path: Path,
    typical_errors_val_path: Path,
    per_class_train_path: Path,
    per_class_test_path: Path,
    per_class_val_path: Path,
) -> dict[str, dict[str, float | int | None]]:
    contract = ModelingContract.load(MODELING_CONTRACT_PATH)
    batch, pixels = contract.read(data_path, pixels_path)
    split = json.loads(split_path.read_text(encoding="utf-8"))
    labels = batch[contract.target].detach().cpu().numpy()
    bundle = load_checkpoint(model_path)
    if list(bundle["columns"]) != list(contract.features):
        raise ValueError("checkpoint columns do not match the model contract features")
    hparams = bundle["hparams"]
    batch_size = int(hparams["batch_size"])
    n_train = len(split["train_idx"])
    n_val = len(split["val_idx"])
    n_test = len(split["test_idx"])
    written: dict[str, dict[str, float | int | None]] = {}
    scored = (
        (
            "train",
            split["train_idx"],
            train_metrics_path,
            per_class_train_path,
            confusion_train_path,
            confusion_pred_norm_train_path,
            roc_curve_train_path,
            precision_recall_train_path,
            typical_errors_train_path,
        ),
        (
            "test",
            split["test_idx"],
            test_metrics_path,
            per_class_test_path,
            confusion_test_path,
            confusion_pred_norm_test_path,
            roc_curve_test_path,
            precision_recall_test_path,
            typical_errors_test_path,
        ),
        (
            "val",
            split["val_idx"],
            val_metrics_path,
            per_class_val_path,
            confusion_val_path,
            confusion_pred_norm_val_path,
            roc_curve_val_path,
            precision_recall_val_path,
            typical_errors_val_path,
        ),
    )
    image = _is_image(contract)
    model = bundle["model"]
    key_name = contract.key[0]
    keys_all = batch[key_name].detach().cpu().numpy()
    tracked = start("eval", run_config(hparams))
    try:
        for (
            name,
            idx,
            metrics_path,
            per_class_path,
            raw_path,
            norm_path,
            roc_path,
            pr_path,
            errors_path,
        ) in scored:
            rows = np.asarray(idx, dtype=np.int64)
            if rows.size == 0:
                y_true = np.zeros(0, dtype=np.int64)
                pred = np.zeros(0, dtype=np.int64)
                proba = np.zeros((0, 1), dtype=np.float64)
                features = np.zeros((0, *pixels.shape[1:]), dtype=np.float32)
            else:
                y_true = np.asarray(labels[rows], dtype=np.int64)
                features = contract.feature_matrix(pixels, rows)
                proba = model.predict_proba(features, batch_size)
                pred = proba.argmax(axis=1).astype("int64")
            metrics = _metrics(y_true, proba, pred, n_train, n_val, n_test)
            per_class = _per_class_metrics(y_true, pred, contract)
            _write(metrics_path, metrics)
            _write(per_class_path, per_class)
            _save_confusion(y_true, pred, raw_path, normalize=None)
            _save_confusion(y_true, pred, norm_path, normalize="pred")
            _save_roc_curve(y_true, proba, roc_path, contract)
            _save_precision_recall(y_true, proba, pr_path, contract)
            _save_typical_errors(
                y_true,
                pred,
                proba,
                keys_all[rows],
                errors_path,
                contract,
                images=features if image else None,
            )
            log_metrics(tracked, metrics, prefix=name)
            log_per_class(tracked, name, per_class)
            log_charts(
                tracked,
                {
                    f"charts/confusion_matrix_{name}": raw_path,
                    f"charts/confusion_matrix_pred_norm_{name}": norm_path,
                    f"charts/roc_curve_{name}": roc_path,
                    f"charts/precision_recall_{name}": pr_path,
                    f"charts/typical_errors_{name}": errors_path,
                },
            )
            print(
                f"{name} accuracy_macro={metrics['accuracy_macro']:.3f} "
                f"accuracy_micro={metrics['accuracy_micro']:.3f} "
                f"roc_auc_macro={metrics['roc_auc_macro']} "
                f"roc_auc_micro={metrics['roc_auc_micro']} -> {metrics_path}"
            )
            print(f"{name} per-class metrics -> {per_class_path}")
            print(f"{name} counts -> {raw_path}")
            print(f"{name} column-normalized -> {norm_path}")
            print(f"{name} roc -> {roc_path}")
            print(f"{name} precision-recall -> {pr_path}")
            print(f"{name} typical errors -> {errors_path}")
            written[name] = metrics
        return written
    finally:
        finish(tracked)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="06_eval", description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--pixels", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--train-metrics", type=Path, required=True)
    parser.add_argument("--test-metrics", type=Path, required=True)
    parser.add_argument("--val-metrics", type=Path, required=True)
    parser.add_argument("--per-class-train", type=Path, required=True)
    parser.add_argument("--per-class-test", type=Path, required=True)
    parser.add_argument("--per-class-val", type=Path, required=True)
    parser.add_argument("--confusion-train", type=Path, required=True)
    parser.add_argument("--confusion-test", type=Path, required=True)
    parser.add_argument("--confusion-val", type=Path, required=True)
    parser.add_argument("--confusion-pred-norm-train", type=Path, required=True)
    parser.add_argument("--confusion-pred-norm-test", type=Path, required=True)
    parser.add_argument("--confusion-pred-norm-val", type=Path, required=True)
    parser.add_argument("--roc-curve-train", type=Path, required=True)
    parser.add_argument("--roc-curve-test", type=Path, required=True)
    parser.add_argument("--roc-curve-val", type=Path, required=True)
    parser.add_argument("--precision-recall-train", type=Path, required=True)
    parser.add_argument("--precision-recall-test", type=Path, required=True)
    parser.add_argument("--precision-recall-val", type=Path, required=True)
    parser.add_argument("--typical-errors-train", type=Path, required=True)
    parser.add_argument("--typical-errors-test", type=Path, required=True)
    parser.add_argument("--typical-errors-val", type=Path, required=True)
    args = parser.parse_args(argv)
    run(
        args.data,
        args.pixels,
        args.split,
        args.model,
        args.train_metrics,
        args.test_metrics,
        val_metrics_path=args.val_metrics,
        confusion_train_path=args.confusion_train,
        confusion_test_path=args.confusion_test,
        confusion_val_path=args.confusion_val,
        confusion_pred_norm_train_path=args.confusion_pred_norm_train,
        confusion_pred_norm_test_path=args.confusion_pred_norm_test,
        confusion_pred_norm_val_path=args.confusion_pred_norm_val,
        roc_curve_train_path=args.roc_curve_train,
        roc_curve_test_path=args.roc_curve_test,
        roc_curve_val_path=args.roc_curve_val,
        precision_recall_train_path=args.precision_recall_train,
        precision_recall_test_path=args.precision_recall_test,
        precision_recall_val_path=args.precision_recall_val,
        typical_errors_train_path=args.typical_errors_train,
        typical_errors_test_path=args.typical_errors_test,
        typical_errors_val_path=args.typical_errors_val,
        per_class_train_path=args.per_class_train,
        per_class_test_path=args.per_class_test,
        per_class_val_path=args.per_class_val,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

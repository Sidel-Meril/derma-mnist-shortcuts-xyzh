"""Stage 07: measure DermaMNIST-C flips and write image grids.

``scripts/generating_benchmark.py`` writes one npz per corruption at
``data/pull_benchmark/dermamnist/<corruption>.npz``. Each file is scored from
the arrays it stores. Generated files include ``test_images`` and ``test_labels``.
``train_images`` and ``train_labels`` are used when a file has them. ``val``
rows are counted with train, matching the holdout in stage 03.

A flip is a row whose predicted class is not the label stored in that file.
Each grid keeps one image per corruption and actual/predicted pair, frequent
pairs first, and stops at 12. The cell shows that corrupted image. Titles wrap
to the column width. ``reports/benchmark/flips_report.json`` lists, for train
and for test, each class's flip count, labeled-row count, and flip percent.
Train counts include ``val`` rows. Counts pool every corruption file.

Usage::

    python src/derma_mnist/07_benchmark.py \
        --model models/checkpoints/derma_cnn.pt \
        --benchmark data/pull_benchmark/dermamnist \
        --typical-errors-train reports/plots/benchmark_typical_errors_train.png \
        --typical-errors-test reports/plots/benchmark_typical_errors_test.png \
        --flips-report reports/benchmark/flips_report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import attrs
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.font_manager import FontProperties
from torch.nn import functional as F

from derma_mnist.config import MODELING_CONTRACT_PATH, PIXEL_MEAN, PIXEL_STD
from derma_mnist.model import CNN, load_checkpoint, training_device
from derma_mnist.model_contract import ModelingContract
from derma_mnist.tracking import log_charts, run_config, start

_LIMIT = 12
_GROUPS = (("train", "train"), ("val", "train"), ("test", "test"))


@attrs.define(frozen=True, slots=True)
class _Source:
    name: str
    path: Path
    images_key: str
    index: np.ndarray
    actual: np.ndarray
    predicted: np.ndarray
    confidence: np.ndarray
    class_size: np.ndarray
    flips: np.ndarray


def run(
    model_path: Path,
    benchmark_dir: Path,
    typical_errors_train_path: Path,
    typical_errors_test_path: Path,
    flips_report_path: Path,
) -> dict[str, int]:
    """Score each corruption npz and write grids plus a per-class flip report."""
    if not benchmark_dir.is_dir():
        raise FileNotFoundError(f"benchmark directory not found: {benchmark_dir}")
    paths = sorted(benchmark_dir.glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"no corruption npz files under {benchmark_dir}")
    contract = ModelingContract.load(MODELING_CONTRACT_PATH)
    shape = contract.tensor_feature().shape
    if shape is None:
        raise ValueError("model contract pixels feature is missing a shape")
    bundle = load_checkpoint(model_path)
    if list(bundle["columns"]) != list(contract.features):
        raise ValueError("checkpoint columns do not match the model contract features")
    model = bundle["model"]
    device = training_device()
    model.to(device)
    print(f"scoring on {device}")
    batch_size = int(bundle["hparams"]["batch_size"])
    names = _label_names(contract)
    n_classes = len(names) if names else int(model.logits.out_features)
    counts: dict[str, int] = {}
    report: dict[str, list[dict[str, int | float | str]]] = {}
    written = (
        ("train", typical_errors_train_path),
        ("test", typical_errors_test_path),
    )
    for group, path in written:
        sources = _sources(paths, group, model, batch_size, shape, n_classes)
        chosen = _choose(sources)
        _save_grid(chosen, sources, path, contract)
        report[group] = _flip_rows(sources, names)
        counts[group] = int(sum(len(source.index) for source in sources))
        print(f"{group} flips={counts[group]} -> {path}")
    _write(flips_report_path, report)
    print(f"flips report -> {flips_report_path}")
    with start("benchmark", run_config(bundle["hparams"])) as tracked:
        log_charts(
            tracked,
            {
                "charts/benchmark_typical_errors_train": typical_errors_train_path,
                "charts/benchmark_typical_errors_test": typical_errors_test_path,
            },
        )
    return counts


def _sources(
    paths: list[Path],
    group: str,
    model: CNN,
    batch_size: int,
    shape: tuple[int, ...],
    n_classes: int,
) -> list[_Source]:
    found: list[_Source] = []
    recognized = False
    for file_index, path in enumerate(paths, start=1):
        with np.load(path) as blob:
            keys = set(blob.files)
        for side, side_group in _GROUPS:
            images_key = f"{side}_images"
            labels_key = f"{side}_labels"
            if images_key not in keys or labels_key not in keys:
                continue
            recognized = True
            if side_group != group:
                continue
            print(f"  [{group}] {file_index}/{len(paths)} scoring {path.name}", flush=True)
            found.append(
                _source(path, images_key, labels_key, model, batch_size, shape, n_classes)
            )
    if not recognized:
        raise ValueError(f"no train_images or test_images in {paths[0].parent}")
    return found


def _source(
    path: Path,
    images_key: str,
    labels_key: str,
    model: CNN,
    batch_size: int,
    shape: tuple[int, ...],
    n_classes: int,
) -> _Source:
    with np.load(path) as blob:
        images = _as_hwc(np.asarray(blob[images_key]))
        labels = np.asarray(blob[labels_key]).reshape(-1).astype(np.int64, copy=False)
    if len(images) != len(labels):
        raise ValueError(f"{path.name} {images_key} and {labels_key} lengths differ")

    def _log_batch(done: int, total: int) -> None:
        print(f"    {path.stem} batch {done}/{total}", flush=True)

    proba = model.predict_proba(_normalize(images, shape), batch_size, on_batch=_log_batch)
    predicted = proba.argmax(axis=1).astype(np.int64, copy=False)
    confidence = proba[np.arange(len(predicted)), predicted]
    wrong = predicted != labels
    width = n_classes
    if labels.size:
        width = max(width, int(labels.max()) + 1)
    return _Source(
        name=path.stem,
        path=path,
        images_key=images_key,
        index=np.flatnonzero(wrong).astype(np.int64, copy=False),
        actual=labels[wrong],
        predicted=predicted[wrong],
        confidence=confidence[wrong].astype(np.float64, copy=False),
        class_size=np.bincount(labels, minlength=width),
        flips=np.bincount(labels[wrong], minlength=width),
    )


def _as_hwc(images: np.ndarray) -> np.ndarray:
    if images.ndim != 4:
        raise ValueError(f"benchmark images must be NHWC or NCHW, got {images.shape}")
    if images.shape[-1] in (1, 3):
        return np.ascontiguousarray(images)
    if images.shape[1] in (1, 3):
        return np.ascontiguousarray(np.transpose(images, (0, 2, 3, 1)))
    raise ValueError(f"benchmark images must have 1 or 3 channels, got {images.shape}")


def _normalize(images: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    channels, height, width = (int(dim) for dim in shape)
    working = images
    if working.shape[-1] == 1 and channels == 3:
        working = np.repeat(working, 3, axis=-1)
    if working.shape[-1] != channels:
        raise ValueError(f"benchmark channels {working.shape[-1]} do not match {channels}")
    if working.shape[1] != height or working.shape[2] != width:
        tensor = torch.from_numpy(np.ascontiguousarray(working)).permute(0, 3, 1, 2).float()
        tensor = F.interpolate(tensor, size=(height, width), mode="bilinear", align_corners=False)
        working = tensor.permute(0, 2, 3, 1).cpu().numpy()
    if working.dtype == np.uint8:
        scaled = working.astype(np.float32) / np.float32(255.0)
    else:
        scaled = working.astype(np.float32)
        if scaled.size and float(np.max(scaled)) > 1.5:
            scaled = scaled / np.float32(255.0)
    normalized = (scaled - np.float32(PIXEL_MEAN)) / np.float32(PIXEL_STD)
    return np.ascontiguousarray(np.transpose(normalized, (0, 3, 1, 2)))


def _choose(sources: list[_Source]) -> np.ndarray:
    """One row per corruption and mistake pair, frequent pairs first."""
    if not sources or all(len(source.index) == 0 for source in sources):
        return np.zeros((0, 2), dtype=np.int64)
    source_id = np.concatenate(
        [
            np.full(len(source.index), item, dtype=np.int64)
            for item, source in enumerate(sources)
            if len(source.index)
        ]
    )
    actual = np.concatenate([source.actual for source in sources if len(source.index)])
    predicted = np.concatenate([source.predicted for source in sources if len(source.index)])
    confidence = np.concatenate([source.confidence for source in sources if len(source.index)])
    local = np.concatenate(
        [np.arange(len(source.index), dtype=np.int64) for source in sources if len(source.index)]
    )
    ranked = np.argsort(-confidence, kind="mergesort")
    pairs = np.column_stack((source_id[ranked], actual[ranked], predicted[ranked]))
    _, first, counts = np.unique(pairs, axis=0, return_index=True, return_counts=True)
    chosen = ranked[first]
    order = np.lexsort((chosen, -confidence[chosen], -counts.astype(np.float64)))
    picked = chosen[order][:_LIMIT]
    return np.column_stack((source_id[picked], local[picked]))


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _label_names(contract: ModelingContract) -> list[str]:
    named = next(
        (
            column.categories
            for column in contract.columns
            if column.name == "label_name" and column.categories
        ),
        None,
    )
    if named is not None:
        return [str(item) for item in named]
    target = next(column for column in contract.columns if column.name == contract.target)
    if target.categories is not None:
        return [str(item) for item in target.categories]
    return []


def _flip_rows(
    sources: list[_Source],
    names: list[str],
) -> list[dict[str, int | float | str]]:
    """Pool corruption files: flips, labeled rows, and flip percent per class."""
    width = len(names)
    for source in sources:
        width = max(width, int(source.class_size.size))
    flips = np.zeros(width, dtype=np.int64)
    class_size = np.zeros(width, dtype=np.int64)
    for source in sources:
        count = int(source.flips.size)
        flips[:count] += source.flips
        class_size[:count] += source.class_size
    rows: list[dict[str, int | float | str]] = []
    for index in range(width):
        size = int(class_size[index])
        count = int(flips[index])
        label = names[index] if index < len(names) else str(index)
        rows.append(
            {
                "label_name": label,
                "flips": count,
                "class_size": size,
                "flip_percent": (100.0 * count / size) if size else 0.0,
            }
        )
    return rows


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


def _picture(image: np.ndarray) -> np.ndarray:
    picture = np.asarray(image)
    if picture.dtype == np.uint8:
        picture = picture.astype(np.float32) / np.float32(255.0)
    else:
        picture = picture.astype(np.float32)
        if picture.size and float(np.max(picture)) > 1.5:
            picture = picture / np.float32(255.0)
        picture = np.clip(picture, 0.0, 1.0)
    if picture.ndim == 3 and picture.shape[-1] == 1:
        return picture[..., 0]
    return picture


def _load_picture(source: _Source, local: int) -> np.ndarray:
    with np.load(source.path) as blob:
        images = _as_hwc(np.asarray(blob[source.images_key]))
    return images[int(source.index[local])]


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


def _save_grid(
    chosen: np.ndarray,
    sources: list[_Source],
    path: Path,
    contract: ModelingContract,
) -> None:
    plt.switch_backend("Agg")
    path.parent.mkdir(parents=True, exist_ok=True)
    count = int(chosen.shape[0])
    if count == 0:
        figure, axis = plt.subplots(figsize=(4, 2))
        axis.axis("off")
        figure.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(figure)
        return
    columns = min(4, count)
    rows = int(np.ceil(count / columns))
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(columns * 2.4, rows * 2.8),
        squeeze=False,
    )
    for axis in axes.ravel():
        axis.axis("off")
    for cell in range(count):
        source = sources[int(chosen[cell, 0])]
        local = int(chosen[cell, 1])
        picture = _picture(_load_picture(source, local))
        axis = axes.ravel()[cell]
        if picture.ndim == 2:
            axis.imshow(picture, interpolation="nearest", vmin=0.0, vmax=1.0, cmap="gray")
        else:
            axis.imshow(picture, interpolation="nearest")
    fontsize = 7.0
    figure.canvas.draw()
    for cell in range(count):
        source = sources[int(chosen[cell, 0])]
        local = int(chosen[cell, 1])
        axis = axes.ravel()[cell]
        actual = _class_name(contract, int(source.actual[local]))
        predicted = _class_name(contract, int(source.predicted[local]))
        title = _wrap_column_title(
            figure,
            f"{source.name}: {actual} → {predicted}",
            _column_pixel_width(axis, figure),
            fontsize,
        )
        axis.set_title(title, fontsize=fontsize)
    _spread_title_rows(figure, axes)
    figure.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="07_benchmark", description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--typical-errors-train", type=Path, required=True)
    parser.add_argument("--typical-errors-test", type=Path, required=True)
    parser.add_argument("--flips-report", type=Path, required=True)
    args = parser.parse_args(argv)
    run(
        args.model,
        args.benchmark,
        args.typical_errors_train,
        args.typical_errors_test,
        args.flips_report,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

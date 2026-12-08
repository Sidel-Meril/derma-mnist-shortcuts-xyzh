"""Stage 04: Optuna search for a pretrained DermaMNIST backbone.

``--arch`` picks the ImageNet backbone (resnet18, resnet50, convnext_tiny) and
``--input-size`` the side the 28x28 pixels are resized to inside the model.
``--class-weights`` and ``--sampler`` are fixed experiment options, not tuned;
they are passed to every trial and written next to the tuned params.

``--fixed-params FILE`` skips the search: the learning rate, weight decay, and
batch size are read from FILE (a ``best_params.json`` payload or a flat dict),
the options above are applied on top, and the tuning plots are short
placeholders. Use it to change one factor (loss weights, sampler) while the
optimizer settings stay those of an earlier search.

The study maximizes mean inverse-support-weighted F1 from stratified
cross-validation on the train and test splits together. The val split is not
read: it is the holdout for the final score. Every trial has the same epoch budget. A fold stops early when its eval
focal loss has not improved for ``patience`` epochs, and the trial score
uses the restored best epoch. Optuna prunes a trial on the running mean of
fold inverse-support-weighted F1. Each trial fits the pretrained backbone and
its new classification head on the shared loaders. Trial settings are learning
rate, weight decay, and batch size; depth, width, and dropout are fixed because
the pretrained backbones do not use them. Trials are stored in a local
SQLite database and resumed when that file already holds the study. The sampler
is rebuilt from the config seed by replaying those trials, and that seed is not
written to the database. When the stored study already has the requested number
of completed trials, no new trials run. Tuning plots are written once the study
is finished.

Usage::

    python src/derma_mnist/04_tune.py \
        --data data/images.parquet --pixels data/pixels.npy \
        --split data/split.json --out reports/best_params.json \
        --storage reports/derma_cnn.db \
        --history reports/plots/optimization_history.html \
        --importances reports/plots/param_importances.html \
        --parallel reports/plots/parallel_coordinate.html \
        --slice reports/plots/parameter_slice.html
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path

import numpy as np
import optuna
from optuna.exceptions import ExperimentalWarning, TrialPruned
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from optuna.search_space import IntersectionSearchSpace
from optuna.trial import TrialState
from optuna.visualization import (
    plot_optimization_history,
    plot_parallel_coordinate,
    plot_param_importances,
    plot_slice,
)
from sklearn.model_selection import StratifiedKFold

from derma_mnist.config import EARLY_STOPPING_PATIENCE, MODELING_CONTRACT_PATH, RANDOM_SEED
from derma_mnist.model import (
    ARCHS,
    CLASS_WEIGHT_MODES,
    SAMPLER_MODES,
    Pretrained,
    classification_scores,
    training_device,
)
from derma_mnist.model_contract import ModelingContract
from derma_mnist.tracking import log_charts, log_metrics, run_config, start


def _sqlite_url(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    return "sqlite:///" + path.resolve().as_posix()


def _save_tuning_plots(
    study: optuna.Study,
    history_path: Path,
    importances_path: Path,
    parallel_path: Path,
    slice_path: Path,
) -> None:
    plots = (
        (plot_optimization_history, history_path),
        (plot_param_importances, importances_path),
        (plot_parallel_coordinate, parallel_path),
        (plot_slice, slice_path),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        for plot, path in plots:
            path.parent.mkdir(parents=True, exist_ok=True)
            plot(study).write_html(path)


# Checkpoint keys the pretrained backbones carry but do not use.
_UNUSED_DIMS: dict[str, float | int] = {"n_hidden": 1, "hidden_dim": 128, "dropout": 0.0}
_INT_KEYS = {"n_hidden", "hidden_dim", "batch_size", "in_features", "n_classes", "input_size"}
_STR_KEYS = {"arch", "class_weights", "sampler"}


def _hparams(trial: optuna.Trial) -> dict[str, float | int]:
    """Optimizer settings. Fine-tuning an ImageNet backbone with Adam needs a
    lower learning rate than training from scratch, so the range starts at 1e-4."""
    return {
        **_UNUSED_DIMS,
        "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 3e-4, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
    }


def _typed(params: dict[str, object]) -> dict[str, object]:
    return {
        key: str(value)
        if key in _STR_KEYS
        else int(value)
        if key in _INT_KEYS
        else float(value)
        for key, value in params.items()
    }


def _study_name(options: dict[str, object]) -> str:
    """One stored study per backbone and input size, so a new arch starts fresh."""
    if options["arch"] == "resnet18" and int(options["input_size"]) == 0:
        return "derma_cnn"
    return f"derma_cnn__{options['arch']}__{int(options['input_size'])}"


def _placeholder_plots(paths: tuple[Path, ...], source: Path) -> None:
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            f"<html><body><p>No search: params fixed from {source}.</p></body></html>",
            encoding="utf-8",
        )


def _sampler(trials: list[optuna.trial.FrozenTrial]) -> TPESampler:
    """TPE sampler at ``RANDOM_SEED``, advanced through the stored trials.

    The database keeps the trials and not this generator. Replaying them from
    the config seed continues an uninterrupted study. The seed is not written
    to the database.
    """
    sampler = TPESampler(seed=RANDOM_SEED)
    finished = [
        trial
        for trial in trials
        if trial.state in {TrialState.COMPLETE, TrialState.PRUNED, TrialState.FAIL}
    ]
    if not finished:
        return sampler
    verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        replay = optuna.create_study(direction="maximize", sampler=sampler)
        for trial in sorted(finished, key=lambda item: item.number):
            asked = replay.ask()
            _hparams(asked)
            for step, value in sorted(trial.intermediate_values.items()):
                asked.report(value, step)
            if trial.state == TrialState.COMPLETE:
                if trial.value is None:
                    raise ValueError("completed trial is missing a value")
                replay.tell(asked, trial.value)
            elif trial.state == TrialState.PRUNED:
                replay.tell(asked, state=TrialState.PRUNED)
            else:
                replay.tell(asked, state=TrialState.FAIL)
    finally:
        optuna.logging.set_verbosity(verbosity)
    # The replay study bound this cache. The stored study needs a fresh one.
    sampler._search_space = IntersectionSearchSpace(include_pruned=True)
    return sampler


def run(
    data_path: Path,
    pixels_path: Path,
    split_path: Path,
    out_path: Path,
    *,
    storage_path: Path,
    history_path: Path,
    importances_path: Path,
    parallel_path: Path,
    slice_path: Path,
    n_trials: int = 100,
    epochs: int = 100,
    patience: int = EARLY_STOPPING_PATIENCE,
    n_splits: int = 3,
    arch: str = "resnet18",
    input_size: int = 0,
    class_weights: str = "none",
    sampler: str = "none",
    fixed_params: Path | None = None,
) -> dict[str, object]:
    if arch not in ARCHS:
        raise ValueError(f"arch must be one of {ARCHS}")
    if class_weights not in CLASS_WEIGHT_MODES:
        raise ValueError(f"class_weights must be one of {CLASS_WEIGHT_MODES}")
    if sampler not in SAMPLER_MODES:
        raise ValueError(f"sampler must be one of {SAMPLER_MODES}")
    options: dict[str, object] = {
        "arch": arch,
        "input_size": int(input_size),
        "class_weights": class_weights,
        "sampler": sampler,
    }
    if fixed_params is not None:
        return _run_fixed(
            fixed_params,
            out_path,
            options,
            (history_path, importances_path, parallel_path, slice_path),
        )
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    print(f"tuning on {training_device()}")
    contract = ModelingContract.load(MODELING_CONTRACT_PATH)
    batch, pixels = contract.read(data_path, pixels_path)
    split = json.loads(split_path.read_text(encoding="utf-8"))
    labels = batch[contract.target].detach().cpu().numpy()
    train_idx = np.asarray(split["train_idx"], dtype=np.int64)
    test_idx = np.asarray(split["test_idx"], dtype=np.int64)
    cv_idx = np.concatenate([train_idx, test_idx])
    counts = np.unique(labels[cv_idx], return_counts=True)[1]
    if counts.size == 0 or int(counts.min()) < n_splits:
        raise ValueError(
            f"cross-validation needs at least {n_splits} rows of each class in train and test"
        )
    folds = _folds(contract, pixels, labels, cv_idx, n_splits)
    tensor = contract.tensor_feature()
    if tensor.shape is None:
        raise ValueError("pixels feature is missing a shape")
    in_features = math.prod(tensor.shape)
    target = next(column for column in contract.columns if column.name == contract.target)
    if not target.categories:
        raise ValueError("target is missing categories")
    n_classes = len(target.categories)

    def objective(trial: optuna.Trial) -> float:
        chosen = {**_hparams(trial), **options}
        chosen["in_features"] = in_features
        chosen["n_classes"] = n_classes
        scores: list[float] = []
        for fold_number, (fit_x, fit_y, val_x, val_y) in enumerate(folds):
            model = Pretrained.from_hparams(chosen)
            seed = RANDOM_SEED + trial.number * n_splits + fold_number
            train_loader, val_loader = model.data_loaders(
                fit_x,
                fit_y,
                val_x,
                val_y,
                batch_size=int(chosen["batch_size"]),
                seed=seed,
                sampler=sampler,
            )
            model.fit_from_dataset(
                train_loader,
                val_loader,
                chosen,
                epochs=epochs,
                seed=seed,
                patience=patience,
                monitor="loss",
            )
            proba = model.predict_proba(val_x, int(chosen["batch_size"]))
            scored = classification_scores(val_y, proba.argmax(axis=1))
            fold_score = scored["inv_weight_f1"]
            if fold_score is None:
                raise ValueError("inv_weight_f1 is missing")
            scores.append(fold_score)
            trial.report(float(np.mean(scores)), fold_number)
            if trial.should_prune():
                raise TrialPruned()
        score = float(np.mean(scores))
        trial.set_user_attr("val_inv_weight_f1", score)
        return score

    study = optuna.create_study(
        direction="maximize",
        sampler=TPESampler(seed=RANDOM_SEED),
        pruner=MedianPruner(),
        study_name=_study_name(options),
        storage=_sqlite_url(storage_path),
        load_if_exists=True,
    )
    study.sampler = _sampler(study.trials)
    remaining = n_trials - sum(trial.state == TrialState.COMPLETE for trial in study.trials)
    if remaining > 0:
        study.optimize(objective, n_trials=remaining, n_jobs=1)
    if study.best_value is None:
        raise RuntimeError("optuna finished without a completed trial")
    params = _typed(
        {
            **_UNUSED_DIMS,
            **study.best_params,
            **options,
            "in_features": in_features,
            "n_classes": n_classes,
        }
    )
    val_inv_weight_f1 = float(study.best_trial.user_attrs["val_inv_weight_f1"])
    _save_tuning_plots(study, history_path, importances_path, parallel_path, slice_path)
    payload: dict[str, object] = {
        "params": params,
        "val_inv_weight_f1": val_inv_weight_f1,
        "n_trials": n_trials,
        "epochs": epochs,
        "n_splits": n_splits,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"tuned val_inv_weight_f1={payload['val_inv_weight_f1']:.3f} -> {out_path}; "
        f"trials -> {storage_path}"
    )
    with start(
        "tune",
        run_config(
            params,
            epochs=epochs,
            n_trials=n_trials,
            n_splits=n_splits,
            patience=patience,
            val_inv_weight_f1=val_inv_weight_f1,
        ),
    ) as tracked:
        log_metrics(tracked, {"val_inv_weight_f1": val_inv_weight_f1})
        log_metrics(tracked, dict(params), prefix="best_params")
        log_charts(
            tracked,
            {
                "charts/optimization_history": history_path,
                "charts/param_importances": importances_path,
                "charts/parallel_coordinate": parallel_path,
                "charts/parameter_slice": slice_path,
            },
        )
    return payload


def _run_fixed(
    source: Path,
    out_path: Path,
    options: dict[str, object],
    plot_paths: tuple[Path, ...],
) -> dict[str, object]:
    """Skip Optuna: take the optimizer settings from ``source``, apply ``options``."""
    loaded = json.loads(source.read_text(encoding="utf-8"))
    stored = loaded.get("params", loaded)
    contract = ModelingContract.load(MODELING_CONTRACT_PATH)
    tensor = contract.tensor_feature()
    if tensor.shape is None:
        raise ValueError("pixels feature is missing a shape")
    target = next(column for column in contract.columns if column.name == contract.target)
    if not target.categories:
        raise ValueError("target is missing categories")
    params = _typed(
        {
            **_UNUSED_DIMS,
            "lr": stored["lr"],
            "weight_decay": stored["weight_decay"],
            "batch_size": stored["batch_size"],
            **options,
            "in_features": math.prod(tensor.shape),
            "n_classes": len(target.categories),
        }
    )
    _placeholder_plots(plot_paths, source)
    payload: dict[str, object] = {
        "params": params,
        "val_inv_weight_f1": loaded.get("val_inv_weight_f1"),
        "fixed_from": source.as_posix(),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"fixed params from {source} -> {out_path}")
    with start("tune", run_config(params, fixed_from=source.as_posix())) as tracked:
        log_metrics(tracked, dict(params), prefix="best_params")
    return payload


def _folds(
    contract: ModelingContract,
    pixels: np.ndarray,
    labels: np.ndarray,
    train_idx: np.ndarray,
    n_splits: int,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    folds: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for fit_pos, val_pos in splitter.split(train_idx, labels[train_idx]):
        fit_idx = train_idx[fit_pos]
        val_idx = train_idx[val_pos]
        folds.append(
            (
                contract.feature_matrix(pixels, fit_idx),
                labels[fit_idx],
                contract.feature_matrix(pixels, val_idx),
                labels[val_idx],
            )
        )
    return folds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="04_tune", description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--pixels", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--storage", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--importances", type=Path, required=True)
    parser.add_argument("--parallel", type=Path, required=True)
    parser.add_argument("--slice", type=Path, required=True)
    parser.add_argument("--n-trials", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--arch", choices=ARCHS, default="resnet18")
    parser.add_argument("--input-size", type=int, default=0)
    parser.add_argument("--class-weights", choices=CLASS_WEIGHT_MODES, default="none")
    parser.add_argument("--sampler", choices=SAMPLER_MODES, default="none")
    parser.add_argument("--fixed-params", type=Path, default=None)
    args = parser.parse_args(argv)
    run(
        args.data,
        args.pixels,
        args.split,
        args.out,
        storage_path=args.storage,
        history_path=args.history,
        importances_path=args.importances,
        parallel_path=args.parallel,
        slice_path=args.slice,
        n_trials=args.n_trials,
        epochs=args.epochs,
        patience=args.patience,
        n_splits=args.n_splits,
        arch=args.arch,
        input_size=args.input_size,
        class_weights=args.class_weights,
        sampler=args.sampler,
        fixed_params=args.fixed_params,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

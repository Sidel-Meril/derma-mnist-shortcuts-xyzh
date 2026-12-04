"""Stage 04: Optuna search for the DermaMNIST ResNet-18.

The study maximizes mean inverse-support-weighted F1 from stratified
cross-validation on the train and test splits together. The val split is not
read. Every trial has the same epoch budget. A fold stops early when its eval
cross-entropy has not improved for ``patience`` epochs, and the trial score
uses the restored best epoch. Optuna prunes a trial on the running mean of
fold inverse-support-weighted F1, checked after every epoch and after every
fold, once the first ``_WARMUP_STEPS`` steps have passed. Each trial fits a
pretrained ResNet-18 and its new classification head on the shared loaders.
The trial setting is batch size. Learning rate and weight decay stay at the
configured values. ResNet-18 does not read depth, width, or dropout, so those
are fixed values that keep the checkpoint record complete. Trials are stored
in a local SQLite database and resumed
when that file already holds the study. The Optuna sampler is rebuilt from the
config seed by replaying those trials, and that seed is not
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
from collections.abc import Callable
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

from derma_mnist.config import (
    EARLY_STOPPING_PATIENCE,
    LEARNING_RATE,
    MODELING_CONTRACT_PATH,
    RANDOM_SEED,
    WEIGHT_DECAY,
)
from derma_mnist.model import ResNet18, classification_scores, training_device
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


# ResNet-18 does not read depth, width, or dropout. The checkpoint record still
# needs them, so they are fixed here rather than searched.
_FIXED_ARCH: dict[str, float | int] = {"n_hidden": 1, "hidden_dim": 128, "dropout": 0.0}

# Steps before the median pruner may stop a trial. Early epochs are noisy.
_WARMUP_STEPS = 3


def _hparams(trial: optuna.Trial) -> dict[str, float | int]:
    return {
        **_FIXED_ARCH,
        "lr": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64]),
    }


def _step(fold_number: int, epoch: int, epochs: int) -> int:
    """Optuna step for one epoch of one fold.

    Each fold owns ``epochs + 1`` steps: one per epoch, then one for the fold
    score of the restored best epoch at ``epoch == epochs``. The same fold and
    epoch map to the same step in every trial, so the median pruner compares
    like with like.
    """
    return fold_number * (epochs + 1) + epoch


def _epoch_reporter(
    trial: optuna.Trial,
    fold_scores: list[float],
    fold_number: int,
    epochs: int,
) -> Callable[[int, dict[str, float | None]], None]:
    """Per-epoch pruning hook for ``fit_from_dataset``.

    Reports the mean of the finished folds' scores and this epoch's eval
    inverse-support-weighted F1, and raises ``TrialPruned`` when the pruner
    says so. A weak trial then stops a few epochs into its first fold instead
    of after a whole fold. ``fold_scores`` is read when each epoch ends.
    """

    def report(epoch: int, scores: dict[str, float | None]) -> None:
        value = scores["inv_weight_f1"]
        if value is None:
            raise ValueError("inv_weight_f1 is missing")
        trial.report(float(np.mean([*fold_scores, value])), _step(fold_number, epoch, epochs))
        if trial.should_prune():
            raise TrialPruned()

    return report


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
) -> dict[str, object]:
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
        chosen = _hparams(trial)
        chosen["in_features"] = in_features
        chosen["n_classes"] = n_classes
        scores: list[float] = []
        for fold_number, (fit_x, fit_y, val_x, val_y) in enumerate(folds):
            model = ResNet18.from_hparams(chosen)
            seed = RANDOM_SEED + trial.number * n_splits + fold_number
            train_loader, val_loader = model.data_loaders(
                fit_x,
                fit_y,
                val_x,
                val_y,
                batch_size=int(chosen["batch_size"]),
                seed=seed,
            )
            model.fit_from_dataset(
                train_loader,
                val_loader,
                chosen,
                epochs=epochs,
                seed=seed,
                patience=patience,
                monitor="loss",
                on_epoch=_epoch_reporter(trial, scores, fold_number, epochs),
            )
            del train_loader, val_loader
            model.to(training_device())
            proba = model.predict_proba(val_x, int(chosen["batch_size"]))
            model.cpu()
            scored = classification_scores(val_y, proba.argmax(axis=1))
            fold_score = scored["inv_weight_f1"]
            if fold_score is None:
                raise ValueError("inv_weight_f1 is missing")
            scores.append(fold_score)
            trial.report(float(np.mean(scores)), _step(fold_number, epochs, epochs))
            if trial.should_prune():
                raise TrialPruned()
        score = float(np.mean(scores))
        trial.set_user_attr("val_inv_weight_f1", score)
        return score

    study = optuna.create_study(
        direction="maximize",
        sampler=TPESampler(seed=RANDOM_SEED),
        pruner=MedianPruner(n_warmup_steps=_WARMUP_STEPS),
        study_name="derma_cnn",
        storage=_sqlite_url(storage_path),
        load_if_exists=True,
    )
    _require_recipe(study)
    study.sampler = _sampler(study.trials)
    remaining = n_trials - sum(trial.state == TrialState.COMPLETE for trial in study.trials)
    if remaining > 0:
        study.optimize(objective, n_trials=remaining, n_jobs=1)
    if study.best_value is None:
        raise RuntimeError("optuna finished without a completed trial")
    params = {
        key: int(value)
        if key in {"n_hidden", "hidden_dim", "batch_size", "in_features", "n_classes"}
        else float(value)
        for key, value in {
            **_FIXED_ARCH,
            **study.best_params,
            "lr": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "in_features": in_features,
            "n_classes": n_classes,
        }.items()
    }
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


def _require_recipe(study: optuna.Study) -> None:
    """Reject a stored study whose trials searched learning rate or weight decay."""
    for trial in study.trials:
        params = trial.params
        if "lr" not in params and "weight_decay" not in params:
            continue
        lr = params.get("lr")
        decay = params.get("weight_decay")
        if (
            lr is None
            or decay is None
            or not math.isclose(float(lr), LEARNING_RATE)
            or not math.isclose(float(decay), WEIGHT_DECAY)
        ):
            raise ValueError(
                "stored trials use a different learning rate or weight decay; "
                "start this recipe with a new storage file"
            )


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
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE)
    parser.add_argument("--n-splits", type=int, default=3)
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
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

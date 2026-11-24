"""Weights & Biases tracking shared by tune, train, and eval."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import wandb

ENTITY = "sidel-meril-sidel-meril"
PROJECT = "derma-mnist-shortcuts"

_SCORES = ("accuracy_macro", "accuracy_micro", "f1_macro", "f1_micro")


def run_config(
    hparams: Mapping[str, object] | None = None,
    **extra: object,
) -> dict[str, object]:
    """Run metadata: architecture, dataset, and the numeric hyperparameters."""
    config: dict[str, object] = {
        "architecture": "CNN",
        "dataset": "DermaMNIST",
    }
    if hparams is not None:
        for key, value in hparams.items():
            if isinstance(value, bool) or not isinstance(value, (int, float, str)):
                continue
            config[str(key)] = value
    config.update(extra)
    return config


def start(job: str, config: Mapping[str, object]) -> wandb.Run:
    """Start a run in the DermaMNIST project. A later stage finishes the previous one."""
    return wandb.init(
        entity=ENTITY,
        project=PROJECT,
        job_type=job,
        config=dict(config),
        reinit="finish_previous",
    )


def log_metrics(run: wandb.Run, metrics: Mapping[str, object], *, prefix: str = "") -> None:
    """Log numeric scores. Missing scores stay off the run."""
    payload: dict[str, float | int] = {}
    for key, value in metrics.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        name = f"{prefix}/{key}" if prefix else str(key)
        payload[name] = value
    if payload:
        run.log(payload)


def log_per_class(run: wandb.Run, split: str, rows: list[dict[str, float | str]]) -> None:
    """Log one split's per-class precision, recall, and F1 as a table and as scalars."""
    table = wandb.Table(columns=["label_name", "precision", "recall", "f1"])
    scalars: dict[str, float] = {}
    for row in rows:
        label = str(row["label_name"])
        precision = float(row["precision"])
        recall = float(row["recall"])
        f1 = float(row["f1"])
        table.add_data(label, precision, recall, f1)
        scalars[f"{split}/per_class/{label}/precision"] = precision
        scalars[f"{split}/per_class/{label}/recall"] = recall
        scalars[f"{split}/per_class/{label}/f1"] = f1
    run.log({f"{split}/per_class": table, **scalars})


def log_history(run: wandb.Run, history: Mapping[str, list[float]]) -> None:
    """Log one train and test point for each epoch that ran."""
    for step in range(len(history["train"])):
        row: dict[str, float] = {
            "train/loss": float(history["train"][step]),
            "test/loss": float(history["eval"][step]),
        }
        for metric in _SCORES:
            train_value = history[f"{metric}_train"][step]
            test_value = history[f"{metric}_eval"][step]
            if train_value is not None:
                row[f"train/{metric}"] = float(train_value)
            if test_value is not None:
                row[f"test/{metric}"] = float(test_value)
        run.log(row)


def log_charts(run: wandb.Run, charts: Mapping[str, Path]) -> None:
    """Log PNG charts as images and HTML charts as HTML."""
    payload: dict[str, wandb.Image | wandb.Html] = {}
    for name, path in charts.items():
        if path.suffix.lower() == ".html":
            payload[name] = wandb.Html(path)
        else:
            payload[name] = wandb.Image(str(path))
    if payload:
        run.log(payload)


def finish(run: wandb.Run) -> None:
    run.finish()

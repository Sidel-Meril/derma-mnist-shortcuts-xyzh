"""Weights & Biases tracking shared by tune, train, and eval.

One ``dvc repro`` is one run. Each stage is its own process, so the first stage
starts the run and the later stages resume it. The id, name, and URL are kept
in ``wandb/dvc_repro.json`` next to the process that launched ``dvc repro``.
Each stage prints the run name and URL when it starts, and
``python -m derma_mnist.tracking`` prints them after the repro.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import psutil
import wandb

from derma_mnist.config import project_root

ENTITY = "sidel-meril-sidel-meril"
PROJECT = "derma-mnist-shortcuts"

_SCORES = ("accuracy_macro", "accuracy_micro", "f1_macro", "f1_micro")


def run_config(
    hparams: Mapping[str, object] | None = None,
    **extra: object,
) -> dict[str, object]:
    """Run metadata: architecture, dataset, and the numeric hyperparameters."""
    config: dict[str, object] = {
        "architecture": "DummyClassifier(most_frequent)",
        "dataset": "DermaMNIST",
    }
    if hparams is not None:
        for key, value in hparams.items():
            if isinstance(value, bool) or not isinstance(value, (int, float, str)):
                continue
            config[str(key)] = value
    config.update(extra)
    return config


def _state_path() -> Path:
    return project_root() / "wandb" / "dvc_repro.json"


def _command(process: psutil.Process) -> str:
    try:
        return " ".join(process.cmdline()).lower()
    except (psutil.Error, OSError):
        return ""


def _created(process: psutil.Process) -> str:
    try:
        return f"{process.create_time():.3f}"
    except (psutil.Error, OSError):
        return "0"


def _parent(process: psutil.Process) -> psutil.Process | None:
    try:
        return process.parent()
    except (psutil.Error, OSError):
        return None


def _session_key() -> str:
    """Identity of this ``dvc repro``. A stage run by hand uses its own process."""
    process = psutil.Process()
    seen: set[int] = set()
    current: psutil.Process | None = process
    while current is not None and current.pid not in seen:
        seen.add(current.pid)
        command = _command(current)
        if "dvc" in command and "repro" in command:
            return f"dvc-{current.pid}-{_created(current)}"
        current = _parent(current)
    return f"proc-{process.pid}-{_created(process)}"


def _read_state() -> dict[str, object] | None:
    path = _state_path()
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def _chart_paths(state: dict[str, object] | None) -> dict[str, str]:
    if state is None or not isinstance(state.get("charts"), dict):
        return {}
    stored = state["charts"]
    return {str(key): str(value) for key, value in stored.items()}


def _write_state(
    key: str,
    run_id: str,
    stages: list[str],
    charts: dict[str, str] | None = None,
    *,
    name: str | None = None,
    url: str | None = None,
) -> None:
    path = _state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "key": key,
        "run_id": run_id,
        "name": name,
        "url": url,
        "stages": stages,
        "charts": charts or {},
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _optional_str(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def run_link() -> tuple[str | None, str | None]:
    """Name and URL of the latest ``dvc repro`` run, from ``wandb/dvc_repro.json``."""
    state = _read_state()
    if state is None:
        return None, None
    return _optional_str(state.get("name")), _optional_str(state.get("url"))


def _describe(name: str | None, url: str | None) -> str:
    return f"wandb run: {name or '(unnamed)'} {url or '(no url: offline or disabled)'}"


def start(job: str, config: Mapping[str, object]) -> wandb.Run:
    """Resume this ``dvc repro`` run, or start it on the first stage."""
    key = _session_key()
    state = _read_state()
    run_id = state.get("run_id") if state is not None else None
    resumed = (
        state is not None
        and state.get("key") == key
        and isinstance(run_id, str)
        and run_id != ""
    )
    settings: dict[str, object] = {
        "entity": ENTITY,
        "project": PROJECT,
        "config": dict(config),
        "allow_val_change": True,
        "reinit": "finish_previous",
    }
    if resumed:
        settings["id"] = run_id
        settings["resume"] = "allow"
    else:
        settings["job_type"] = "dvc"
    run = wandb.init(**settings)
    stages: list[str] = []
    if resumed and isinstance(state.get("stages"), list):
        stages = [str(item) for item in state["stages"]]
    if job not in stages:
        stages.append(job)
    charts = _chart_paths(state) if resumed else {}
    name = _optional_str(getattr(run, "name", None))
    url = _optional_str(getattr(run, "url", None))
    if isinstance(run.id, str) and run.id:
        _write_state(key, run.id, stages, charts, name=name, url=url)
    run.config.update({"stages": stages}, allow_val_change=True)
    print(_describe(name, url), flush=True)
    return run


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
    """Log charts. Every PNG from this repro is repeated so the latest step shows them."""
    state = _read_state()
    saved = _chart_paths(state)
    for name, path in charts.items():
        saved[str(name)] = str(path)
    if (
        state is not None
        and isinstance(state.get("key"), str)
        and isinstance(state.get("run_id"), str)
    ):
        stages_raw = state.get("stages")
        stages = [str(item) for item in stages_raw] if isinstance(stages_raw, list) else []
        _write_state(
            state["key"],
            state["run_id"],
            stages,
            saved,
            name=_optional_str(state.get("name")),
            url=_optional_str(state.get("url")),
        )
    payload: dict[str, wandb.Image | wandb.Html] = {}
    for name, raw in saved.items():
        path = Path(raw)
        if not path.is_file():
            continue
        if path.suffix.lower() == ".html":
            if name in charts:
                payload[name] = wandb.Html(path)
            continue
        payload[name] = wandb.Image(str(path))
    if payload:
        run.log(payload)


def finish(run: wandb.Run) -> None:
    run.finish()


def main() -> int:
    """Print the latest ``dvc repro`` run name and URL. Exit 1 when none is stored."""
    name, url = run_link()
    if name is None and url is None:
        print(f"no wandb run recorded in {_state_path()}")
        return 1
    print(_describe(name, url))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Demo coverage: contract checks, normalized pixels, and a small Optuna search."""

from __future__ import annotations

import json
import runpy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import pandera.errors
import pytest
import torch
from optuna.exceptions import TrialPruned
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.models import resnet18

import derma_mnist.model as model_lib
from derma_mnist.config import (
    DATA_CONTRACT_PATH,
    EARLY_STOPPING_PATIENCE,
    LEARNING_RATE,
    MODELING_CONTRACT_PATH,
    WEIGHT_DECAY,
    project_root,
)
from derma_mnist.data_contract import DataContract
from derma_mnist.model import CNN, ResNet18
from derma_mnist.model_contract import ModelingContract

ROOT = Path(__file__).resolve().parents[1]

_STAGES: dict[str, dict] = {}


def _stage(filename: str) -> dict:
    loaded = _STAGES.get(filename)
    if loaded is None:
        loaded = runpy.run_path(str(ROOT / "src" / "derma_mnist" / filename))
        _STAGES[filename] = loaded
    return loaded


def _sample(n_per_class: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    count = n_per_class * 7
    images = np.zeros((count, 128, 128, 3), dtype=np.uint8)
    labels = np.repeat(np.arange(7, dtype=np.int64), n_per_class)
    images[0] = 255
    if n_per_class >= 4:
        pattern = np.array(["train", "train", "val", "test"] + ["train"] * (n_per_class - 4))
        splits = np.tile(pattern, 7)
    else:
        splits = np.array(["train"] * count)
    return images, labels, splits


def _write_raw(
    tmp_path: Path, sample: tuple[np.ndarray, np.ndarray, np.ndarray]
) -> tuple[Path, Path]:
    raw_path = tmp_path / "raw_images.parquet"
    images_path = tmp_path / "raw_images.npy"
    _stage("01_get_data.py")["load_data"](raw_path, images_path, sample=sample)
    return raw_path, images_path


def test_normalized_pixels_match_contract(tmp_path: Path):
    images, labels, splits = _sample(n_per_class=1)
    images[1] = 0
    raw_path, images_path = _write_raw(tmp_path, (images, labels, splits))
    out_path = tmp_path / "images.parquet"
    pixels_path = tmp_path / "pixels.npy"
    batch = _stage("02_engineer.py")["run"](raw_path, images_path, out_path, pixels_path)
    pixels = np.load(pixels_path)
    contract = ModelingContract.load(MODELING_CONTRACT_PATH)
    label_names = next(
        column.categories for column in contract.columns if column.name == "label_name"
    )

    assert list(batch.keys()) == [
        "image_id",
        "label",
        "label_name",
        "derma_split",
        "derma_split_official",
        "lesion_id",
        "pixel_mean",
    ]
    assert batch["lesion_id"].tolist() == batch["image_id"].tolist()
    assert label_names is not None
    assert label_names[int(batch["label_name"][0])] == (
        "actinic keratoses and intraepithelial carcinoma"
    )
    assert label_names[int(batch["label_name"][1])] == "basal cell carcinoma"
    assert int(batch["image_id"][0]) == 1
    assert pixels.shape == (7, 3, 128, 128)
    assert np.allclose(pixels[0], 1.0)
    assert np.allclose(pixels[1], -1.0)
    assert float(batch["pixel_mean"][0]) == pytest.approx(1.0)
    assert float(batch["pixel_mean"][1]) == pytest.approx(-1.0)
    contract.validate(batch)


def test_unknown_label_is_rejected(tmp_path: Path):
    images, labels, splits = _sample(n_per_class=1)
    labels = labels.copy()
    labels[0] = 11
    raw_path, images_path = _write_raw(tmp_path, (images, labels, splits))
    with pytest.raises(pandera.errors.SchemaError):
        _stage("02_engineer.py")["run"](
            raw_path,
            images_path,
            tmp_path / "images.parquet",
            tmp_path / "pixels.npy",
        )


def _lesion_sample(tmp_path: Path) -> tuple[Path, Path, pd.DataFrame]:
    """28 photos; lesion 1 spans train+test, lesion 2 spans val+test, the rest are single."""
    images, labels, splits = _sample(n_per_class=4)
    raw_path, images_path = _write_raw(tmp_path, (images, labels, splits))
    raw = pd.read_parquet(raw_path)
    lesion_ids = np.arange(100, 100 + len(raw))
    train_row = int(np.flatnonzero(splits == "train")[0])
    val_row = int(np.flatnonzero(splits == "val")[0])
    test_rows = np.flatnonzero(splits == "test")
    lesion_ids[[train_row, test_rows[0]]] = 1
    lesion_ids[[val_row, test_rows[1]]] = 2
    lesion_map = pd.DataFrame(
        {
            "image_id": raw["image_id"],
            "isic_id": [f"ISIC_{i:07d}" for i in range(len(raw))],
            "lesion_id": lesion_ids,
        }
    )
    return raw_path, images_path, lesion_map


def test_lesion_fix_moves_leaked_lesions_to_train(tmp_path: Path):
    raw_path, images_path, lesion_map = _lesion_sample(tmp_path)
    out_path = tmp_path / "images.parquet"
    _stage("02_engineer.py")["run"](
        raw_path, images_path, out_path, tmp_path / "pixels.npy", lesion_map=lesion_map
    )
    table = pd.read_parquet(out_path)

    sides = table.groupby("lesion_id")["derma_split"].nunique()
    assert (sides == 1).all()
    assert set(table.loc[table["lesion_id"].isin([1, 2]), "derma_split"]) == {"train"}
    moved = table["derma_split"] != table["derma_split_official"]
    assert int(moved.sum()) == 3
    assert len(table) == len(lesion_map)

    split = _stage("03_split.py")["run"](out_path, tmp_path / "split.json")
    for a, b in [("train_idx", "val_idx"), ("train_idx", "test_idx"), ("val_idx", "test_idx")]:
        left = set(table["lesion_id"].iloc[split[a]])
        right = set(table["lesion_id"].iloc[split[b]])
        assert not left & right


def test_official_split_flag_keeps_leaked_lesions(tmp_path: Path):
    raw_path, images_path, lesion_map = _lesion_sample(tmp_path)
    out_path = tmp_path / "images.parquet"
    _stage("02_engineer.py")["run"](
        raw_path,
        images_path,
        out_path,
        tmp_path / "pixels.npy",
        lesion_map=lesion_map,
        fix_split=False,
    )
    table = pd.read_parquet(out_path)
    assert (table["derma_split"] == table["derma_split_official"]).all()
    assert table.loc[table["lesion_id"] == 1, "derma_split"].nunique() == 2


def test_lesion_map_must_cover_every_image(tmp_path: Path):
    raw_path, images_path, lesion_map = _lesion_sample(tmp_path)
    with pytest.raises(ValueError, match="lesion map has no row"):
        _stage("02_engineer.py")["run"](
            raw_path,
            images_path,
            tmp_path / "images.parquet",
            tmp_path / "pixels.npy",
            lesion_map=lesion_map.iloc[1:],
        )


def test_official_derma_split_is_kept(tmp_path: Path):
    frame_path = tmp_path / "images.parquet"
    pd.DataFrame({"derma_split": ["train", "val", "test", "test"]}).to_parquet(
        frame_path, index=False
    )
    payload = _stage("03_split.py")["run"](frame_path, tmp_path / "split.json", test_size=0.5)
    assert payload["train_idx"] == [0]
    assert payload["val_idx"] == [1]
    assert payload["test_idx"] == [2, 3]


def test_cnn_builds_loaders(tmp_path: Path):
    raw_path, images_path = _write_raw(tmp_path, _sample(n_per_class=2))
    data_path = tmp_path / "images.parquet"
    pixels_path = tmp_path / "pixels.npy"
    _stage("02_engineer.py")["run"](raw_path, images_path, data_path, pixels_path)
    split = _stage("03_split.py")["run"](data_path, tmp_path / "split.json", test_size=0.5)
    saved = json.loads((tmp_path / "split.json").read_text(encoding="utf-8"))
    contract = ModelingContract.load(MODELING_CONTRACT_PATH)
    _batch, pixels = contract.read(data_path, pixels_path)
    labels = _batch[contract.target].detach().cpu().numpy()
    train_rows = np.asarray(split["train_idx"])
    test_rows = np.asarray(split["test_idx"])
    _train_loader, test_loader = CNN.data_loaders(
        contract.feature_matrix(pixels, train_rows),
        labels[train_rows],
        contract.feature_matrix(pixels, test_rows),
        labels[test_rows],
        batch_size=4,
        seed=7,
    )
    test_x, test_y = next(iter(test_loader))
    taken = len(test_x)
    assert set(saved) == {"train_idx", "val_idx", "test_idx"}
    assert saved["val_idx"] == []
    assert "train_loader" not in split
    assert tuple(test_x.shape[1:]) == (3, 128, 128)
    assert test_loader.rows == len(test_rows)
    assert np.allclose(test_x.cpu().numpy(), pixels[test_rows[:taken]])
    assert np.array_equal(test_y.cpu().numpy(), labels[test_rows[:taken]])


def test_train_and_eval_loaders_keep_stored_pixels():
    features = np.zeros((5, 3, 128, 128), dtype=np.float32)
    features[0, :, 0, 0] = 1.0
    labels = np.arange(5, dtype=np.int64)
    train_loader, eval_loader = CNN.data_loaders(
        features,
        labels,
        features,
        labels,
        batch_size=4,
        seed=7,
    )
    assert train_loader.drop_last
    assert not eval_loader.drop_last
    assert len(train_loader) == 1
    eval_x, eval_y = next(iter(eval_loader))
    train_x, train_y = next(iter(train_loader))
    assert tuple(eval_x.shape) == (4, 3, 128, 128)
    assert tuple(train_x.shape) == (4, 3, 128, 128)
    assert np.allclose(eval_x.cpu().numpy(), features[:4])
    assert np.array_equal(eval_y.cpu().numpy(), labels[:4])
    assert np.allclose(train_x.cpu().numpy(), features[train_y.cpu().numpy()])


def test_train_loader_weights_are_inverse_sqrt_class_counts():
    features = np.zeros((6, 3, 128, 128), dtype=np.float32)
    features[:, 0, 0, 0] = np.arange(6, dtype=np.float32)
    labels = np.array([0, 0, 0, 0, 1, 1], dtype=np.int64)
    train_loader, eval_loader = CNN.data_loaders(
        features,
        labels,
        features[:2],
        labels[:2],
        batch_size=2,
        seed=7,
    )
    weights = train_loader.weights
    assert weights is not None
    assert train_loader.rows == len(labels)
    expected = np.array([0.5, 0.5, 0.5, 0.5, 1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)])
    assert np.allclose(weights.numpy(), expected)
    assert eval_loader.weights is None
    reference = torch.Generator()
    reference.manual_seed(7)
    sampler = WeightedRandomSampler(weights, len(labels), replacement=True, generator=reference)
    drawn = [int(value) for batch_x, _ in train_loader for value in batch_x[:, 0, 0, 0].tolist()]
    assert drawn == list(sampler)[: len(drawn)]


def test_resnet18_trains_backbone_and_head_on_cnn_loaders(monkeypatch: pytest.MonkeyPatch):
    hparams = {**_tiny_hparams(), "in_features": 49152, "n_classes": 7}
    model = ResNet18.from_hparams(hparams)
    fresh = resnet18(weights=None)
    assert isinstance(model, CNN)
    assert model.backbone.fc.out_features == 7
    assert model.backbone.fc.in_features == fresh.fc.in_features
    assert not torch.equal(model.backbone.conv1.weight, fresh.conv1.weight)
    assert all(param.requires_grad for param in model.parameters())
    # 5 rows / batch 4 leaves a size-1 train batch; drop_last keeps BatchNorm safe.
    features = np.linspace(-1.0, 1.0, num=5 * 3 * 128 * 128, dtype=np.float32).reshape(
        5, 3, 128, 128
    )
    labels = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    train_loader, eval_loader = model.data_loaders(
        features,
        labels,
        features,
        labels,
        batch_size=4,
        seed=0,
    )
    assert train_loader.drop_last
    assert len(train_loader) == 1
    batch_x, _batch_y = next(iter(eval_loader))
    assert tuple(batch_x.shape) == (4, 3, 128, 128)
    assert tuple(model(batch_x.cpu()).shape) == (4, 7)
    stem = model.backbone.conv1.weight.detach().clone()
    head = model.backbone.fc.weight.detach().clone()
    opened: dict[str, torch.Tensor] = {}
    real_adamw = model_lib.torch.optim.AdamW

    def recording_adamw(params, lr: float, weight_decay: float):
        opened["conv1"] = model.backbone.conv1.weight.detach().cpu().clone()
        opened["fc"] = model.backbone.fc.weight.detach().cpu().clone()
        return real_adamw(params, lr=lr, weight_decay=weight_decay)

    monkeypatch.setattr(model_lib.torch.optim, "AdamW", recording_adamw)
    # float16 loss scaling skips its first overflowing steps; this checks which
    # weights train, so it runs in float32.
    monkeypatch.setattr(model_lib, "_amp_dtype", lambda device: None)
    history = model.fit_from_dataset(train_loader, eval_loader, hparams, epochs=1, seed=0)
    assert len(history["train"]) == 1
    assert torch.equal(opened["conv1"], stem)
    assert not torch.equal(opened["fc"], head)
    assert not torch.equal(model.backbone.conv1.weight.detach().cpu(), opened["conv1"])
    assert not torch.equal(model.backbone.fc.weight.detach().cpu(), opened["fc"])


def test_holdout_roundtrip(tmp_path: Path):
    raw_path, images_path = _write_raw(tmp_path, _sample())
    data_path = tmp_path / "images.parquet"
    pixels_path = tmp_path / "pixels.npy"
    split_path = tmp_path / "split.json"
    params_path = tmp_path / "best_params.json"
    storage_path = tmp_path / "derma_cnn.db"
    history_path = tmp_path / "optimization_history.html"
    importances_path = tmp_path / "param_importances.html"
    parallel_path = tmp_path / "parallel_coordinate.html"
    slice_path = tmp_path / "parameter_slice.html"
    model_path = tmp_path / "derma_cnn.pt"
    plot_path = tmp_path / "loss.png"
    accuracy_path = tmp_path / "accuracy.png"
    f1_path = tmp_path / "f1.png"
    tune_paths = {
        "storage_path": storage_path,
        "history_path": history_path,
        "importances_path": importances_path,
        "parallel_path": parallel_path,
        "slice_path": slice_path,
    }
    _stage("02_engineer.py")["run"](raw_path, images_path, data_path, pixels_path)
    split = _stage("03_split.py")["run"](data_path, split_path, test_size=0.5)
    tuned = _stage("04_tune.py")["run"](
        data_path,
        pixels_path,
        split_path,
        params_path,
        n_trials=1,
        epochs=1,
        n_splits=2,
        **tune_paths,
    )
    for path in (history_path, importances_path, parallel_path, slice_path):
        path.unlink()
    resumed = _stage("04_tune.py")["run"](
        data_path,
        pixels_path,
        split_path,
        params_path,
        n_trials=1,
        epochs=1,
        n_splits=2,
        **tune_paths,
    )
    _stage("05_train.py")["run"](
        data_path,
        pixels_path,
        split_path,
        params_path,
        model_path,
        epochs=1,
        plot_path=plot_path,
        accuracy_path=accuracy_path,
        f1_path=f1_path,
    )
    written = _stage("06_eval.py")["run"](
        data_path,
        pixels_path,
        split_path,
        model_path,
        tmp_path / "evaluation_train.json",
        tmp_path / "evaluation_test.json",
        val_metrics_path=tmp_path / "evaluation_val.json",
        confusion_train_path=tmp_path / "confusion_matrix_train.png",
        confusion_test_path=tmp_path / "confusion_matrix_test.png",
        confusion_val_path=tmp_path / "confusion_matrix_val.png",
        confusion_pred_norm_train_path=tmp_path / "confusion_matrix_pred_norm_train.png",
        confusion_pred_norm_test_path=tmp_path / "confusion_matrix_pred_norm_test.png",
        confusion_pred_norm_val_path=tmp_path / "confusion_matrix_pred_norm_val.png",
        roc_curve_train_path=tmp_path / "roc_curve_train.png",
        roc_curve_test_path=tmp_path / "roc_curve_test.png",
        roc_curve_val_path=tmp_path / "roc_curve_val.png",
        precision_recall_train_path=tmp_path / "precision_recall_train.png",
        precision_recall_test_path=tmp_path / "precision_recall_test.png",
        precision_recall_val_path=tmp_path / "precision_recall_val.png",
        typical_errors_train_path=tmp_path / "typical_errors_train.png",
        typical_errors_test_path=tmp_path / "typical_errors_test.png",
        typical_errors_val_path=tmp_path / "typical_errors_val.png",
        per_class_train_path=tmp_path / "per_class_metrics_train.json",
        per_class_test_path=tmp_path / "per_class_metrics_test.json",
        per_class_val_path=tmp_path / "per_class_metrics_val.json",
    )

    assert set(tuned["params"]) >= {
        "n_hidden",
        "hidden_dim",
        "dropout",
        "lr",
        "weight_decay",
        "batch_size",
        "in_features",
        "n_classes",
    }
    assert tuned["params"]["in_features"] == 49152
    assert tuned["params"]["n_classes"] == 7
    assert tuned["params"]["lr"] == LEARNING_RATE
    assert tuned["params"]["weight_decay"] == WEIGHT_DECAY
    assert 0.0 <= float(tuned["val_inv_weight_f1"]) <= 1.0
    stored = optuna.load_study(
        study_name="derma_cnn",
        storage="sqlite:///" + storage_path.resolve().as_posix(),
    )
    assert len(stored.trials) == 1
    assert stored.best_value == pytest.approx(float(tuned["val_inv_weight_f1"]))
    assert "trials" not in resumed
    assert float(resumed["val_inv_weight_f1"]) == pytest.approx(float(tuned["val_inv_weight_f1"]))
    saved_params = json.loads(params_path.read_text(encoding="utf-8"))
    assert set(saved_params) == {
        "params",
        "val_inv_weight_f1",
        "n_trials",
        "epochs",
        "n_splits",
    }
    for path in (plot_path, accuracy_path, f1_path):
        assert path.read_bytes().startswith(b"\x89PNG")
    for path in (history_path, importances_path, parallel_path, slice_path):
        html = path.read_text(encoding="utf-8").lower()
        assert "<html" in html
        assert "plotly" in html
    for name in ("train", "test", "val"):
        metrics = written[name]
        assert metrics["n_train"] == len(split["train_idx"])
        assert metrics["n_val"] == len(split["val_idx"])
        assert metrics["n_test"] == len(split["test_idx"])
        bounded = (
            "accuracy_macro",
            "accuracy_micro",
            "roc_auc_macro",
            "roc_auc_micro",
            "f1_macro",
            "f1_micro",
            "precision_macro",
            "precision_micro",
            "recall_macro",
            "recall_micro",
            "balanced_accuracy",
            "average_precision_macro",
            "average_precision_micro",
            "true_negative_rate_macro",
            "true_negative_rate_micro",
        )
        for key in bounded:
            assert metrics[key] is not None
            assert 0.0 <= float(metrics[key]) <= 1.0
        assert metrics["recall_macro"] == pytest.approx(metrics["accuracy_macro"])
        assert metrics["balanced_accuracy"] == pytest.approx(metrics["accuracy_macro"])
        assert metrics["recall_micro"] == pytest.approx(metrics["accuracy_micro"])
        assert metrics["precision_micro"] == pytest.approx(metrics["accuracy_micro"])
        assert metrics["f1_micro"] == pytest.approx(metrics["accuracy_micro"])
        assert -1.0 <= float(metrics["matthews_corrcoef"]) <= 1.0
        assert float(metrics["log_loss"]) >= 0.0
    for stem in (
        "confusion_matrix_train.png",
        "confusion_matrix_test.png",
        "confusion_matrix_pred_norm_train.png",
        "confusion_matrix_pred_norm_test.png",
        "roc_curve_train.png",
        "roc_curve_test.png",
        "precision_recall_train.png",
        "precision_recall_test.png",
        "typical_errors_train.png",
        "typical_errors_test.png",
        "confusion_matrix_val.png",
        "confusion_matrix_pred_norm_val.png",
        "roc_curve_val.png",
        "precision_recall_val.png",
        "typical_errors_val.png",
    ):
        assert (tmp_path / stem).read_bytes().startswith(b"\x89PNG")
    saved = json.loads((tmp_path / "evaluation_test.json").read_text(encoding="utf-8"))
    assert set(saved) == {
        "accuracy_macro",
        "accuracy_micro",
        "roc_auc_macro",
        "roc_auc_micro",
        "f1_macro",
        "f1_micro",
        "precision_macro",
        "precision_micro",
        "recall_macro",
        "recall_micro",
        "balanced_accuracy",
        "matthews_corrcoef",
        "log_loss",
        "average_precision_macro",
        "average_precision_micro",
        "true_negative_rate_macro",
        "true_negative_rate_micro",
        "n_train",
        "n_val",
        "n_test",
    }
    contract = ModelingContract.load(MODELING_CONTRACT_PATH)
    label_names = next(
        column.categories for column in contract.columns if column.name == "label_name"
    )
    assert label_names is not None
    for split_name in ("train", "test", "val"):
        rows = json.loads(
            (tmp_path / f"per_class_metrics_{split_name}.json").read_text(encoding="utf-8")
        )
        assert [row["label_name"] for row in rows] == list(label_names)
        for row in rows:
            assert set(row) == {"label_name", "precision", "recall", "f1"}
            for key in ("precision", "recall", "f1"):
                assert 0.0 <= float(row[key]) <= 1.0
        metrics = written[split_name]
        assert float(np.mean([row["precision"] for row in rows])) == pytest.approx(
            metrics["precision_macro"]
        )
        assert float(np.mean([row["recall"] for row in rows])) == pytest.approx(
            metrics["recall_macro"]
        )
        assert float(np.mean([row["f1"] for row in rows])) == pytest.approx(metrics["f1_macro"])


def test_zenodo_source_and_local_dvc():
    source = (ROOT / "src" / "derma_mnist" / "01_get_data.py").read_text(encoding="utf-8")
    script = (ROOT / "scripts" / "pull_dermamnist.py").read_text(encoding="utf-8")
    config = (ROOT / ".dvc" / "config").read_text(encoding="utf-8")
    assert "zenodo.org" in source
    assert "images.sql" not in source
    assert "--sql" not in source
    assert "01_get_data.py" in script
    assert "zenodo.org" in script
    assert "images.sql" not in script
    assert "CIFAR10" not in source
    assert "psycopg" not in source
    assert "sqlite3" not in source
    assert "demo" in config
    assert "s3://" not in config


def test_benchmark_flip_grids(tmp_path: Path):
    images = np.zeros((4, 128, 128, 3), dtype=np.uint8)
    images[0] = 255
    labels = np.array([1, 2, 3, 4], dtype=np.int64)
    model = CNN(n_hidden=1, hidden_dim=8, dropout=0.0, in_features=49152, n_classes=7)
    with torch.no_grad():
        model.logits.weight.zero_()
        model.logits.bias.zero_()
        model.logits.bias[0] = 10.0
    model_path = tmp_path / "derma_cnn.pt"
    model.save(
        model_path,
        ["pixels"],
        {
            "n_hidden": 1,
            "hidden_dim": 8,
            "dropout": 0.0,
            "in_features": 49152,
            "n_classes": 7,
            "lr": 1e-3,
            "weight_decay": 0.0,
            "batch_size": 4,
        },
    )
    benchmark = tmp_path / "dermamnist"
    benchmark.mkdir()
    np.savez(
        benchmark / "brightness.npz",
        train_images=images,
        train_labels=labels,
        test_images=images,
        test_labels=labels,
    )
    train_png = tmp_path / "typical_errors_train.png"
    test_png = tmp_path / "typical_errors_test.png"
    flips_report = tmp_path / "benchmark" / "flips_report.json"
    written = _stage("07_benchmark.py")["run"](
        model_path, benchmark, train_png, test_png, flips_report
    )
    assert written == {"train": 4, "test": 4}
    for path in (train_png, test_png):
        grid = plt.imread(path)
        assert grid.ndim == 3
        assert float(grid.std()) > 0.01
    names = next(
        column.categories
        for column in ModelingContract.load(MODELING_CONTRACT_PATH).columns
        if column.name == "label_name"
    )
    assert names is not None
    payload = json.loads(flips_report.read_text(encoding="utf-8"))
    assert set(payload) == {"train", "test"}
    for split_name in ("train", "test"):
        rows = payload[split_name]
        assert [row["label_name"] for row in rows] == list(names)
        assert sum(row["flips"] for row in rows) == 4
        for index, row in enumerate(rows):
            assert set(row) == {"label_name", "flips", "class_size", "flip_percent"}
            if index in {1, 2, 3, 4}:
                assert row["flips"] == 1
                assert row["class_size"] == 1
                assert row["flip_percent"] == 100.0
            else:
                assert row["flips"] == 0
                assert row["class_size"] == 0
                assert row["flip_percent"] == 0.0

    test_only = tmp_path / "test_only"
    test_only.mkdir()
    np.savez(test_only / "contrast.npz", test_images=images, test_labels=labels)
    empty_train = tmp_path / "empty_train.png"
    only_test = tmp_path / "only_test.png"
    empty_report = tmp_path / "benchmark" / "flips_empty.json"
    written = _stage("07_benchmark.py")["run"](
        model_path, test_only, empty_train, only_test, empty_report
    )
    assert written == {"train": 0, "test": 4}
    empty_payload = json.loads(empty_report.read_text(encoding="utf-8"))
    assert sum(row["class_size"] for row in empty_payload["train"]) == 0
    assert sum(row["flips"] for row in empty_payload["test"]) == 4
    assert empty_train.read_bytes().startswith(b"\x89PNG")
    assert float(plt.imread(only_test).std()) > 0.01


def test_generating_benchmark_writes_corruption_npz(tmp_path: Path):
    from generator import NAMES
    from generator.benchmark import write

    images = np.zeros((5, 128, 128, 3), dtype=np.uint8)
    images[0] = 255
    labels = np.arange(1, 6, dtype=np.int64)
    source = tmp_path / "clean.npz"
    np.savez(
        source,
        train_images=images,
        train_labels=labels,
        val_images=images,
        val_labels=labels,
        test_images=images,
        test_labels=labels,
    )
    out = tmp_path / "dermamnist"
    written = write(source, out, severities=(1,), seed=0)
    assert [path.stem for path in written] == list(NAMES)
    with np.load(out / "brightness_down.npz") as blob:
        assert blob["test_images"].shape == (5, 128, 128, 3)
        assert blob["test_images"].dtype == np.uint8
        assert set(blob.files) == {"test_images", "test_labels"}
        assert np.array_equal(blob["test_labels"], labels)
        assert int(blob["test_images"][0].mean()) < 255
    for name in NAMES:
        grid_path = out / f"{name}.png"
        assert grid_path.read_bytes().startswith(b"\x89PNG")
        grid = plt.imread(grid_path)
        assert grid.ndim == 3
        assert grid.shape[1] > grid.shape[0]
        assert float(grid.std()) > 0.01
    script = (ROOT / "scripts" / "generating_benchmark.py").read_text(encoding="utf-8")
    assert "generating_benchmark" in script
    assert 'sides=("test",)' in script
    assert "11471504" not in script
    assert not (ROOT / "scripts" / "pull_benchmark.py").is_file()


def test_grad_cam_panels(tmp_path: Path):
    contract = ModelingContract.load(MODELING_CONTRACT_PATH)
    names = next(column.categories for column in contract.columns if column.name == "label_name")
    assert names is not None
    labels = np.array([0, 1, 1, 1, 1, 1], dtype=np.int64)
    pixels = np.zeros((len(labels), 3, 128, 128), dtype=np.float32)
    pixels[:2] = -1.0
    pixels[2:] = 1.0
    frame = pd.DataFrame(
        {
            "image_id": np.arange(1, len(labels) + 1),
            "label": labels,
            "label_name": [names[int(label)] for label in labels],
            "derma_split": ["test"] * len(labels),
            "derma_split_official": ["test"] * len(labels),
            "lesion_id": np.arange(1, len(labels) + 1),
            "pixel_mean": pixels.mean(axis=(1, 2, 3)),
        }
    )
    data_path = tmp_path / "images.parquet"
    pixels_path = tmp_path / "pixels.npy"
    frame.to_parquet(data_path, index=False)
    np.save(pixels_path, pixels)
    split_path = tmp_path / "split.json"
    split_path.write_text(
        json.dumps({"train_idx": [0], "test_idx": list(range(len(labels)))}),
        encoding="utf-8",
    )
    model = CNN(n_hidden=1, hidden_dim=4, dropout=0.0, in_features=49152, n_classes=7)
    with torch.no_grad():
        model.hidden[0].weight.fill_(0.01)
        model.hidden[0].bias.zero_()
        model.logits.weight.zero_()
        model.logits.bias.zero_()
        model.logits.bias[0] = 0.1
        model.logits.weight[1].fill_(1.0)
    model_path = tmp_path / "derma_cnn.pt"
    model.save(
        model_path,
        ["pixels"],
        {
            "n_hidden": 1,
            "hidden_dim": 4,
            "dropout": 0.0,
            "in_features": 49152,
            "n_classes": 7,
            "lr": 1e-3,
            "weight_decay": 0.0,
            "batch_size": 4,
        },
    )
    paths = {
        name: tmp_path / f"grad_cam_{name}.png" for name in ("correct", "incorrect")
    }
    written = _stage("06_eval_grad_cam.py")["run"](
        data_path,
        pixels_path,
        split_path,
        model_path,
        paths["correct"],
        paths["incorrect"],
    )
    assert set(written) == set(paths)
    correct = plt.imread(paths["correct"])
    incorrect = plt.imread(paths["incorrect"])
    for grid in (correct, incorrect):
        assert grid.ndim == 3
        assert float(grid.std()) > 0.01
    assert correct.shape[0] > incorrect.shape[0]


def test_grad_cam_resnet_heatmap_is_spatial(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(model_lib, "resnet18", lambda **_kwargs: resnet18(weights=None))
    contract = ModelingContract.load(MODELING_CONTRACT_PATH)
    names = next(column.categories for column in contract.columns if column.name == "label_name")
    assert names is not None
    side = 128
    yy, xx = np.ogrid[:side, :side]
    pixels = np.zeros((6, 3, side, side), dtype=np.float32)
    for row in range(len(pixels)):
        center_y = 6 + 3 * (row % 3)
        center_x = 8 + 4 * (row % 2)
        disk = (yy - center_y) ** 2 + (xx - center_x) ** 2 < 36
        pixels[row, :, disk] = 1.0
        pixels[row, :, side // 2 :, side // 2 :] = -0.4
    model = ResNet18(n_hidden=1, hidden_dim=4, dropout=0.0, in_features=49152, n_classes=7)
    model.eval()
    with torch.no_grad():
        predicted = model(torch.from_numpy(pixels)).argmax(dim=1).numpy()
    labels = predicted.astype(np.int64, copy=True)
    labels[1:] = (predicted[1:] + 1) % 7
    frame = pd.DataFrame(
        {
            "image_id": np.arange(1, len(labels) + 1),
            "label": labels,
            "label_name": [names[int(label)] for label in labels],
            "derma_split": ["test"] * len(labels),
            "derma_split_official": ["test"] * len(labels),
            "lesion_id": np.arange(1, len(labels) + 1),
            "pixel_mean": pixels.mean(axis=(1, 2, 3)),
        }
    )
    data_path = tmp_path / "images.parquet"
    pixels_path = tmp_path / "pixels.npy"
    frame.to_parquet(data_path, index=False)
    np.save(pixels_path, pixels)
    split_path = tmp_path / "split.json"
    split_path.write_text(
        json.dumps({"train_idx": [0], "test_idx": list(range(len(labels)))}),
        encoding="utf-8",
    )
    model_path = tmp_path / "derma_cnn.pt"
    model.save(
        model_path,
        ["pixels"],
        {
            "n_hidden": 1,
            "hidden_dim": 4,
            "dropout": 0.0,
            "in_features": 49152,
            "n_classes": 7,
            "lr": 1e-3,
            "weight_decay": 0.0,
            "batch_size": 4,
        },
    )
    stage = _stage("06_eval_grad_cam.py")
    recorded: list[np.ndarray] = []
    run = stage["run"]
    stage_globals = run.__globals__
    grad_cam_cls = stage_globals["GradCAM"]

    class RecordingGradCAM(grad_cam_cls):
        def __call__(self, input_tensor, targets=None, aug_smooth=False, eigen_smooth=False):
            heatmaps = super().__call__(
                input_tensor=input_tensor,
                targets=targets,
                aug_smooth=aug_smooth,
                eigen_smooth=eigen_smooth,
            )
            recorded.append(np.asarray(heatmaps[0]))
            return heatmaps

    stage_globals["GradCAM"] = RecordingGradCAM
    paths = {name: tmp_path / f"grad_cam_{name}.png" for name in ("correct", "incorrect")}
    try:
        written = run(
            data_path,
            pixels_path,
            split_path,
            model_path,
            paths["correct"],
            paths["incorrect"],
        )
    finally:
        stage_globals["GradCAM"] = grad_cam_cls
    assert set(written) == set(paths)
    assert recorded
    assert all(float(heatmap.std()) > 0.02 for heatmap in recorded)
    assert all(float(heatmap.max()) > 0.5 for heatmap in recorded)


def _tiny_hparams() -> dict[str, float | int]:
    return {
        "n_hidden": 1,
        "hidden_dim": 4,
        "dropout": 0.0,
        "lr": 0.05,
        "weight_decay": 0.0,
        "batch_size": 4,
        "in_features": 192,
        "n_classes": 2,
    }


def _clone_weights(module: CNN) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}


def _tiny_loaders() -> tuple[CNN, DataLoader, DataLoader]:
    model = CNN.from_hparams(_tiny_hparams())
    features = np.random.default_rng(0).standard_normal((8, 3, 8, 8)).astype(np.float32)
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    train_loader, eval_loader = model.data_loaders(
        features,
        labels,
        features,
        labels,
        batch_size=4,
        seed=0,
    )
    return model, train_loader, eval_loader


def _same_weights(model: CNN, snapshot: dict[str, torch.Tensor]) -> bool:
    current = _clone_weights(model)
    return current.keys() == snapshot.keys() and all(
        torch.equal(current[key], snapshot[key]) for key in current
    )


def test_loss_monitor_restores_the_best_epoch(monkeypatch: pytest.MonkeyPatch):
    model, train_loader, eval_loader = _tiny_loaders()
    planned = [0.5, 0.2, 0.9, 0.9]
    snapshots: list[dict[str, torch.Tensor]] = []
    real = model_lib._classify

    def fake(net, loader, criterion, device):
        scores = real(net, loader, criterion, device)
        if loader is eval_loader:
            scores["loss"] = planned[len(snapshots)]
            snapshots.append(_clone_weights(net))
        return scores

    monkeypatch.setattr(model_lib, "_classify", fake)
    history = model.fit_from_dataset(
        train_loader,
        eval_loader,
        _tiny_hparams(),
        epochs=4,
        seed=0,
        record_scores=True,
        patience=1,
        monitor="loss",
    )
    assert history["eval"] == [0.5, 0.2, 0.9]
    assert len(history["accuracy_micro_eval"]) == 3
    assert not torch.equal(snapshots[0]["logits.bias"], snapshots[1]["logits.bias"])
    assert _same_weights(model, snapshots[1])


def test_loss_monitor_keeps_best_weights_when_the_budget_is_used(monkeypatch: pytest.MonkeyPatch):
    model, train_loader, eval_loader = _tiny_loaders()
    planned = [0.5, 0.2, 0.9]
    snapshots: list[dict[str, torch.Tensor]] = []
    real = model_lib._classify

    def fake(net, loader, criterion, device):
        scores = real(net, loader, criterion, device)
        if loader is eval_loader:
            scores["loss"] = planned[len(snapshots)]
            snapshots.append(_clone_weights(net))
        return scores

    monkeypatch.setattr(model_lib, "_classify", fake)
    history = model.fit_from_dataset(
        train_loader,
        eval_loader,
        _tiny_hparams(),
        epochs=3,
        seed=0,
        record_scores=True,
        patience=5,
        monitor="loss",
    )
    assert len(history["train"]) == 3
    assert _same_weights(model, snapshots[1])


def test_stopping_follows_the_training_loss(monkeypatch: pytest.MonkeyPatch):
    model, train_loader, eval_loader = _tiny_loaders()
    with pytest.raises(ValueError, match="monitor must be loss"):
        model.fit_from_dataset(
            train_loader,
            eval_loader,
            _tiny_hparams(),
            epochs=1,
            seed=0,
            monitor="accuracy_micro",
        )
    planned_loss = [0.9, 0.2, 0.8, 0.8]
    planned_accuracy = [0.1, 0.2, 0.9, 0.9]
    snapshots: list[dict[str, torch.Tensor]] = []
    real = model_lib._classify

    def fake(net, loader, criterion, device):
        scores = real(net, loader, criterion, device)
        if loader is eval_loader:
            index = len(snapshots)
            scores["loss"] = planned_loss[index]
            scores["accuracy_micro"] = planned_accuracy[index]
            snapshots.append(_clone_weights(net))
        return scores

    monkeypatch.setattr(model_lib, "_classify", fake)
    history = model.fit_from_dataset(
        train_loader,
        eval_loader,
        _tiny_hparams(),
        epochs=4,
        seed=0,
        record_scores=True,
        patience=1,
        monitor="loss",
    )
    assert history["eval"] == [0.9, 0.2, 0.8]
    assert history["accuracy_micro_eval"] == [0.1, 0.2, 0.9]
    assert _same_weights(model, snapshots[1])


def test_without_patience_the_epoch_budget_runs_in_full():
    model, train_loader, eval_loader = _tiny_loaders()
    history = model.fit_from_dataset(
        train_loader,
        eval_loader,
        _tiny_hparams(),
        epochs=3,
        seed=0,
    )
    assert len(history["train"]) == 3
    assert len(history["eval"]) == 3


class _StopTune(Exception):
    def __init__(self, objective: object) -> None:
        self.objective = objective


class _SuggestTrial:
    def __init__(self, *, prune: bool) -> None:
        self.number = 0
        self.prune = prune
        self.reported: list[tuple[float, int]] = []
        self.suggested: list[str] = []
        self.attrs: dict[str, float] = {}

    def suggest_int(self, name: str, low: int, high: int) -> int:
        del high
        self.suggested.append(name)
        return low

    def suggest_float(
        self,
        name: str,
        low: float,
        high: float,
        step: float | None = None,
        log: bool = False,
    ) -> float:
        del high, step, log
        self.suggested.append(name)
        return low

    def suggest_categorical(self, name: str, choices: list[int]) -> int:
        self.suggested.append(name)
        return choices[0]

    def report(self, value: float, step: int) -> None:
        self.reported.append((float(value), step))

    def should_prune(self) -> bool:
        return self.prune

    def set_user_attr(self, key: str, value: float) -> None:
        self.attrs[key] = value


def _tune_objective(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    raw_path, images_path = _write_raw(tmp_path, _sample(n_per_class=2))
    data_path = tmp_path / "images.parquet"
    pixels_path = tmp_path / "pixels.npy"
    _stage("02_engineer.py")["run"](raw_path, images_path, data_path, pixels_path)
    _stage("03_split.py")["run"](data_path, tmp_path / "split.json", test_size=0.5)

    def grab(self, func, *args, **kwargs):
        del self, args, kwargs
        raise _StopTune(func)

    monkeypatch.setattr(optuna.Study, "optimize", grab)
    with pytest.raises(_StopTune) as caught:
        _stage("04_tune.py")["run"](
            data_path,
            pixels_path,
            tmp_path / "split.json",
            tmp_path / "best_params.json",
            storage_path=tmp_path / "derma_cnn.db",
            history_path=tmp_path / "optimization_history.html",
            importances_path=tmp_path / "param_importances.html",
            parallel_path=tmp_path / "parallel_coordinate.html",
            slice_path=tmp_path / "parameter_slice.html",
            n_trials=1,
            epochs=4,
            patience=2,
            n_splits=2,
        )
    return caught.value.objective


def test_tune_fold_stops_on_loss(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    seen: dict[str, object] = {}

    def fake(
        self,
        train_loader,
        eval_loader,
        hparams,
        *,
        epochs,
        seed,
        record_scores=False,
        patience=None,
        monitor="loss",
        on_epoch=None,
    ):
        seen.update(
            epochs=epochs,
            patience=patience,
            monitor=monitor,
            record_scores=record_scores,
        )
        return {"train": [0.0], "eval": [0.0]}

    monkeypatch.setattr(CNN, "fit_from_dataset", fake)
    objective = _tune_objective(tmp_path, monkeypatch)
    trial = _SuggestTrial(prune=False)
    score = objective(trial)
    assert seen == {
        "epochs": 4,
        "patience": 2,
        "monitor": "loss",
        "record_scores": False,
    }
    assert 0.0 <= score <= 1.0
    assert trial.attrs["val_inv_weight_f1"] == score


def test_inv_weight_f1_uses_inverse_support():
    scored = model_lib.classification_scores(
        np.array([0, 0, 0, 1]),
        np.array([0, 0, 1, 1]),
    )
    assert scored["f1_macro"] == pytest.approx(11 / 15)
    assert scored["inv_weight_f1"] == pytest.approx(0.7)
    empty = model_lib.classification_scores(np.array([]), np.array([]))
    assert empty["inv_weight_f1"] == 0.0


def test_tune_prunes_on_running_inv_weight_f1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    calls = {"n": 0, "monitor": ""}

    def fake(
        self,
        train_loader,
        eval_loader,
        hparams,
        *,
        epochs,
        seed,
        record_scores=False,
        patience=None,
        monitor="loss",
        on_epoch=None,
    ):
        calls["n"] += 1
        calls["monitor"] = monitor
        return {"train": [0.0], "eval": [0.0]}

    monkeypatch.setattr(CNN, "fit_from_dataset", fake)
    objective = _tune_objective(tmp_path, monkeypatch)
    trial = _SuggestTrial(prune=True)
    with pytest.raises(TrialPruned):
        objective(trial)
    assert calls == {"n": 1, "monitor": "loss"}
    assert trial.reported[0][1] == 4
    assert 0.0 <= trial.reported[0][0] <= 1.0
    assert "val_inv_weight_f1" not in trial.attrs



def test_tune_prunes_inside_a_fold_on_epoch_inv_weight_f1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    calls = {"n": 0, "epochs": 0}
    seen: dict[str, object] = {}

    def fake(
        self,
        train_loader,
        eval_loader,
        hparams,
        *,
        epochs,
        seed,
        record_scores=False,
        patience=None,
        monitor="loss",
        on_epoch=None,
    ):
        calls["n"] += 1
        seen["hparams"] = dict(hparams)
        assert on_epoch is not None
        for epoch in range(epochs):
            calls["epochs"] += 1
            on_epoch(epoch, {"loss": 1.0, "inv_weight_f1": 0.25})
        return {"train": [0.0], "eval": [0.0]}

    monkeypatch.setattr(CNN, "fit_from_dataset", fake)
    objective = _tune_objective(tmp_path, monkeypatch)
    trial = _SuggestTrial(prune=True)
    with pytest.raises(TrialPruned):
        objective(trial)
    assert calls == {"n": 1, "epochs": 1}
    assert trial.reported == [(0.25, 0)]
    assert trial.suggested == ["batch_size"]
    hparams = seen["hparams"]
    assert isinstance(hparams, dict)
    assert {"n_hidden", "hidden_dim", "dropout"} <= set(hparams)


class _IdleNet:
    def data_loaders(self, *args: object, **kwargs: object) -> tuple[None, None]:
        del args, kwargs
        return (None, None)

    def fit_from_dataset(self, *args: object, **kwargs: object) -> dict[str, list[float]]:
        del args, kwargs
        return {"train": [0.0], "eval": [0.0]}

    def to(self, *args: object, **kwargs: object) -> _IdleNet:
        del args, kwargs
        return self

    def cpu(self) -> _IdleNet:
        return self

    def predict_proba(self, pixels: np.ndarray, batch_size: int) -> np.ndarray:
        del batch_size
        return np.full((len(pixels), 7), 1.0 / 7.0)


def test_tune_resume_matches_uninterrupted_suggestions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(ResNet18, "from_hparams", staticmethod(lambda hparams: _IdleNet()))
    raw_path, images_path = _write_raw(tmp_path, _sample())
    data_path = tmp_path / "images.parquet"
    pixels_path = tmp_path / "pixels.npy"
    split_path = tmp_path / "split.json"
    _stage("02_engineer.py")["run"](raw_path, images_path, data_path, pixels_path)
    _stage("03_split.py")["run"](data_path, split_path, test_size=0.5)

    def tune(storage: Path, n_trials: int) -> list[dict[str, float | int]]:
        _stage("04_tune.py")["run"](
            data_path,
            pixels_path,
            split_path,
            tmp_path / "best_params.json",
            storage_path=storage,
            history_path=tmp_path / "optimization_history.html",
            importances_path=tmp_path / "param_importances.html",
            parallel_path=tmp_path / "parallel_coordinate.html",
            slice_path=tmp_path / "parameter_slice.html",
            n_trials=n_trials,
            epochs=1,
            n_splits=2,
        )
        stored = optuna.load_study(
            study_name="derma_cnn",
            storage="sqlite:///" + storage.resolve().as_posix(),
        )
        assert "seed" not in stored.user_attrs
        return [dict(trial.params) for trial in stored.trials]

    expected = tune(tmp_path / "continuous.db", 14)
    for stop in (3, 12):
        storage = tmp_path / f"resume-{stop}.db"
        tune(storage, stop)
        assert tune(storage, 14) == expected


def test_train_monitors_test_loss(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    raw_path, images_path = _write_raw(tmp_path, _sample(n_per_class=2))
    data_path = tmp_path / "images.parquet"
    pixels_path = tmp_path / "pixels.npy"
    _stage("02_engineer.py")["run"](raw_path, images_path, data_path, pixels_path)
    _stage("03_split.py")["run"](data_path, tmp_path / "split.json", test_size=0.5)
    params = _tiny_hparams()
    params["in_features"] = 49152
    params["n_classes"] = 7
    params_path = tmp_path / "best_params.json"
    params_path.write_text(json.dumps({"params": params}), encoding="utf-8")
    seen: dict[str, object] = {}

    def fake(
        self,
        train_loader,
        eval_loader,
        hparams,
        *,
        epochs,
        seed,
        record_scores=False,
        patience=None,
        monitor="loss",
        on_epoch=None,
    ):
        seen.update(
            epochs=epochs,
            patience=patience,
            monitor=monitor,
            record_scores=record_scores,
        )
        history: dict[str, list[float]] = {"train": [1.0], "eval": [0.5]}
        for name in ("accuracy_macro", "accuracy_micro", "f1_macro", "f1_micro"):
            history[f"{name}_train"] = [0.0]
            history[f"{name}_eval"] = [0.0]
        return history

    monkeypatch.setattr(CNN, "fit_from_dataset", fake)
    _stage("05_train.py")["run"](
        data_path,
        pixels_path,
        tmp_path / "split.json",
        params_path,
        tmp_path / "derma_cnn.pt",
        epochs=4,
        patience=EARLY_STOPPING_PATIENCE,
        plot_path=tmp_path / "loss.png",
        accuracy_path=tmp_path / "accuracy.png",
        f1_path=tmp_path / "f1.png",
    )
    assert seen == {
        "epochs": 4,
        "patience": EARLY_STOPPING_PATIENCE,
        "monitor": "loss",
        "record_scores": True,
    }


def test_package_files_resolve_beside_the_module():
    assert DATA_CONTRACT_PATH.is_file()
    assert MODELING_CONTRACT_PATH.is_file()
    assert DATA_CONTRACT_PATH.parent == MODELING_CONTRACT_PATH.parent
    assert project_root() == ROOT


def test_data_contract_maps_label_name():
    raw = pd.DataFrame({"image_id": [1], "label": [3], "derma_split": ["train"]})
    frame = DataContract.load(DATA_CONTRACT_PATH).validate(
        DataContract.load(DATA_CONTRACT_PATH).apply(raw)
    )
    assert frame.loc[0, "label_name"] == "dermatofibroma"
    assert list(frame.columns) == ["image_id", "label", "derma_split", "label_name"]

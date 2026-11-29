"""Demo coverage: contract checks, normalized pixels, and a small Optuna search."""

from __future__ import annotations

import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pandera.errors
import pytest

import derma_mnist.model as model_lib
from derma_mnist.config import (
    DATA_CONTRACT_PATH,
    MODELING_CONTRACT_PATH,
    project_root,
)
from derma_mnist.data_contract import DataContract
from derma_mnist.model import MostFrequent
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


def test_holdout_roundtrip(tmp_path: Path):
    raw_path, images_path = _write_raw(tmp_path, _sample())
    data_path = tmp_path / "images.parquet"
    pixels_path = tmp_path / "pixels.npy"
    split_path = tmp_path / "split.json"
    model_path = tmp_path / "derma_most_frequent.joblib"
    _stage("02_engineer.py")["run"](raw_path, images_path, data_path, pixels_path)
    split = _stage("03_split.py")["run"](data_path, split_path, test_size=0.5)
    _stage("05_train.py")["run"](data_path, split_path, model_path)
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


def test_inv_weight_f1_uses_inverse_support():
    scored = model_lib.classification_scores(
        np.array([0, 0, 0, 1]),
        np.array([0, 0, 1, 1]),
    )
    assert scored["f1_macro"] == pytest.approx(11 / 15)
    assert scored["inv_weight_f1"] == pytest.approx(0.7)
    empty = model_lib.classification_scores(np.array([]), np.array([]))
    assert empty["inv_weight_f1"] == 0.0


def test_train_fits_the_train_majority_class(tmp_path: Path):
    images, labels, splits = _sample(n_per_class=4)
    extra = 3
    images = np.concatenate([images, np.zeros((extra, 128, 128, 3), dtype=np.uint8)])
    labels = np.concatenate([labels, np.full(extra, 5, dtype=np.int64)])
    splits = np.concatenate([splits, np.array(["train"] * extra)])
    raw_path, images_path = _write_raw(tmp_path, (images, labels, splits))
    data_path = tmp_path / "images.parquet"
    pixels_path = tmp_path / "pixels.npy"
    _stage("02_engineer.py")["run"](raw_path, images_path, data_path, pixels_path)
    split_path = tmp_path / "split.json"
    _stage("03_split.py")["run"](data_path, split_path)
    model_path = _stage("05_train.py")["run"](
        data_path, split_path, tmp_path / "derma_most_frequent.joblib"
    )
    bundle = MostFrequent.load(model_path)
    model = bundle["model"]
    assert bundle["columns"] == list(ModelingContract.load(MODELING_CONTRACT_PATH).features)
    assert bundle["hparams"] == {"strategy": "most_frequent", "n_classes": 7}
    assert model.majority == 5
    proba = model.predict_proba(np.zeros((3, 3, 128, 128), dtype=np.float32))
    assert proba.shape == (3, 7)
    assert np.array_equal(proba, np.tile(np.eye(7)[5], (3, 1)))
    assert model.predict(np.zeros((2, 1))).tolist() == [5, 5]


def test_most_frequent_keeps_columns_for_classes_absent_from_train():
    model = MostFrequent(7).fit(np.array([2, 2, 4]))
    proba = model.predict_proba(np.zeros((1, 1)))
    assert proba.tolist() == [[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]]
    with pytest.raises(ValueError):
        MostFrequent(7).fit(np.array([7]))
    with pytest.raises(ValueError):
        MostFrequent(7).fit(np.array([], dtype=np.int64))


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

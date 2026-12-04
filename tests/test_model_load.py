"""The saved checkpoint resolves locally, then from the DVC remote cache."""

from __future__ import annotations

import io
from pathlib import Path

import joblib
import numpy as np
import pytest

from derma_mnist import model as model_module
from derma_mnist.model import MostFrequent


def _checkpoint_bytes() -> bytes:
    buffer = io.BytesIO()
    model = MostFrequent(7).fit(np.array([5, 5, 1], dtype=np.int64))
    joblib.dump(
        {"classifier": model.classifier, "n_classes": model.n_classes, "columns": ["pixels"]},
        buffer,
    )
    return buffer.getvalue()


def _isolate_model_lookup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(model_module, "_session", None)
    monkeypatch.setattr(model_module, "LOCAL_MODEL", tmp_path / "absent.joblib")
    monkeypatch.setenv("DERMA_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("DERMA_MODEL", raising=False)
    monkeypatch.delenv("DERMA_REV", raising=False)
    monkeypatch.delenv("DERMA_REPO", raising=False)


def test_missing_named_model_stays_local(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def fail(repo: str, rev: str | None) -> str:
        raise AssertionError((repo, rev))

    monkeypatch.setattr(model_module, "_remote_md5", fail)
    with pytest.raises(FileNotFoundError, match="derma model not found"):
        MostFrequent.load(tmp_path / "missing.joblib")


def test_local_artifact_skips_the_remote(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    model_path = tmp_path / "derma_most_frequent.joblib"
    model_path.write_bytes(_checkpoint_bytes())
    monkeypatch.setattr(model_module, "_session", None)
    monkeypatch.delenv("DERMA_MODEL", raising=False)

    def fail(repo: str, rev: str | None) -> str:
        raise AssertionError((repo, rev))

    monkeypatch.setattr(model_module, "_remote_md5", fail)
    loaded = MostFrequent.load(model_path)
    assert loaded["columns"] == ["pixels"]
    assert isinstance(loaded["model"], MostFrequent)


def test_checkout_model_skips_the_remote(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    model_path = tmp_path / "derma_most_frequent.joblib"
    model_path.write_bytes(_checkpoint_bytes())
    monkeypatch.setattr(model_module, "_session", None)
    monkeypatch.setattr(model_module, "LOCAL_MODEL", model_path)
    monkeypatch.delenv("DERMA_MODEL", raising=False)

    def fail(repo: str, rev: str | None) -> str:
        raise AssertionError((repo, rev))

    monkeypatch.setattr(model_module, "_remote_md5", fail)
    loaded = MostFrequent.load()
    assert loaded["columns"] == ["pixels"]


def test_cache_miss_reads_with_dvc_api_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import dvc.api

    _isolate_model_lookup(monkeypatch, tmp_path)
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY", raising=False)
    payload = _checkpoint_bytes()
    calls = {"open": 0}

    def md5(repo: str, rev: str | None) -> str:
        assert repo == model_module._MODEL_REPO
        assert rev is None
        return "abc123"

    def fake_open(path: str, **kwargs: object) -> io.BytesIO:
        calls["open"] += 1
        assert path == model_module._MODEL_RELATIVE
        assert kwargs["repo"] == model_module._MODEL_REPO
        assert kwargs["remote"] == "demo"
        assert kwargs["mode"] == "rb"
        assert "rev" not in kwargs
        return io.BytesIO(payload)

    monkeypatch.setattr(model_module, "_remote_md5", md5)
    monkeypatch.setattr(dvc.api, "open", fake_open)
    loaded = MostFrequent.load()
    again = MostFrequent.load()
    assert loaded["columns"] == ["pixels"]
    assert again["columns"] == ["pixels"]
    assert calls["open"] == 1
    assert (tmp_path / "cache" / "abc123.joblib").is_file()


def test_cache_hit_skips_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _isolate_model_lookup(monkeypatch, tmp_path)
    cached = tmp_path / "cache" / "abc123.joblib"
    cached.parent.mkdir()
    cached.write_bytes(_checkpoint_bytes())
    monkeypatch.setattr(model_module, "_remote_md5", lambda repo, rev: "abc123")

    def fail(*args: object, **kwargs: object) -> bytes:
        raise AssertionError((args, kwargs))

    monkeypatch.setattr(model_module, "_read_remote_model", fail)
    loaded = MostFrequent.load()
    assert isinstance(loaded["model"], MostFrequent)


def test_s3_cache_miss_requires_aws_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _isolate_model_lookup(monkeypatch, tmp_path)
    monkeypatch.setattr(model_module, "_remote_md5", lambda repo, rev: "abc123")
    monkeypatch.setattr(model_module, "_remote_url", lambda name: "s3://bucket/prefix")
    monkeypatch.setattr(model_module, "load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY", raising=False)

    def fail(*args: object, **kwargs: object) -> bytes:
        raise AssertionError((args, kwargs))

    monkeypatch.setattr(model_module, "_read_remote_model", fail)
    with pytest.raises(RuntimeError, match="AWS_ACCESS_KEY_ID"):
        MostFrequent.load()

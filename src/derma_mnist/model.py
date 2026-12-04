"""DermaMNIST majority-class model, its scores, and the DVC checkpoint.

``MostFrequent`` wraps ``sklearn.dummy.DummyClassifier(strategy="most_frequent")``.
It is fit on the train labels alone and ignores the pixels: every row is
predicted as the train majority class, the argmax of the train class prior,
with probability 1 on that class. Probability columns follow the label index
for every class the model contract names, including classes absent from train.

``MostFrequent.load`` uses a local checkpoint when one is already on disk.
Otherwise the latest fit is read from the DVC remote in ``.dvc/config`` with
``dvc.api.open`` and cached by md5. An ``s3://`` remote needs
``AWS_ACCESS_KEY_ID`` and ``AWS_SECRET_ACCESS_KEY``.
"""

from __future__ import annotations

import os
from pathlib import Path

import joblib
import numpy as np
from dotenv import load_dotenv
from sklearn.dummy import DummyClassifier

from derma_mnist.config import ROOT

_MODEL_REPO = "https://github.com/Sidel-Meril/derma-mnist-shortcuts-xyzh.git"
_MODEL_REMOTE = "demo"
_MODEL_RELATIVE = "models/checkpoints/derma_most_frequent.joblib"
LOCAL_MODEL = ROOT / "models" / "checkpoints" / "derma_most_frequent.joblib"
_session: tuple[str, str | None, Path] | None = None

STRATEGY = "most_frequent"


def _per_class_f1(confusion: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-class F1 and labeled-row counts. A zero denominator is 0."""
    true_positive = np.diag(confusion).astype(np.float64)
    support = confusion.sum(axis=1).astype(np.float64)
    predicted = confusion.sum(axis=0).astype(np.float64)
    precision = np.divide(
        true_positive, predicted, out=np.zeros_like(true_positive), where=predicted > 0
    )
    recall = np.divide(true_positive, support, out=np.zeros_like(true_positive), where=support > 0)
    denom = precision + recall
    score = np.divide(
        2.0 * precision * recall, denom, out=np.zeros_like(true_positive), where=denom > 0
    )
    return score, support


def _macro_f1(confusion: np.ndarray) -> float:
    """Unweighted mean F1 over classes that appear in the labels."""
    score, support = _per_class_f1(confusion)
    present = support > 0
    if not np.any(present):
        return 0.0
    return float(score[present].mean())


def _inv_weight_f1(confusion: np.ndarray) -> float:
    """Mean F1 weighted by the inverse labeled-row count of each present class."""
    score, support = _per_class_f1(confusion)
    present = support > 0
    if not np.any(present):
        return 0.0
    weights = 1.0 / support[present]
    return float(np.dot(weights, score[present]) / weights.sum())


def _macro_accuracy(confusion: np.ndarray) -> float:
    """Unweighted mean of per-class recall over classes present in the labels."""
    true_positive = np.diag(confusion).astype(np.float64)
    support = confusion.sum(axis=1).astype(np.float64)
    present = support > 0
    if not np.any(present):
        return 0.0
    recall = np.divide(true_positive, support, out=np.zeros_like(true_positive), where=present)
    return float(recall[present].mean())


def _micro_accuracy(confusion: np.ndarray) -> float:
    """Fraction of matching labels."""
    total = float(confusion.sum())
    if total == 0.0:
        return 0.0
    return float(np.diag(confusion).sum() / total)


def _micro_f1(confusion: np.ndarray) -> float:
    """F1 from pooled true positives, false positives, and false negatives."""
    true_positive = float(np.diag(confusion).sum())
    predicted = float(confusion.sum(axis=0).sum())
    support = float(confusion.sum(axis=1).sum())
    if predicted == 0.0 or support == 0.0:
        return 0.0
    precision = true_positive / predicted
    recall = true_positive / support
    denom = precision + recall
    if denom == 0.0:
        return 0.0
    return float(2.0 * precision * recall / denom)


def _counts(confusion: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    true_positive = np.diag(confusion).astype(np.float64)
    support = confusion.sum(axis=1).astype(np.float64)
    predicted = confusion.sum(axis=0).astype(np.float64)
    return true_positive, support, predicted


def _macro_precision(confusion: np.ndarray) -> float:
    """Unweighted mean precision over classes present in the labels."""
    true_positive, support, predicted = _counts(confusion)
    precision = np.divide(
        true_positive, predicted, out=np.zeros_like(true_positive), where=predicted > 0
    )
    present = support > 0
    if not np.any(present):
        return 0.0
    return float(precision[present].mean())


def _micro_precision(confusion: np.ndarray) -> float:
    """Precision from pooled true positives and predicted rows."""
    true_positive, _, predicted = _counts(confusion)
    total = float(predicted.sum())
    if total == 0.0:
        return 0.0
    return float(true_positive.sum() / total)


def _micro_recall(confusion: np.ndarray) -> float:
    """Recall from pooled true positives and labeled rows."""
    true_positive, support, _ = _counts(confusion)
    total = float(support.sum())
    if total == 0.0:
        return 0.0
    return float(true_positive.sum() / total)


def _matthews(confusion: np.ndarray) -> float:
    """Multiclass Matthews correlation. A zero denominator is 0."""
    _, support, predicted = _counts(confusion)
    n_samples = float(predicted.sum())
    n_correct = float(np.trace(confusion))
    cov_ytyp = n_correct * n_samples - float(np.dot(support, predicted))
    cov_ypyp = n_samples**2 - float(np.dot(predicted, predicted))
    cov_ytyt = n_samples**2 - float(np.dot(support, support))
    denom = cov_ypyp * cov_ytyt
    if denom == 0.0:
        return 0.0
    return float(cov_ytyp / np.sqrt(denom))


def _true_negative_rate(confusion: np.ndarray) -> tuple[float | None, float | None]:
    """Macro and micro true-negative rate over present classes that have a negative."""
    true_positive, support, predicted = _counts(confusion)
    total = float(predicted.sum())
    if total == 0.0:
        return None, None
    negatives = total - support
    true_negative = negatives - (predicted - true_positive)
    present = support > 0
    defined = present & (negatives > 0)
    if np.any(defined):
        rate = np.divide(
            true_negative, negatives, out=np.zeros_like(true_negative), where=defined
        )
        macro: float | None = float(rate[defined].mean())
    else:
        macro = None
    if not np.any(present):
        return macro, None
    negative_total = float(negatives[present].sum())
    if negative_total == 0.0:
        return macro, None
    return macro, float(true_negative[present].sum() / negative_total)


def classification_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | None]:
    """Label scores for one split. Macro averages use classes present in the labels."""
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    if y_true.size == 0:
        return _scores(np.zeros((0, 0), dtype=np.int64))
    n_classes = int(max(int(y_true.max()), int(y_pred.max()))) + 1
    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(confusion, (y_true, y_pred), 1)
    return _scores(confusion)


def _scores(confusion: np.ndarray) -> dict[str, float | None]:
    recall_macro = _macro_accuracy(confusion)
    true_negative_macro, true_negative_micro = _true_negative_rate(confusion)
    return {
        "accuracy_macro": recall_macro,
        "accuracy_micro": _micro_accuracy(confusion),
        "f1_macro": _macro_f1(confusion),
        "f1_micro": _micro_f1(confusion),
        "inv_weight_f1": _inv_weight_f1(confusion),
        "precision_macro": _macro_precision(confusion),
        "precision_micro": _micro_precision(confusion),
        "recall_macro": recall_macro,
        "recall_micro": _micro_recall(confusion),
        "balanced_accuracy": recall_macro,
        "matthews_corrcoef": _matthews(confusion),
        "true_negative_rate_macro": true_negative_macro,
        "true_negative_rate_micro": true_negative_micro,
    }


class MostFrequent:
    """Majority-class baseline: ``DummyClassifier(strategy="most_frequent")``."""

    def __init__(self, n_classes: int) -> None:
        if n_classes < 1:
            raise ValueError("n_classes must be at least 1")
        self.n_classes = int(n_classes)
        self.classifier = DummyClassifier(strategy=STRATEGY)

    def fit(self, labels: np.ndarray) -> MostFrequent:
        """Fit on train labels. Inputs are ignored, so none are passed."""
        targets = np.asarray(labels, dtype=np.int64).reshape(-1)
        if targets.size == 0:
            raise ValueError("train labels must be non-empty")
        if int(targets.min()) < 0 or int(targets.max()) >= self.n_classes:
            raise ValueError(f"labels must be in 0..{self.n_classes - 1}")
        self.classifier.fit(np.zeros((targets.size, 1)), targets)
        return self

    @property
    def majority(self) -> int:
        """The predicted class."""
        return int(self.classifier.classes_[int(np.argmax(self.classifier.class_prior_))])

    def predict_proba(self, pixels: np.ndarray) -> np.ndarray:
        """Class probabilities, one row per input row. Column order is the label index."""
        n_rows = len(pixels)
        proba = np.zeros((n_rows, self.n_classes), dtype=np.float64)
        if n_rows:
            classes = self.classifier.classes_.astype(np.int64)
            proba[:, classes] = self.classifier.predict_proba(np.zeros((n_rows, 1)))
        return proba

    def predict(self, pixels: np.ndarray) -> np.ndarray:
        return self.predict_proba(pixels).argmax(axis=1).astype(np.int64)

    def save(self, path: Path, columns: list[str]) -> None:
        """Write a joblib checkpoint. Keys are ``classifier``, ``n_classes``, ``columns``."""
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "classifier": self.classifier,
                "n_classes": self.n_classes,
                "columns": list(columns),
            },
            path,
        )

    @classmethod
    def load(cls, path: Path | str | None = None) -> dict[str, object]:
        """Local checkpoint, else the DVC remote.

        Keys are ``model``, ``columns``, and ``hparams``.
        """
        blob = joblib.load(ensure_model_file(path))
        if not isinstance(blob, dict) or not {"classifier", "n_classes", "columns"} <= set(blob):
            raise TypeError(
                "derma model must be a joblib dict with classifier, n_classes, and columns, "
                f"got {type(blob).__name__}"
            )
        classifier = blob["classifier"]
        if not isinstance(classifier, DummyClassifier) or classifier.strategy != STRATEGY:
            raise TypeError(f"derma model checkpoint is not a {STRATEGY} DummyClassifier")
        model = cls(int(blob["n_classes"]))
        model.classifier = classifier
        hparams = {"strategy": STRATEGY, "n_classes": model.n_classes}
        return {"model": model, "columns": list(blob["columns"]), "hparams": hparams}


def _env(name: str) -> str:
    return os.getenv(f"DERMA_{name}", "").strip()


def _cache_dir() -> Path:
    override = _env("CACHE")
    if override:
        return Path(override)
    local = os.getenv("LOCALAPPDATA", "").strip()
    if local:
        return Path(local) / "derma-mnist-model"
    xdg = os.getenv("XDG_CACHE_HOME", "").strip()
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "derma-mnist-model"


def _repo_and_rev() -> tuple[str, str | None]:
    repo = _env("REPO") or _MODEL_REPO
    rev = _env("REV") or None
    return repo, rev


def _checksum(info: dict[str, object]) -> str:
    sources: list[dict[str, object]] = [info]
    nested = info.get("dvc_info")
    if isinstance(nested, dict):
        sources.append(nested)
    for source in sources:
        raw = source.get("md5")
        if not isinstance(raw, str) or not raw.strip():
            raw = source.get("checksum")
        if isinstance(raw, str) and raw.strip():
            text = raw.strip()
            if text.startswith("md5:"):
                text = text[4:]
            return text.split(".", 1)[0]
    raise RuntimeError("DVC model info has no md5 checksum")


def _clone_error(repo: str) -> RuntimeError:
    return RuntimeError(
        f"could not clone {repo}. Authenticate to GitHub so this process can read it "
        "(gh auth login, or a credential helper for https://github.com)."
    )


def _remote_url(name: str) -> str:
    """URL of one remote in ``.dvc/config``. A local demo path is not ``s3://``."""
    config = (ROOT / ".dvc" / "config").read_text(encoding="utf-8")
    headers = {f"['remote \"{name}\"']", f'[remote "{name}"]'}
    in_section = False
    for line in config.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_section = stripped in headers
            continue
        if not in_section:
            continue
        key, sep, raw = stripped.partition("=")
        if sep and key.strip() == "url":
            value = raw.strip().strip('"').strip("'")
            if value:
                return value
    raise RuntimeError(f"DVC remote {name} has no url in .dvc/config")


def _remote_md5(repo: str, rev: str | None) -> str:
    from dvc.api import DVCFileSystem
    from dvc.scm import CloneError

    os.environ.setdefault("GIT_TERMINAL_PROMPT", "0")
    filesystem = DVCFileSystem(repo, rev=rev) if rev else DVCFileSystem(repo)
    try:
        info = filesystem.info(_MODEL_RELATIVE)
    except CloneError as exc:
        raise _clone_error(repo) from exc
    return _checksum(info)


def _read_remote_model(repo: str, rev: str | None) -> bytes:
    import dvc.api
    from dvc.scm import CloneError

    os.environ.setdefault("GIT_TERMINAL_PROMPT", "0")
    kwargs: dict[str, object] = {"repo": repo, "remote": _MODEL_REMOTE, "mode": "rb"}
    if rev:
        kwargs["rev"] = rev
    try:
        with dvc.api.open(_MODEL_RELATIVE, **kwargs) as source:
            data = source.read()
    except CloneError as exc:
        raise _clone_error(repo) from exc
    if not data:
        raise RuntimeError(f"DVC remote returned an empty {_MODEL_RELATIVE}")
    return data


def _require_object_storage_credentials() -> None:
    url = _remote_url(_MODEL_REMOTE)
    if not url.startswith("s3://"):
        return
    load_dotenv(ROOT / ".env")
    key = os.getenv("AWS_ACCESS_KEY_ID", "").strip()
    secret = os.getenv("AWS_SECRET_ACCESS_KEY", "").strip()
    if key and secret:
        return
    raise RuntimeError(
        "AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY are required to download "
        f"the model from the {_MODEL_REMOTE} DVC remote."
    )


def fetch_cached_model() -> Path:
    """Md5-cached checkpoint. Download with ``dvc.api.open`` when the hash is new."""
    global _session
    repo, rev = _repo_and_rev()
    cached = _session
    if cached is not None and cached[0] == repo and cached[1] == rev and cached[2].is_file():
        return cached[2]
    digest = _remote_md5(repo, rev)
    dest = _cache_dir() / f"{digest}.joblib"
    if not dest.is_file():
        _require_object_storage_credentials()
        dest.parent.mkdir(parents=True, exist_ok=True)
        partial = dest.with_suffix(".joblib.partial")
        try:
            partial.write_bytes(_read_remote_model(repo, rev))
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(
                f"could not download {_MODEL_RELATIVE} from the {_MODEL_REMOTE} DVC remote"
            ) from exc
        partial.replace(dest)
    _session = (repo, rev, dest)
    return dest


def ensure_model_file(path: Path | str | None = None) -> Path:
    """Named file, env file, local artifact, then the DVC md5 cache."""
    if path is not None and str(path).strip():
        chosen: Path | None = Path(path)
    else:
        override = _env("MODEL")
        chosen = Path(override) if override else None
    if chosen is None and LOCAL_MODEL.is_file():
        chosen = LOCAL_MODEL
    if chosen is not None:
        if not chosen.is_file():
            raise FileNotFoundError(f"derma model not found: {chosen}")
        return chosen
    return fetch_cached_model()

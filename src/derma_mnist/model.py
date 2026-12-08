"""DermaMNIST CNN, training, and the DVC checkpoint.

The network keeps a 3x28x28 image. Each hidden block is a 3x3 convolution,
ReLU, dropout, and a 2x2 pool. A final linear layer emits 7 logits. Channel
width halves at each extra layer, so two layers at width 512 are 3-512-256,
then a 7x7 map and 7 logits. Optuna chooses depth, width, dropout, learning
rate, weight decay, and batch size. The loss is focal loss and the optimizer
is Adam. The train loader flips, randomly crops the inner frame, and shifts
brightness. The eval loader keeps the stored pixels.

``ResNet18`` is that same training loop on an ImageNet ResNet-18. Its final
linear layer is a new DermaMNIST head, and the backbone stays trainable.

``Pretrained`` generalizes ``ResNet18`` to other ImageNet backbones
(``resnet18``, ``resnet50``, ``convnext_tiny``), picked by the ``arch`` hparam.
``input_size`` resizes the 28x28 pixels inside ``forward`` (0 keeps them), which
ConvNeXt needs: its four downsampling stages shrink a 28x28 map below one pixel.
``class_weights`` (``none``, ``inverse``, ``sqrt_inverse``) sets the focal loss
``alpha`` from train-split class counts. ``sampler`` (``none``, ``balanced``)
draws train rows with replacement so every class is equally likely per batch.
All four are stored in the checkpoint hparams.

``CNN.load`` uses a local checkpoint when one is already on disk. Otherwise the
latest fit is read from the DVC remote in ``.dvc/config`` with ``dvc.api.open``
and cached by md5. An ``s3://`` remote needs ``AWS_ACCESS_KEY_ID`` and
``AWS_SECRET_ACCESS_KEY``.
"""

from __future__ import annotations

import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from dotenv import load_dotenv
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset, WeightedRandomSampler
from torchvision.models import (
    ConvNeXt_Tiny_Weights,
    ResNet18_Weights,
    ResNet50_Weights,
    convnext_tiny,
    resnet18,
    resnet50,
)

from derma_mnist.config import BRIGHTNESS_STD, IMAGE_BORDER, PIXEL_MEAN, PIXEL_STD, ROOT

_MODEL_REPO = "https://github.com/Sidel-Meril/derma-mnist-shortcuts-xyzh.git"
_MODEL_REMOTE = "demo"
_MODEL_RELATIVE = "models/checkpoints/derma_cnn.pt"
LOCAL_MODEL = ROOT / "models" / "checkpoints" / "derma_cnn.pt"
_session: tuple[str, str | None, Path] | None = None

_ARCH_KEYS = ("n_hidden", "hidden_dim", "dropout", "in_features", "n_classes")
# Experiment options. Older checkpoints lack them; the defaults below apply.
_OPTION_DEFAULTS: dict[str, str | int] = {
    "arch": "resnet18",
    "input_size": 0,
    "class_weights": "none",
    "sampler": "none",
}
CLASS_WEIGHT_MODES = ("none", "inverse", "sqrt_inverse")
SAMPLER_MODES = ("none", "balanced")


def option(hparams: dict[str, object], name: str) -> str | int:
    """An experiment option from hparams, or its default for older records."""
    value = hparams.get(name, _OPTION_DEFAULTS[name])
    return int(value) if name == "input_size" else str(value)


def training_device() -> torch.device:
    """CUDA, then Apple MPS, otherwise CPU. ``DERMA_DEVICE`` overrides the pick."""
    forced = os.getenv("DERMA_DEVICE", "").strip()
    if forced:
        return torch.device(forced)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def class_weights(labels: np.ndarray, n_classes: int, mode: str) -> torch.Tensor | None:
    """Per-class focal-loss ``alpha`` from train labels.

    ``inverse`` is ``N / (K * n_c)``, the sklearn "balanced" weight, so a uniform
    split gives 1 for every class. ``sqrt_inverse`` is its square root, a softer
    push toward rare classes. ``none`` returns None (no reweighting).
    """
    if mode not in CLASS_WEIGHT_MODES:
        raise ValueError(f"class_weights must be one of {CLASS_WEIGHT_MODES}")
    if mode == "none":
        return None
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=n_classes).astype(
        np.float64
    )
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (n_classes * counts)
    if mode == "sqrt_inverse":
        weights = np.sqrt(weights)
    return torch.tensor(weights, dtype=torch.float32)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if training_device().type == "cuda":
        torch.cuda.manual_seed_all(seed)


_MONITORS = ("loss",)


def _snapshot(module: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}


def _mean_loss(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    total = 0.0
    seen = 0
    with torch.inference_mode():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            loss = criterion(model(batch_x), batch_y)
            total += float(loss.detach().cpu()) * len(batch_y)
            seen += len(batch_y)
    return total / seen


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


_RECORDED_SCORES = ("accuracy_macro", "accuracy_micro", "f1_macro", "f1_micro")


def _classify(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float | None]:
    """Eval-mode mean loss, and macro and micro accuracy and F1."""
    model.eval()
    total = 0.0
    seen = 0
    confusion: np.ndarray | None = None
    with torch.inference_mode():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            logits = model(batch_x)
            if confusion is None:
                n_classes = int(logits.shape[1])
                confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
            loss = criterion(logits, batch_y)
            total += float(loss.detach().cpu()) * len(batch_y)
            predicted = logits.argmax(dim=1)
            seen += len(batch_y)
            np.add.at(
                confusion,
                (batch_y.detach().cpu().numpy(), predicted.detach().cpu().numpy()),
                1,
            )
    if confusion is None or seen == 0:
        raise ValueError("train and eval splits must both be non-empty")
    scores = _scores(confusion)
    scores["loss"] = total / seen
    return scores


def _tensor_dataset(features: np.ndarray, labels: np.ndarray) -> TensorDataset:
    pixels = torch.from_numpy(np.ascontiguousarray(features))
    targets = torch.from_numpy(np.ascontiguousarray(np.asarray(labels, dtype=np.int64)))
    return TensorDataset(pixels, targets)


def _augment_image(image: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Flip, crop the inner frame, and shift brightness. ``image`` is CHW.

    Each axis flips with probability 1/2. The crop drops ``IMAGE_BORDER``
    pixels on every side, at a random offset, then resizes back to the stored
    side. Brightness moves by a uniform draw inside ±``BRIGHTNESS_STD`` on the
    0–255 scale. Those two sizes are the border and the brightness standard
    deviation from ``notebooks/data_analysis.ipynb``.
    """
    if torch.rand((), generator=generator).item() < 0.5:
        image = image.flip(-1)
    if torch.rand((), generator=generator).item() < 0.5:
        image = image.flip(-2)
    height, width = int(image.shape[-2]), int(image.shape[-1])
    margin_h = min(IMAGE_BORDER, (height - 1) // 2)
    margin_w = min(IMAGE_BORDER, (width - 1) // 2)
    if margin_h > 0 and margin_w > 0:
        crop_h = height - 2 * margin_h
        crop_w = width - 2 * margin_w
        top = int(torch.randint(0, 2 * margin_h + 1, (), generator=generator).item())
        left = int(torch.randint(0, 2 * margin_w + 1, (), generator=generator).item())
        cropped = image[:, top : top + crop_h, left : left + crop_w]
        image = F.interpolate(
            cropped.unsqueeze(0),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
    low = (0.0 - PIXEL_MEAN) / PIXEL_STD
    high = (1.0 - PIXEL_MEAN) / PIXEL_STD
    half = BRIGHTNESS_STD / 255.0 / PIXEL_STD
    shift = (torch.rand((), generator=generator).item() * 2.0 - 1.0) * half
    return (image + shift).clamp(low, high).contiguous()


class _TrainPixels(Dataset):
    """Train rows. ``augment`` is on while weights update and off while scoring."""

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        generator: torch.Generator,
    ) -> None:
        self.pixels = torch.from_numpy(np.ascontiguousarray(features))
        self.targets = torch.from_numpy(np.ascontiguousarray(np.asarray(labels, dtype=np.int64)))
        self.generator = generator
        self.augment = True

    def __len__(self) -> int:
        return int(self.targets.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = self.pixels[index]
        if self.augment:
            image = _augment_image(image, self.generator)
        return image, self.targets[index]


def _set_train_augment(loader: DataLoader, enabled: bool) -> None:
    dataset = loader.dataset
    if isinstance(dataset, _TrainPixels):
        dataset.augment = enabled


def _image_side(in_features: int, channels: int = 3) -> int:
    """Side length of a square ``channels``-channel image with ``in_features`` pixels."""
    if channels < 1 or in_features % channels != 0:
        raise ValueError(f"in_features {in_features} is not {channels} channels")
    area = in_features // channels
    side = int(math.isqrt(area))
    if side < 1 or side * side != area:
        raise ValueError(f"in_features {in_features} is not a square {channels}-channel image")
    return side


class FocalLoss(nn.Module):
    """Focal loss on logits. ``alpha`` is an optional per-class weight."""

    def __init__(self, alpha: torch.Tensor | None = None, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        loss = (1 - pt) ** self.gamma * ce
        if self.alpha is not None:
            alpha = self.alpha.to(logits.device)
            loss = alpha[targets] * loss
        return loss.mean()


class CNN(nn.Module):
    """Vanilla CNN: ``n_hidden`` Conv-ReLU-Dropout-Pool blocks, then logits.

    The class name stays ``CNN`` so ``CNN.load`` and the ``derma_cnn`` checkpoint
    stay the same. ``load`` rebuilds this class from a local checkpoint or the
    DVC remote. ``save`` writes ``state_dict``, ``columns``, and ``hparams``.
    """

    def __init__(
        self,
        n_hidden: int,
        hidden_dim: int,
        dropout: float,
        *,
        in_features: int = 2352,
        n_classes: int = 7,
    ) -> None:
        super().__init__()
        if n_hidden < 1:
            raise ValueError("n_hidden must be at least 1")
        side = _image_side(in_features)
        self.dropout = nn.Dropout(float(dropout))
        self.pool = nn.MaxPool2d(kernel_size=2)
        hidden = int(hidden_dim)
        layers: list[nn.Conv2d] = []
        in_channels = 3
        for _ in range(n_hidden):
            out = max(hidden, n_classes)
            layers.append(nn.Conv2d(in_channels, out, kernel_size=3, padding=1))
            in_channels = out
            hidden = max(hidden // 2, n_classes)
            side //= 2
            if side < 1:
                raise ValueError("n_hidden pools the map below one pixel")
        self.hidden = nn.ModuleList(layers)
        self.logits = nn.Linear(in_channels * side * side, n_classes)

    @classmethod
    def from_hparams(cls, hparams: dict[str, float | int]) -> CNN:
        """Build the architecture stored in a tune result or a checkpoint."""
        return cls(
            n_hidden=int(hparams["n_hidden"]),
            hidden_dim=int(hparams["hidden_dim"]),
            dropout=float(hparams["dropout"]),
            in_features=int(hparams["in_features"]),
            n_classes=int(hparams["n_classes"]),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.hidden:
            x = self.pool(self.dropout(F.relu(layer(x))))
        return self.logits(torch.flatten(x, 1))

    @staticmethod
    def data_loaders(
        train_x: np.ndarray,
        train_y: np.ndarray,
        eval_x: np.ndarray,
        eval_y: np.ndarray,
        *,
        batch_size: int,
        seed: int,
        sampler: str = "none",
    ) -> tuple[DataLoader, DataLoader]:
        """Shuffled train loader and an ordered eval loader.

        Train rows are flipped, randomly cropped to the inner frame, and
        brightness-shifted. Eval rows are the stored pixels. With
        ``sampler="balanced"`` train rows are drawn with replacement, each with
        weight ``1 / n_c`` of its class, so an epoch has the same number of
        rows but every class is equally likely.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if sampler not in SAMPLER_MODES:
            raise ValueError(f"sampler must be one of {SAMPLER_MODES}")
        generator = torch.Generator()
        generator.manual_seed(seed)
        loader_kwargs = {"pin_memory": True} if training_device().type == "cuda" else {}
        order: dict[str, object] = {"shuffle": True}
        if sampler == "balanced":
            targets = np.asarray(train_y, dtype=np.int64)
            counts = np.bincount(targets).astype(np.float64)
            row_weights = 1.0 / counts[targets]
            order = {
                "sampler": WeightedRandomSampler(
                    torch.as_tensor(row_weights, dtype=torch.double),
                    num_samples=len(targets),
                    replacement=True,
                    generator=generator,
                )
            }
        train_loader = DataLoader(
            _TrainPixels(train_x, train_y, generator),
            batch_size=batch_size,
            generator=generator,
            **order,
            **loader_kwargs,
        )
        eval_loader = DataLoader(
            _tensor_dataset(eval_x, eval_y),
            batch_size=batch_size,
            shuffle=False,
            **loader_kwargs,
        )
        return train_loader, eval_loader

    def _reset_parameters(self) -> None:
        """Fresh weights before a fit. Each trial and the final train start over."""
        for layer in (*self.hidden, self.logits):
            layer.reset_parameters()

    def fit(
        self,
        train_x: np.ndarray,
        train_y: np.ndarray,
        eval_x: np.ndarray,
        eval_y: np.ndarray,
        hparams: dict[str, float | int],
        *,
        epochs: int,
        seed: int,
        record_scores: bool = False,
        patience: int | None = None,
        monitor: str = "loss",
    ) -> dict[str, list[float]]:
        """Adam on focal loss. Patience restores the lowest eval loss."""
        if len(train_x) == 0 or len(eval_x) == 0:
            raise ValueError("train and eval splits must both be non-empty")
        train_loader, eval_loader = self.data_loaders(
            train_x,
            train_y,
            eval_x,
            eval_y,
            batch_size=int(hparams["batch_size"]),
            seed=seed,
            sampler=str(option(hparams, "sampler")),
        )
        return self.fit_from_dataset(
            train_loader,
            eval_loader,
            hparams,
            epochs=epochs,
            seed=seed,
            record_scores=record_scores,
            patience=patience,
            monitor=monitor,
        )

    def fit_from_dataset(
        self,
        train_loader: DataLoader,
        eval_loader: DataLoader,
        hparams: dict[str, float | int],
        *,
        epochs: int,
        seed: int,
        record_scores: bool = False,
        patience: int | None = None,
        monitor: str = "loss",
    ) -> dict[str, list[float]]:
        """Adam on focal loss for a fixed epoch budget.

        ``patience`` stops the loop once the eval focal loss has not improved
        for that many epochs, then restores that epoch. The compared value is
        the same focal loss the training step minimizes, scored on the eval
        loader. Accuracy and F1 stay on the history and do not choose the
        stopping epoch. With ``record_scores``, macro and micro accuracy and F1
        are scored in eval mode on both loaders. That score uses the stored
        train pixels; augmentation stays on only while weights update.
        """
        if epochs < 1:
            raise ValueError("epochs must be at least 1")
        if patience is not None and patience < 1:
            raise ValueError("patience must be at least 1")
        if monitor not in _MONITORS:
            raise ValueError("monitor must be loss")
        if len(train_loader) == 0 or len(eval_loader) == 0:
            raise ValueError("train and eval splits must both be non-empty")
        seed_all(seed)
        self.cpu()
        self._reset_parameters()
        device = training_device()
        self.to(device)
        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=float(hparams["lr"]),
            weight_decay=float(hparams["weight_decay"]),
        )
        criterion = FocalLoss(alpha=self._loss_alpha(train_loader, hparams))
        history: dict[str, list[float]] = {"train": [], "eval": []}
        if record_scores:
            for split in ("train", "eval"):
                for name in _RECORDED_SCORES:
                    history[f"{name}_{split}"] = []
        best_value = math.inf
        best_state: dict[str, torch.Tensor] | None = None
        stale = 0
        for _epoch in range(epochs):
            self.train()
            _set_train_augment(train_loader, True)
            total = 0.0
            seen = 0
            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(self(batch_x), batch_y)
                loss.backward()
                optimizer.step()
                total += float(loss.detach().cpu()) * len(batch_y)
                seen += len(batch_y)
            history["train"].append(total / seen)
            _set_train_augment(train_loader, False)
            if record_scores:
                train_scores = _classify(self, train_loader, criterion, device)
                eval_scores = _classify(self, eval_loader, criterion, device)
                eval_loss = eval_scores["loss"]
                if eval_loss is None:
                    raise ValueError("eval loss is missing")
                history["eval"].append(eval_loss)
                for name in _RECORDED_SCORES:
                    history[f"{name}_train"].append(train_scores[name])
                    history[f"{name}_eval"].append(eval_scores[name])
            else:
                history["eval"].append(_mean_loss(self, eval_loader, criterion, device))
            if patience is None:
                continue
            current = history["eval"][-1]
            improved = current < best_value
            if improved:
                best_value = current
                best_state = _snapshot(self)
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break
        if best_state is not None:
            self.load_state_dict(best_state)
        self.eval()
        self.cpu()
        return history

    def _loss_alpha(
        self, train_loader: DataLoader, hparams: dict[str, float | int]
    ) -> torch.Tensor | None:
        """Focal-loss class weights from the train rows, per ``class_weights``."""
        mode = str(option(hparams, "class_weights"))
        if mode == "none":
            return None
        dataset = train_loader.dataset
        targets = getattr(dataset, "targets", None)
        if targets is None and isinstance(dataset, TensorDataset):
            targets = dataset.tensors[1]
        if targets is None:
            raise TypeError("class_weights needs a train dataset with targets")
        labels = torch.as_tensor(targets).cpu().numpy()
        return class_weights(labels, int(self.logits.out_features), mode)

    @torch.inference_mode()
    def predict_proba(self, pixels: np.ndarray, batch_size: int) -> np.ndarray:
        """Class probabilities. Column order is the label index."""
        device = next(self.parameters()).device
        self.eval()
        chunks: list[np.ndarray] = []
        for start in range(0, len(pixels), batch_size):
            batch = torch.from_numpy(np.ascontiguousarray(pixels[start : start + batch_size])).to(
                device
            )
            logits = self(batch)
            chunks.append(torch.softmax(logits, dim=1).detach().cpu().numpy())
        return np.concatenate(chunks, axis=0)

    def save(
        self,
        path: Path,
        columns: list[str],
        hparams: dict[str, float | int],
    ) -> None:
        """Write a CPU checkpoint. Keys are ``state_dict``, ``columns``, and ``hparams``."""
        path.parent.mkdir(parents=True, exist_ok=True)
        module = self.cpu()
        module.eval()
        torch.save(
            {
                "state_dict": module.state_dict(),
                "columns": list(columns),
                "hparams": {
                    **{
                        key: hparams[key]
                        for key in (*_ARCH_KEYS, "lr", "weight_decay", "batch_size")
                    },
                    **{key: option(hparams, key) for key in _OPTION_DEFAULTS if key in hparams},
                },
            },
            path,
        )

    @classmethod
    def load(cls, path: Path | str | None = None) -> dict[str, object]:
        """Local checkpoint, else the DVC remote.

        Keys are ``model``, ``columns``, and ``hparams``.
        """
        blob = torch.load(ensure_model_file(path), map_location="cpu", weights_only=False)
        if not isinstance(blob, dict) or "state_dict" not in blob or "columns" not in blob:
            raise TypeError(
                "derma model must be a torch checkpoint dict with state_dict and columns, "
                f"got {type(blob).__name__}"
            )
        hparams = blob.get("hparams")
        if not isinstance(hparams, dict) or any(key not in hparams for key in _ARCH_KEYS):
            raise TypeError("derma model checkpoint is missing architecture hparams")
        model = cls.from_hparams(hparams)
        model.load_state_dict(blob["state_dict"])
        model.eval()
        return {"model": model, "columns": list(blob["columns"]), "hparams": dict(hparams)}


_BACKBONES = {
    "resnet18": (resnet18, ResNet18_Weights.IMAGENET1K_V1),
    "resnet50": (resnet50, ResNet50_Weights.IMAGENET1K_V2),
    "convnext_tiny": (convnext_tiny, ConvNeXt_Tiny_Weights.IMAGENET1K_V1),
}
ARCHS = tuple(_BACKBONES)
# Smallest input side each backbone can take without its map falling below 1x1.
_MIN_SIDE = {"resnet18": 1, "resnet50": 1, "convnext_tiny": 32}


class Pretrained(CNN):
    """An ImageNet backbone with a new head for the DermaMNIST classes.

    ``arch`` picks the backbone from ``ARCHS``. The constructor takes the same
    arguments as ``CNN``, so ``from_hparams`` and ``load`` keep the checkpoint
    keys; depth, width, and dropout stay on that record and are unused. The
    inherited ``data_loaders`` yield the stored 3x28x28 pixels; with
    ``input_size`` > 0, ``forward`` resizes them bilinearly to that side first.
    The ImageNet classifier is replaced with ``n_classes`` logits. A fit
    reinitializes that head, then Adam updates the backbone and the head
    together.
    """

    def __init__(
        self,
        n_hidden: int,
        hidden_dim: int,
        dropout: float,
        *,
        in_features: int = 2352,
        n_classes: int = 7,
        arch: str = "resnet18",
        input_size: int = 0,
    ) -> None:
        super(CNN, self).__init__()
        if n_hidden < 1:
            raise ValueError("n_hidden must be at least 1")
        if arch not in _BACKBONES:
            raise ValueError(f"arch must be one of {ARCHS}")
        side = _image_side(in_features)
        effective = int(input_size) if int(input_size) > 0 else side
        if effective < _MIN_SIDE[arch]:
            raise ValueError(
                f"{arch} needs input_size >= {_MIN_SIDE[arch]}; got {effective}. "
                "Set input_size (e.g. 64) to upsample the 28x28 pixels."
            )
        self.arch = arch
        self.input_size = int(input_size)
        build, weights = _BACKBONES[arch]
        backbone = build(weights=weights)
        if arch == "convnext_tiny":
            old = backbone.classifier[2]
            backbone.classifier[2] = nn.Linear(old.in_features, n_classes)
        else:
            backbone.fc = nn.Linear(backbone.fc.in_features, n_classes)
        for param in backbone.parameters():
            param.requires_grad = True
        self.backbone = backbone

    @classmethod
    def from_hparams(cls, hparams: dict[str, float | int]) -> Pretrained:
        """Build the backbone named in a tune result or a checkpoint."""
        return cls(
            n_hidden=int(hparams["n_hidden"]),
            hidden_dim=int(hparams["hidden_dim"]),
            dropout=float(hparams["dropout"]),
            in_features=int(hparams["in_features"]),
            n_classes=int(hparams["n_classes"]),
            arch=str(option(hparams, "arch")),
            input_size=int(option(hparams, "input_size")),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_size > 0 and int(x.shape[-1]) != self.input_size:
            x = F.interpolate(
                x, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False
            )
        return self.backbone(x)

    @property
    def logits(self) -> nn.Linear:
        head = self.backbone.classifier[2] if self.arch == "convnext_tiny" else self.backbone.fc
        if not isinstance(head, nn.Linear):
            raise TypeError(f"{self.arch} head must be a linear layer")
        return head

    def cam_layer(self) -> nn.Module:
        """Last convolutional stage for Grad-CAM."""
        if self.arch == "convnext_tiny":
            return self.backbone.features[-1]
        return self.backbone.layer4

    def _reset_parameters(self) -> None:
        """Reinitialize the new head and leave the ImageNet backbone in place."""
        self.logits.reset_parameters()


# The ResNet-18 run (commit aa142a3) used this name; ``arch`` defaults to resnet18.
ResNet18 = Pretrained


def load_checkpoint(path: Path | str | None = None) -> dict[str, object]:
    """Load a fitted checkpoint as ``Pretrained`` or ``CNN``.

    Keys under ``backbone.`` select ``Pretrained`` (its ``arch`` hparam, or
    resnet18 for older checkpoints). Any other state dict selects the vanilla
    CNN. The returned keys are ``model``, ``columns``, and ``hparams``.
    """
    resolved = ensure_model_file(path)
    blob = torch.load(resolved, map_location="cpu", weights_only=False)
    state = blob.get("state_dict") if isinstance(blob, dict) else None
    if isinstance(state, dict) and any(str(key).startswith("backbone.") for key in state):
        return Pretrained.load(resolved)
    return CNN.load(resolved)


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
    dest = _cache_dir() / f"{digest}.pt"
    if not dest.is_file():
        _require_object_storage_credentials()
        dest.parent.mkdir(parents=True, exist_ok=True)
        partial = dest.with_suffix(".pt.partial")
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

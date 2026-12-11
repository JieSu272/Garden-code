"""Class-wise gradient prototypes, GAS, and per-sample residual damping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


_EPS = 1e-8


def _as_float_tensor(array, device: str) -> torch.Tensor:
    if torch.is_tensor(array):
        return array.to(device=device, dtype=torch.float32, non_blocking=True)
    return torch.as_tensor(array, dtype=torch.float32, device=device)


def _as_long_tensor(array, device: str) -> torch.Tensor:
    if torch.is_tensor(array):
        return array.to(device=device, dtype=torch.long, non_blocking=True)
    return torch.as_tensor(array, dtype=torch.long, device=device)


def _normalized_residual_and_feature(
    weight: torch.Tensor, features: torch.Tensor, labels: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return logits, losses, normalized prediction residuals, normalized features.

    For ``G=(p-e_y) phi^T``, the normalized outer-product gradient is
    ``r_hat phi_hat^T`` because ``||a b^T||_F = ||a|| ||b||``.
    """
    logits = features @ weight.t()
    probabilities = F.softmax(logits, dim=-1)
    residual = probabilities.clone()
    residual[torch.arange(len(labels), device=labels.device), labels] -= 1.0
    residual_hat = residual / residual.norm(dim=1, keepdim=True).clamp_min(_EPS)
    feature_hat = features / features.norm(dim=1, keepdim=True).clamp_min(_EPS)
    losses = F.cross_entropy(logits, labels, reduction="none")
    return logits, losses, residual_hat, feature_hat


def compute_losses(
    weight: torch.Tensor,
    features: np.ndarray,
    labels: np.ndarray,
    device: str,
    batch_size: int = 4096,
) -> np.ndarray:
    losses = np.empty(len(labels), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(labels), batch_size):
            end = min(start + batch_size, len(labels))
            x = _as_float_tensor(features[start:end], device)
            y = _as_long_tensor(labels[start:end], device)
            losses[start:end] = F.cross_entropy(x @ weight.t(), y, reduction="none").cpu().numpy()
    return losses


class ClassGradientPrototypeBank:
    """EMA bank of full-epoch normalized classifier-gradient prototypes."""

    def __init__(
        self,
        num_classes: int,
        feature_dim: int,
        momentum: float = 0.95,
        small_loss_ratio: float = 0.5,
        warmup_epochs: int = 5,
        min_samples: int = 2,
        device: str = "cuda",
        allow_large_bank: bool = False,
        max_bank_gib: float = 1.0,
    ) -> None:
        self.num_classes = int(num_classes)
        self.feature_dim = int(feature_dim)
        self.momentum = float(momentum)
        self.small_loss_ratio = float(small_loss_ratio)
        self.warmup_epochs = int(warmup_epochs)
        self.min_samples = int(min_samples)
        self.device = str(device)
        self.current_epoch = 0

        bytes_required = self.num_classes ** 2 * self.feature_dim * 4
        gib = bytes_required / (1024 ** 3)
        if gib > float(max_bank_gib) and not allow_large_bank:
            raise MemoryError(
                f"Prototype bank requires approximately {gib:.2f} GiB for C={self.num_classes}, "
                f"D={self.feature_dim}. Reduce the label space or explicitly "
                "set phase2.allow_large_prototype_bank=true after verifying memory."
            )

        self.prototypes = torch.zeros(
            self.num_classes,
            self.num_classes,
            self.feature_dim,
            dtype=torch.float32,
            device=self.device,
        )
        self.initialized = torch.zeros(self.num_classes, dtype=torch.bool, device=self.device)
        self.last_selected_counts = np.zeros(self.num_classes, dtype=np.int64)

    def is_active(self, epoch: Optional[int] = None) -> bool:
        value = self.current_epoch if epoch is None else int(epoch)
        return value > self.warmup_epochs and bool(self.initialized.any().item())

    def coverage(self) -> int:
        return int(self.initialized.sum().item())

    def _select_groups(self, labels: np.ndarray, losses: np.ndarray) -> Iterable[Tuple[int, np.ndarray]]:
        ratio = float(np.clip(self.small_loss_ratio, 0.0, 1.0))
        if ratio <= 0:
            raise ValueError("small_loss_ratio must be greater than zero.")

        for class_id in range(self.num_classes):
            class_idx = np.flatnonzero(labels == class_id)
            if len(class_idx) < self.min_samples:
                continue
            k = max(self.min_samples, int(np.ceil(len(class_idx) * ratio)))
            k = min(k, len(class_idx))
            class_losses = losses[class_idx]
            local = np.argpartition(class_losses, k - 1)[:k]
            yield class_id, class_idx[local]

    @torch.no_grad()
    def update_from_full_dataset(
        self,
        weight: torch.Tensor,
        features: np.ndarray,
        labels: np.ndarray,
        epoch: int,
        loss_batch_size: int = 4096,
        prototype_batch_size: int = 1024,
    ) -> Dict[str, float]:
        """Update the bank once from full-dataset class-wise small-loss pools."""
        self.current_epoch = int(epoch)
        labels = np.asarray(labels, dtype=np.int64)
        losses = compute_losses(weight, features, labels, self.device, loss_batch_size)
        raw = torch.zeros_like(self.prototypes)
        counts = np.zeros(len(self.prototypes), dtype=np.int64)

        for prototype_id, selected in self._select_groups(labels, losses):
            counts[prototype_id] = len(selected)
            accumulator = torch.zeros(
                self.num_classes,
                self.feature_dim,
                dtype=torch.float32,
                device=self.device,
            )
            for start in range(0, len(selected), prototype_batch_size):
                idx = selected[start : start + prototype_batch_size]
                x = _as_float_tensor(features[idx], self.device)
                y = _as_long_tensor(labels[idx], self.device)
                _, _, residual_hat, feature_hat = _normalized_residual_and_feature(weight, x, y)
                accumulator.add_(torch.einsum("bc,bd->cd", residual_hat, feature_hat))
            accumulator.div_(max(1, len(selected)))
            norm = accumulator.norm()
            if torch.isfinite(norm) and norm.item() > _EPS:
                raw[prototype_id] = accumulator / norm

        valid = raw.flatten(1).norm(dim=1) > _EPS
        cosine_change = []
        for prototype_id in torch.nonzero(valid, as_tuple=False).flatten().tolist():
            candidate = raw[prototype_id]
            if not bool(self.initialized[prototype_id].item()) or self.momentum <= 0:
                updated = candidate
            else:
                old = self.prototypes[prototype_id]
                cosine_change.append(float(F.cosine_similarity(old.flatten(), candidate.flatten(), dim=0).item()))
                updated = self.momentum * old + (1.0 - self.momentum) * candidate
                updated = updated / updated.norm().clamp_min(_EPS)
            self.prototypes[prototype_id].copy_(updated)
            self.initialized[prototype_id] = True

        self.last_selected_counts = counts
        return {
            "loss_mean": float(losses.mean()),
            "coverage": float(self.coverage()),
            "selected_min": float(counts[counts > 0].min()) if np.any(counts > 0) else 0.0,
            "selected_mean": float(counts[counts > 0].mean()) if np.any(counts > 0) else 0.0,
            "selected_max": float(counts.max()) if len(counts) else 0.0,
            "prototype_temporal_cosine": float(np.mean(cosine_change)) if cosine_change else float("nan"),
        }

    def lookup(self, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        prototypes = self.prototypes[labels]
        initialized = self.initialized[labels]
        return prototypes, initialized

    @torch.no_grad()
    def gas(self, weight: torch.Tensor, features: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        _, _, residual_hat, feature_hat = _normalized_residual_and_feature(weight, features, labels)
        prototypes, initialized = self.lookup(labels)
        gas = torch.einsum("bc,bcd,bd->b", residual_hat, prototypes, feature_hat).clamp(-1.0, 1.0)
        gas = torch.where(initialized, gas, torch.zeros_like(gas))
        return gas, initialized


@dataclass
class BatchGradientResult:
    gradient: torch.Tensor
    raw_gradient: torch.Tensor
    gas: np.ndarray
    loss_sum: float
    correct: int
    n_samples: int
    positive_fraction: float
    initialized_fraction: float
    raw_grad_norm: float
    transformed_grad_norm: float
    mean_alignment_gain: float


@torch.no_grad()
def compute_batch_gradient(
    weight: torch.Tensor,
    features: torch.Tensor,
    labels: torch.Tensor,
    prototype_bank: Optional[ClassGradientPrototypeBank] = None,
    active: bool = True,
    alpha: float = 0.2,
    chunk_size: int = 64,
) -> BatchGradientResult:
    """Compute the batch-mean classifier gradient with optional RD-PS."""
    batch_size = len(labels)
    raw_sum = torch.zeros_like(weight)
    transformed_sum = torch.zeros_like(weight)
    gas_values = []
    loss_sum = 0.0
    correct = 0
    initialized_total = 0
    positive_total = 0
    alignment_gains = []

    for start in range(0, batch_size, max(1, int(chunk_size))):
        end = min(start + max(1, int(chunk_size)), batch_size)
        x = features[start:end]
        y = labels[start:end]
        logits = x @ weight.t()
        probabilities = F.softmax(logits, dim=-1)
        residual = probabilities.clone()
        residual[torch.arange(len(y), device=y.device), y] -= 1.0
        raw = torch.einsum("bc,bd->bcd", residual, x)
        raw_sum.add_(raw.sum(dim=0))
        losses = F.cross_entropy(logits, y, reduction="none")
        loss_sum += float(losses.sum().item())
        correct += int((logits.argmax(dim=1) == y).sum().item())

        if prototype_bank is None:
            transformed_sum.add_(raw.sum(dim=0))
            gas_values.append(torch.full((len(y),), float("nan"), device=weight.device))
            continue

        residual_hat = residual / residual.norm(dim=1, keepdim=True).clamp_min(_EPS)
        feature_hat = x / x.norm(dim=1, keepdim=True).clamp_min(_EPS)
        prototypes, initialized = prototype_bank.lookup(y)
        gas = torch.einsum("bc,bcd,bd->b", residual_hat, prototypes, feature_hat).clamp(-1.0, 1.0)
        gas = torch.where(initialized, gas, torch.zeros_like(gas))
        gas_values.append(gas)
        initialized_total += int(initialized.sum().item())
        positive_total += int(((gas >= 0) & initialized).sum().item())

        # During warm-up we still report GAS, but use the exact vanilla update.
        if not active:
            transformed_sum.add_(raw.sum(dim=0))
            continue

        coefficient = (raw * prototypes).flatten(1).sum(dim=1, keepdim=True)
        parallel = coefficient[:, :, None] * prototypes
        residual_component = raw - parallel
        beta = alpha + (1.0 - alpha) * torch.relu(gas)
        eta = alpha + (1.0 - alpha) * (1.0 + torch.minimum(gas, torch.zeros_like(gas)))
        steered = parallel + beta[:, None, None] * residual_component

        raw_norm = raw.flatten(1).norm(dim=1, keepdim=True).clamp_min(_EPS)
        steered_norm = steered.flatten(1).norm(dim=1, keepdim=True).clamp_min(_EPS)
        steered = steered * (raw_norm / steered_norm)[:, :, None]
        final = torch.where(
            (gas >= 0)[:, None, None], steered, eta[:, None, None] * raw
        )
        final = torch.where(initialized[:, None, None], final, raw)
        transformed_sum.add_(final.sum(dim=0))

        final_norm = final.flatten(1).norm(dim=1).clamp_min(_EPS)
        final_alignment = (final * prototypes).flatten(1).sum(dim=1) / final_norm
        gain = torch.where(initialized, final_alignment - gas, torch.zeros_like(gas))
        alignment_gains.append(gain)

    raw_gradient = raw_sum / max(1, batch_size)
    gradient = transformed_sum / max(1, batch_size)

    gas_tensor = torch.cat(gas_values) if gas_values else torch.empty(0, device=weight.device)
    gains = torch.cat(alignment_gains) if alignment_gains else torch.empty(0, device=weight.device)
    return BatchGradientResult(
        gradient=gradient,
        raw_gradient=raw_gradient,
        gas=gas_tensor.cpu().numpy().astype(np.float32),
        loss_sum=loss_sum,
        correct=correct,
        n_samples=batch_size,
        positive_fraction=float(positive_total / max(1, initialized_total)),
        initialized_fraction=float(initialized_total / max(1, batch_size)),
        raw_grad_norm=float(raw_gradient.norm().item()),
        transformed_grad_norm=float(gradient.norm().item()),
        mean_alignment_gain=float(gains.mean().item()) if len(gains) else float("nan"),
    )

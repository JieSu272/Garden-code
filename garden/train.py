"""Two-stage GARDEN training pipeline.

Phase 1 adapts a short portion of CLIP. Phase 2 freezes the encoder, builds one
full-dataset prototype bank per epoch, and analytically optimizes the linear
head with RD-PS after a cross-entropy warm-up.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .core import (
    ClassGradientPrototypeBank,
    compute_batch_gradient,
)
from .model import CLIPWithHead
from .utils import (
    make_generator,
    safe_torch_load,
    save_json,
    sha256_file,
    stable_hash,
    write_csv_rows,
)


FEATURE_CACHE_VERSION = 2
CHECKPOINT_VERSION = 2


def _safe_mean(values, default=float("nan")) -> float:
    finite = [float(value) for value in values if value is not None and np.isfinite(value)]
    return float(np.mean(finite)) if finite else float(default)


def _validate_feature_arrays(values: Dict[str, np.ndarray], expected_train_size: int, expected_eval_size: int) -> None:
    required = {"feats", "noisy_labels", "test_feats", "test_labels"}
    missing = required.difference(values)
    if missing:
        raise RuntimeError(f"Feature cache is missing arrays: {sorted(missing)}")
    if len(values["feats"]) != expected_train_size or len(values["noisy_labels"]) != expected_train_size:
        raise RuntimeError("Feature cache train size does not match the configured dataset.")
    if len(values["test_feats"]) != expected_eval_size or len(values["test_labels"]) != expected_eval_size:
        raise RuntimeError("Feature cache evaluation size does not match the configured dataset.")
    for key in ["feats", "test_feats"]:
        array = np.asarray(values[key])
        if array.ndim != 2 or not np.all(np.isfinite(array)):
            raise RuntimeError(f"Invalid feature array: {key}")
        norms = np.linalg.norm(array, axis=1)
        if len(norms) and abs(float(norms.mean()) - 1.0) > 1e-3:
            raise RuntimeError(f"{key} is not L2-normalized: mean norm={norms.mean():.6f}")


def make_loader(
    dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 4,
    seed: Optional[int] = None,
) -> DataLoader:
    generator = make_generator(seed) if shuffle and seed is not None else None
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=int(num_workers),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=bool(num_workers > 0),
        generator=generator,
    )


def _topk_correct(logits: torch.Tensor, labels: torch.Tensor, topk=(1, 5)) -> Dict[int, int]:
    maxk = min(max(topk), logits.size(1))
    _, prediction = logits.topk(maxk, dim=1, largest=True, sorted=True)
    correct = prediction.eq(labels.view(-1, 1).expand_as(prediction))
    return {k: int(correct[:, : min(k, maxk)].any(dim=1).sum().item()) for k in topk}


@torch.no_grad()
def eval_clip_model(model: CLIPWithHead, loader: DataLoader, device: str, topk=(1,)):
    model.eval()
    correct = {k: 0 for k in topk}
    total = 0
    for batch in loader:
        images = batch[0].to(device, non_blocking=True)
        labels = batch[1].to(device, non_blocking=True)
        logits, _ = model(images)
        batch_correct = _topk_correct(logits, labels, topk)
        for k in topk:
            correct[k] += batch_correct[k]
        total += len(labels)
    accuracies = {k: correct[k] / max(1, total) * 100.0 for k in topk}
    return accuracies[1] if topk == (1,) else accuracies


@torch.no_grad()
def _eval_head_topk(
    model: nn.Linear,
    features: np.ndarray,
    labels: np.ndarray,
    device: str,
    topk=(1, 5),
    batch_size: int = 4096,
) -> Dict[int, float]:
    model.eval()
    correct = {k: 0 for k in topk}
    total = 0
    for start in range(0, len(features), batch_size):
        end = min(start + batch_size, len(features))
        x = torch.as_tensor(features[start:end], dtype=torch.float32, device=device)
        y = torch.as_tensor(labels[start:end], dtype=torch.long, device=device)
        batch_correct = _topk_correct(model(x), y, topk)
        for k in topk:
            correct[k] += batch_correct[k]
        total += len(y)
    return {k: correct[k] / max(1, total) * 100.0 for k in topk}


def _eval_head(model, features, labels, device, batch_size=4096) -> float:
    return _eval_head_topk(model, features, labels, device, topk=(1,), batch_size=batch_size)[1]


def _grad_norm(parameters) -> float:
    squared = 0.0
    for parameter in parameters:
        if parameter.grad is not None:
            squared += float(parameter.grad.detach().float().pow(2).sum().item())
    return math.sqrt(squared)


def phase1_finetune(bundle, cfg: Dict[str, Any], device: str, out_dir: str, seed: int = 1):
    """Adapt the configured CLIP parameters and classifier head."""
    pcfg = cfg.get("phase1", {})
    epochs = int(pcfg.get("epochs", 20))
    batch_size = int(pcfg.get("batch_size", 128))
    num_workers = int(pcfg.get("num_workers", 4))

    if epochs <= 0:
        raise ValueError("phase1.epochs must be positive.")
    if batch_size <= 0:
        raise ValueError("phase1.batch_size must be positive.")

    train_loader = make_loader(
        bundle.train_dataset,
        batch_size,
        True,
        num_workers,
        seed=seed,
    )
    eval_loader = make_loader(
        bundle.test_dataset,
        batch_size,
        False,
        num_workers,
    )

    model = CLIPWithHead(bundle.num_classes, device).to(device)

    configured_visual_parameters = [
        parameter for parameter in model.visual.parameters() if parameter.requires_grad
    ]
    head_parameters = list(model.head.parameters())

    base_backbone_lr = float(pcfg.get("backbone_lr", 1e-4))
    base_head_lr = float(pcfg.get("head_lr", 0.05))

    if base_backbone_lr < 0 or base_head_lr <= 0:
        raise ValueError(
            "phase1.backbone_lr must be non-negative and phase1.head_lr must be positive."
        )

    groups = []
    if configured_visual_parameters:
        groups.append(
            {
                "params": configured_visual_parameters,
                "lr": base_backbone_lr,
                "group_name": "visual",
            }
        )
    groups.append(
        {
            "params": head_parameters,
            "lr": base_head_lr,
            "group_name": "head",
        }
    )

    optimizer = torch.optim.SGD(
        groups,
        momentum=float(pcfg.get("momentum", 0.9)),
        weight_decay=float(pcfg.get("weight_decay", 1e-4)),
        nesterov=bool(pcfg.get("nesterov", False)),
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = []
    best_eval = -1.0
    best_epoch = -1
    collapse_count = 0
    fail_on_collapse = bool(pcfg.get("fail_on_collapse", True))
    collapse_patience = int(pcfg.get("collapse_patience", 2))
    uniform_loss = math.log(bundle.num_classes)
    random_accuracy = 100.0 / bundle.num_classes
    grad_clip_norm = float(pcfg.get("grad_clip_norm", 0.0))
    if grad_clip_norm < 0:
        raise ValueError("phase1.grad_clip_norm must be non-negative.")

    def get_group_lr(group_name: str) -> float:
        for group in optimizer.param_groups:
            if group.get("group_name") == group_name:
                return float(group["lr"])
        return 0.0

    print(f"[Phase1] Fine-tuning for {epochs} epochs; checkpoint_selection=final")

    for epoch in range(1, epochs + 1):
        model.train()

        loss_sum = 0.0
        correct = 0
        total = 0
        logit_sum = 0.0
        logit_sq_sum = 0.0
        logit_count = 0
        first_head_grad = float("nan")
        first_visual_grad = float("nan")

        for batch_index, batch in enumerate(train_loader):
            images = batch[0].to(device, non_blocking=True)
            noisy_labels = batch[1].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(images)
            loss = F.cross_entropy(logits, noisy_labels)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite Phase-1 loss at epoch {epoch}, "
                    f"batch {batch_index}"
                )

            loss.backward()
            if batch_index == 0:
                first_head_grad = _grad_norm(head_parameters)
                first_visual_grad = _grad_norm(
                    configured_visual_parameters
                )

            if grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    head_parameters + configured_visual_parameters,
                    max_norm=grad_clip_norm,
                )
            optimizer.step()

            loss_sum += float(loss.item()) * len(noisy_labels)
            correct += int(
                (logits.argmax(dim=1) == noisy_labels).sum().item()
            )
            total += len(noisy_labels)

            detached = logits.detach().float()
            logit_sum += float(detached.sum().item())
            logit_sq_sum += float(detached.pow(2).sum().item())
            logit_count += detached.numel()

        scheduler.step()

        eval_accuracy = float(eval_clip_model(model, eval_loader, device))
        train_loss = loss_sum / max(1, total)
        online_train_accuracy = correct / max(1, total) * 100.0
        logit_mean = logit_sum / max(1, logit_count)
        logit_variance = max(
            0.0,
            logit_sq_sum / max(1, logit_count) - logit_mean ** 2,
        )
        logit_std = math.sqrt(logit_variance)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "online_train_acc": online_train_accuracy,
            # Compatibility with the original aggregation scripts. This is an
            # online training metric, not a second full train-set evaluation.
            "train_acc": online_train_accuracy,
            "eval_acc": eval_accuracy,
            "test_acc": eval_accuracy,
            "logit_mean": logit_mean,
            "logit_std": logit_std,
            "head_weight_norm": float(
                model.head.weight.detach().float().norm().item()
            ),
            "head_grad_norm_first_batch": first_head_grad,
            "visual_grad_norm_first_batch": first_visual_grad,
            "head_lr": get_group_lr("head"),
            "backbone_lr": get_group_lr("visual"),
        }
        history.append(row)

        if eval_accuracy > best_eval:
            best_eval = eval_accuracy
            best_epoch = epoch

        collapsed = (
            abs(train_loss - uniform_loss)
            <= float(pcfg.get("uniform_loss_tolerance", 0.01))
            and logit_std <= float(pcfg.get("min_logit_std", 0.01))
            and online_train_accuracy
            <= max(2.0 * random_accuracy, random_accuracy + 1.0)
        )
        collapse_count = collapse_count + 1 if collapsed else 0
        if fail_on_collapse and collapse_count >= collapse_patience:
            raise RuntimeError(
                "Phase 1 collapsed to an almost uniform classifier: "
                f"loss={train_loss:.4f}≈log(C)={uniform_loss:.4f}, "
                f"logit_std={logit_std:.6f}, "
                f"online_train_acc={online_train_accuracy:.2f}%. "
                "Check head initialization, learning rates, and labels."
            )

        should_print = (
            epoch <= 3
            or epoch % int(pcfg.get("print_every", 5)) == 0
            or epoch == epochs
        )
        if should_print:
            print(
                f"  Ep {epoch:3d}: "
                f"train={online_train_accuracy:.2f} "
                f"eval={eval_accuracy:.2f} "
                f"loss={train_loss:.4f} "
                f"logits_std={logit_std:.4f} "
                f"head_g={first_head_grad:.3e} "
                f"visual_g={first_visual_grad:.3e}"
            )

    final_state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }
    final_eval = history[-1]["eval_acc"]

    selected_state = final_state
    selected_epoch = epochs
    selected_eval = final_eval

    checkpoint_path = os.path.join(out_dir, "phase1_checkpoint.pt")
    phase1_schedule = {
        "base_head_lr": base_head_lr,
        "base_backbone_lr": base_backbone_lr,
        "scheduler": "torch_CosineAnnealingLR",
        "scheduler_t_max": max(1, epochs),
    }

    torch.save(
        {
            "checkpoint_version": CHECKPOINT_VERSION,
            "model_state_dict": {
                key: value.detach().cpu()
                for key, value in selected_state.items()
            },
            "num_classes": bundle.num_classes,
            "feat_dim": model.feat_dim,
            "selected_epoch": selected_epoch,
            "selected_eval_acc": selected_eval,
            "best_eval_acc": best_eval,
            "best_epoch": best_epoch,
            "final_eval_acc": final_eval,
            "checkpoint_selection": "final",
            "head_init": "random",
            "classifier_parameterization": "z=W_phi_no_temperature",
            "phase1_schedule": phase1_schedule,
        },
        checkpoint_path,
    )

    write_csv_rows(
        history,
        os.path.join(out_dir, "phase1_history.csv"),
    )
    print(
        f"[Phase1] Saved selected epoch {selected_epoch} "
        f"eval={selected_eval:.2f} to {checkpoint_path}"
    )
    return model, history, checkpoint_path

def load_phase1_model(bundle, device: str, checkpoint_path: str) -> CLIPWithHead:
    model = CLIPWithHead(bundle.num_classes, device).to(device)
    checkpoint = safe_torch_load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model


def _feature_metadata(bundle, cfg, phase1_checkpoint_path: str) -> Dict[str, Any]:
    return {
        "cache_version": FEATURE_CACHE_VERSION,
        "phase1_checkpoint_sha256": sha256_file(phase1_checkpoint_path),
        "dataset": bundle.name,
        "num_classes": int(bundle.num_classes),
        "train_size": int(len(bundle.feature_dataset or bundle.train_dataset)),
        "eval_size": int(len(bundle.test_dataset)),
        "backbone": cfg.get("model", {}).get("backbone", "ViT-L/14"),
        "finetune_setting": cfg.get("model", {}).get("finetune_setting", "ft_last1"),
        "head_init": cfg.get("model", {}).get("head_init", "random"),
        "input_size": int(cfg.get("dataset", {}).get("input_size", 224)),
        "tta_hflip": False,
        "normalization": "CLIP_MEAN_STD_L2_FEATURE",
        "classifier_parameterization": "z=W_phi_no_temperature",
    }


def _decode_npz_metadata(npz) -> Optional[Dict[str, Any]]:
    if "metadata_json" not in npz.files:
        return None
    value = npz["metadata_json"]
    if isinstance(value, np.ndarray):
        value = value.item()
    return json.loads(str(value))


def load_feature_file(path: str) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        metadata = _decode_npz_metadata(data)
        arrays = {key: np.asarray(data[key]) for key in data.files if key != "metadata_json"}
    arrays["_metadata"] = metadata
    return arrays


def extract_features(
    model: CLIPWithHead,
    bundle,
    cfg: Dict[str, Any],
    device: str,
    out_dir: str,
    phase1_checkpoint_path: str,
    features_path: Optional[str] = None,
):
    path = features_path or os.path.join(out_dir, "features.npz")
    expected_metadata = _feature_metadata(bundle, cfg, phase1_checkpoint_path)
    overwrite = bool(cfg.get("experiment", {}).get("overwrite_features", False))
    if os.path.exists(path) and not overwrite:
        loaded = load_feature_file(path)
        metadata = loaded.pop("_metadata", None)
        if metadata == expected_metadata:
            _validate_feature_arrays(
                loaded,
                expected_train_size=len(bundle.feature_dataset or bundle.train_dataset),
                expected_eval_size=len(bundle.test_dataset),
            )
            expected_labels = np.asarray(bundle.noisy_labels, dtype=np.int64)
            if not np.array_equal(np.asarray(loaded["noisy_labels"], dtype=np.int64), expected_labels):
                raise RuntimeError("Validated cache metadata matched, but cached noisy labels differ from the dataset.")
            print(f"[Feature] Loading validated cache {path}")
            return loaded
        print("[Feature] Existing cache metadata does not match the current checkpoint/config; rebuilding.")
        print(f"          expected_hash={stable_hash(expected_metadata, 12)} cached_hash={stable_hash(metadata, 12) if metadata else 'legacy'}")

    model.eval()
    model.freeze_visual()
    fcfg = cfg.get("features", {})
    batch_size = int(fcfg.get("batch_size", cfg.get("phase1", {}).get("batch_size", 128)))
    num_workers = int(fcfg.get("num_workers", 4))

    def _extract(dataset):
        loader = make_loader(dataset, batch_size, False, num_workers)
        all_features, all_labels = [], []
        with torch.no_grad():
            for batch in loader:
                images = batch[0].to(device, non_blocking=True)
                labels = batch[1]
                features = model.encode(images)
                all_features.append(features.float().cpu().numpy())
                all_labels.append(labels.numpy())
        return (
            np.concatenate(all_features).astype(np.float32),
            np.concatenate(all_labels).astype(np.int64),
        )

    deterministic_train_dataset = bundle.feature_dataset or bundle.train_dataset
    train_features, extracted_train_labels = _extract(deterministic_train_dataset)
    expected_labels = np.asarray(bundle.noisy_labels, dtype=np.int64)
    if not np.array_equal(extracted_train_labels, expected_labels):
        mismatch = int(np.flatnonzero(extracted_train_labels != expected_labels)[0])
        raise RuntimeError(
            f"Feature/label order mismatch at index {mismatch}: extracted={extracted_train_labels[mismatch]} "
            f"expected={expected_labels[mismatch]}. Do not use fallback samples in datasets."
        )
    eval_features, eval_labels = _extract(bundle.test_dataset)
    feature_norms = np.linalg.norm(train_features, axis=1)
    if not np.all(np.isfinite(train_features)):
        raise FloatingPointError("Non-finite cached features detected.")
    if abs(float(feature_norms.mean()) - 1.0) > 1e-3:
        raise RuntimeError(f"Cached feature norms are not L2-normalized: mean={feature_norms.mean():.6f}")

    save_values = {
        "feats": train_features,
        "noisy_labels": expected_labels,
        "is_noise": bundle.is_noise,
        "test_feats": eval_features,
        "test_labels": eval_labels,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, metadata_json=np.array(json.dumps(expected_metadata, sort_keys=True)), **save_values)
    print(
        f"[Feature] Saved {path}; train={train_features.shape}, eval={eval_features.shape}, "
        f"norm_mean={feature_norms.mean():.6f}, norm_std={feature_norms.std():.6f}"
    )

    # The copied phase-1 linear head must reproduce the phase-1 selected accuracy
    # exactly on the deterministic cached evaluation features.
    checkpoint = safe_torch_load(phase1_checkpoint_path, map_location="cpu")
    state = checkpoint["model_state_dict"]
    linear = nn.Linear(train_features.shape[1], bundle.num_classes, bias="head.bias" in state).to(device)
    linear.weight.data.copy_(state["head.weight"].float().to(device))
    if linear.bias is not None:
        linear.bias.data.copy_(state["head.bias"].float().to(device))
    cached_accuracy = _eval_head(linear, eval_features, eval_labels, device)
    reference_accuracy = checkpoint.get("selected_eval_acc")
    if (
        reference_accuracy is not None
        and abs(cached_accuracy - float(reference_accuracy)) > 0.05
    ):
        raise RuntimeError(
            f"Phase-1/cached-feature mismatch: raw-image eval={float(reference_accuracy):.4f}, "
            f"cached-feature head eval={cached_accuracy:.4f}. The checkpoint and features are not equivalent."
        )
    print(f"[Feature] Phase-1 head sanity check on cached features: {cached_accuracy:.2f}%")
    return save_values


def phase2_train(
    feature_data: Dict[str, np.ndarray],
    cfg: Dict[str, Any],
    device: str,
    out_dir: str,
    phase1_checkpoint_path: str,
    seed: int = 1,
):
    pcfg = cfg.get("phase2", {})
    epochs = int(pcfg.get("epochs", 80))
    batch_size = int(pcfg.get("batch_size", 256))
    learning_rate = float(pcfg.get("lr", 0.05))
    alpha = float(pcfg.get("alpha", 0.2))
    class_count = int(cfg.get("dataset", {}).get("num_classes", feature_data["noisy_labels"].max() + 1))
    features = np.asarray(feature_data["feats"], dtype=np.float32)
    noisy_labels = np.asarray(feature_data["noisy_labels"], dtype=np.int64)
    eval_features = np.asarray(feature_data["test_feats"], dtype=np.float32)
    eval_labels = np.asarray(feature_data["test_labels"], dtype=np.int64)
    sample_count, feature_dim = features.shape
    dataset = TensorDataset(
        torch.from_numpy(features), torch.from_numpy(noisy_labels), torch.arange(sample_count)
    )
    method = "rd_ps"

    print(f"\n[Phase2] Training with RD-PS for {epochs} epochs.")
    model = nn.Linear(feature_dim, class_count, bias=False).to(device)
    phase1_checkpoint = safe_torch_load(phase1_checkpoint_path, map_location="cpu")
    model.weight.data.copy_(phase1_checkpoint["model_state_dict"]["head.weight"])
    initial_accuracy = _eval_head(model, eval_features, eval_labels, device)
    expected_initial = phase1_checkpoint.get("selected_eval_acc")
    if (
        expected_initial is not None
        and abs(initial_accuracy - float(expected_initial)) > 0.05
    ):
        raise RuntimeError(
            f"Phase-2 initial accuracy {initial_accuracy:.4f} does not match Phase-1 selected "
            f"accuracy {float(expected_initial):.4f}."
        )
    print(f"  [sanity] initial cached-feature accuracy={initial_accuracy:.2f}%")

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=learning_rate,
        momentum=float(pcfg.get("momentum", 0.9)),
        weight_decay=float(pcfg.get("weight_decay", 1e-4)),
        nesterov=bool(pcfg.get("nesterov", False)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    loader = make_loader(
        dataset,
        batch_size,
        True,
        int(pcfg.get("num_workers", 2)),
        seed=int(seed + pcfg.get("shuffle_seed_offset", 1000)),
    )

    prototype_bank = ClassGradientPrototypeBank(
        class_count,
        feature_dim,
        momentum=float(pcfg.get("ema_momentum", 0.95)),
        small_loss_ratio=float(pcfg.get("small_loss_ratio", 0.5)),
        warmup_epochs=int(pcfg.get("warmup_epochs", 5)),
        min_samples=int(pcfg.get("prototype_min_samples", 2)),
        device=device,
        allow_large_bank=bool(pcfg.get("allow_large_prototype_bank", False)),
        max_bank_gib=float(pcfg.get("max_prototype_bank_gib", 1.0)),
    )
    history = []
    best_eval = -1.0
    best_epoch = -1
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    method_start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        prototype_stats = prototype_bank.update_from_full_dataset(
            model.weight.detach(),
            features,
            noisy_labels,
            epoch,
            loss_batch_size=int(pcfg.get("prototype_loss_batch_size", 4096)),
            prototype_batch_size=int(pcfg.get("prototype_batch_size", 1024)),
        )
        active = prototype_bank.is_active(epoch)

        model.train()
        gas_epoch = np.full(sample_count, np.nan, dtype=np.float32)
        loss_sum = 0.0
        correct = 0
        total = 0
        positive_fractions = []
        initialized_fractions = []
        alignment_gains = []
        raw_norms = []
        transformed_norms = []
        for phi, labels, indices in loader:
            phi = phi.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            result = compute_batch_gradient(
                model.weight.detach(),
                phi,
                labels,
                prototype_bank=prototype_bank,
                active=active,
                alpha=alpha,
                chunk_size=int(pcfg.get("intervention_chunk_size", 64)),
            )
            optimizer.zero_grad(set_to_none=True)
            model.weight.grad = result.gradient.detach().clone()
            optimizer.step()

            loss_sum += result.loss_sum
            correct += result.correct
            total += result.n_samples
            gas_epoch[indices.numpy()] = result.gas
            positive_fractions.append(result.positive_fraction)
            initialized_fractions.append(result.initialized_fraction)
            alignment_gains.append(result.mean_alignment_gain)
            raw_norms.append(result.raw_grad_norm)
            transformed_norms.append(result.transformed_grad_norm)

        scheduler.step()
        eval_accuracy = _eval_head(model, eval_features, eval_labels, device)
        if eval_accuracy > best_eval:
            best_eval = eval_accuracy
            best_epoch = epoch

        finite_gas = gas_epoch[np.isfinite(gas_epoch)]
        epoch_seconds = time.perf_counter() - epoch_start
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / max(1, total),
            "train_acc": correct / max(1, total) * 100.0,
            "eval_acc": eval_accuracy,
            "test_acc": eval_accuracy,
            "gas_mean": float(finite_gas.mean()) if len(finite_gas) else float("nan"),
            "gas_std": float(finite_gas.std()) if len(finite_gas) else float("nan"),
            "positive_gas_fraction": _safe_mean(positive_fractions),
            "initialized_fraction": _safe_mean(initialized_fractions),
            "alignment_gain": _safe_mean(alignment_gains),
            "raw_batch_grad_norm": _safe_mean(raw_norms),
            "transformed_batch_grad_norm": _safe_mean(transformed_norms),
            "prototype_coverage": prototype_stats.get("coverage", 0.0),
            "prototype_selected_min": prototype_stats.get("selected_min", 0.0),
            "prototype_selected_mean": prototype_stats.get("selected_mean", 0.0),
            "prototype_selected_max": prototype_stats.get("selected_max", 0.0),
            "prototype_temporal_cosine": prototype_stats.get("prototype_temporal_cosine", float("nan")),
            "epoch_seconds": epoch_seconds,
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(row)
        if epoch <= 5 or epoch % int(pcfg.get("print_every", 5)) == 0 or epoch == epochs:
            gas_text = "nan" if not len(finite_gas) else f"{finite_gas.mean():.3f}"
            print(
                f"  [{method}] Ep {epoch:3d}: train={row['train_acc']:.2f} "
                f"eval={eval_accuracy:.2f} gas={gas_text} "
                f"proto={int(row['prototype_coverage'])}/{class_count} time={epoch_seconds:.1f}s"
            )

    selected_epoch = epochs
    selected_eval = history[-1]["eval_acc"]

    topk_report = {}
    primary = _eval_head_topk(model, eval_features, eval_labels, device, topk=(1, 5))
    topk_report["primary_top1"] = primary[1]
    topk_report["primary_top5"] = primary[5]
    elapsed = time.perf_counter() - method_start_time
    peak_memory_gib = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        if device.startswith("cuda")
        else 0.0
    )
    head_path = os.path.join(out_dir, f"phase2_{method}_head.pt")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "weight": model.weight.detach().cpu(),
            "bias": None if model.bias is None else model.bias.detach().cpu(),
            "method": method,
            "initial_eval_acc": initial_accuracy,
            "selected_eval_acc": selected_eval,
            "selected_epoch": selected_epoch,
            "best_eval_acc": best_eval,
            "best_epoch": best_epoch,
            "final_eval_acc": selected_eval,
            "runtime_seconds": elapsed,
            "peak_memory_gib": peak_memory_gib,
            **topk_report,
            "feat_dim": feature_dim,
            "num_classes": class_count,
        },
        head_path,
    )
    write_csv_rows(history, os.path.join(out_dir, f"phase2_{method}_history.csv"))
    result_summary = {
        "initial_eval_acc": initial_accuracy,
        "selected_eval_acc": selected_eval,
        "best_test_acc": selected_eval,  # compatibility
        "selected_epoch": selected_epoch,
        "best_eval_acc": best_eval,
        "best_epoch": best_epoch,
        "final_eval_acc": selected_eval,
        "final_test_acc": selected_eval,
        "runtime_seconds": elapsed,
        "mean_epoch_seconds": float(np.mean([row["epoch_seconds"] for row in history])),
        "peak_memory_gib": peak_memory_gib,
        **topk_report,
        "head_path": head_path,
    }

    summary = {method: result_summary}
    write_csv_rows([{"method": method, **result_summary}], os.path.join(out_dir, "phase2_summary.csv"))
    save_json(summary, os.path.join(out_dir, "phase2_summary.json"))
    return summary, {method: history}

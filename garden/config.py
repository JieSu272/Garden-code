"""Configuration validation for the synthetic CIFAR experiments."""

from __future__ import annotations


SUPPORTED_DATASETS = {"cifar10": 10, "cifar100": 100}


def validate_config(cfg):
    dataset = cfg.get("dataset", {})
    name = str(dataset.get("name", "")).lower()
    if name not in SUPPORTED_DATASETS:
        raise ValueError("dataset.name must be cifar10 or cifar100.")
    classes = SUPPORTED_DATASETS[name]
    if int(dataset.get("num_classes", 0)) != classes:
        raise ValueError(f"{name} requires dataset.num_classes={classes}.")

    noise = cfg.get("noise", {})
    noise_type = str(noise.get("type", "")).lower()
    if noise_type not in {"pdl", "cbl"}:
        raise ValueError("noise.type must be PDL or CBL.")
    if not 0.0 < float(noise.get("rate", 0)) < 1.0:
        raise ValueError("noise.rate must lie in (0, 1).")
    if noise_type == "cbl":
        if int(noise.get("cbl_epochs", 100)) < 1 or int(noise.get("cbl_img_size", 64)) < 1:
            raise ValueError("CBL auxiliary epochs and image size must both be positive.")

    model = cfg.get("model", {})
    if (
        model.get("backbone", "ViT-L/14") != "ViT-L/14"
        or model.get("finetune_setting", "ft_last1") != "ft_last1"
        or model.get("head_init", "random") != "random"
        or bool(model.get("head_bias", False))
        or int(dataset.get("input_size", 224)) != 224
    ):
        raise ValueError("GARDEN uses the 224-pixel CLIP ViT-L/14 with last-block adaptation and a bias-free random head.")

    for stage in ("phase1", "phase2"):
        settings = cfg.get(stage, {})
        if settings.get("checkpoint_selection", "final") != "final":
            raise ValueError(f"{stage}.checkpoint_selection must be final.")
        if int(settings.get("epochs", 1)) <= 0 or int(settings.get("batch_size", 1)) <= 0:
            raise ValueError(f"{stage}.epochs and {stage}.batch_size must be positive.")

    phase2 = cfg.get("phase2", {})
    if not 0.0 < float(phase2.get("small_loss_ratio", 0.5)) <= 1.0:
        raise ValueError("phase2.small_loss_ratio must lie in (0, 1].")
    if not 0.0 <= float(phase2.get("alpha", 0.2)) <= 1.0:
        raise ValueError("phase2.alpha must lie in [0, 1].")
    if not 0.0 <= float(phase2.get("ema_momentum", 0.95)) < 1.0:
        raise ValueError("phase2.ema_momentum must lie in [0, 1).")
    if int(phase2.get("warmup_epochs", 5)) < 0:
        raise ValueError("phase2.warmup_epochs must be non-negative.")
    if int(phase2.get("warmup_epochs", 5)) >= int(phase2.get("epochs", 80)):
        return ["phase2.warmup_epochs covers the entire run. The RD-PS update will remain inactive."]
    return []

#!/usr/bin/env python
"""Run one complete, auditable GARDEN experiment."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from garden.config import validate_config
from garden.data import build_dataset
from garden.train import (
    extract_features,
    load_phase1_model,
    phase1_finetune,
    phase2_train,
)
from garden.utils import (
    copy_config,
    device_from_arg,
    load_yaml,
    make_output_dir,
    safe_torch_load,
    save_json,
    set_seed,
)


def _apply_overrides(cfg, args):
    if args.output_root is not None:
        cfg.setdefault("experiment", {})["output_root"] = args.output_root
    if args.data_root is not None:
        cfg.setdefault("dataset", {})["data_root"] = args.data_root
    if args.phase1_epochs is not None:
        cfg.setdefault("phase1", {})["epochs"] = args.phase1_epochs
    if args.phase2_epochs is not None:
        cfg.setdefault("phase2", {})["epochs"] = args.phase2_epochs
    if args.phase1_batch_size is not None:
        cfg.setdefault("phase1", {})["batch_size"] = args.phase1_batch_size
    if args.phase2_batch_size is not None:
        cfg.setdefault("phase2", {})["batch_size"] = args.phase2_batch_size
    if args.feature_batch_size is not None:
        cfg.setdefault("features", {})["batch_size"] = args.feature_batch_size
    if args.cbl_epochs is not None:
        cfg.setdefault("noise", {})["cbl_epochs"] = args.cbl_epochs
    if args.alpha is not None:
        cfg.setdefault("phase2", {})["alpha"] = args.alpha
    if args.small_loss_ratio is not None:
        cfg.setdefault("phase2", {})["small_loss_ratio"] = args.small_loss_ratio
    if args.overwrite_features:
        cfg.setdefault("experiment", {})["overwrite_features"] = True
    return cfg


def main():
    parser = argparse.ArgumentParser(description="Run GARDEN.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tag", default="", help="Optional suffix appended to seed output directory.")

    parser.add_argument("--skip_phase1", action="store_true")
    parser.add_argument("--phase1_ckpt", default=None)
    parser.add_argument("--features_path", default=None, help="Optional validated feature cache to reuse.")
    parser.add_argument("--overwrite_features", action="store_true")

    parser.add_argument("--output_root", default=None)
    parser.add_argument("--data_root", default=None)
    parser.add_argument("--phase1_epochs", type=int, default=None)
    parser.add_argument("--phase2_epochs", type=int, default=None)
    parser.add_argument("--phase1_batch_size", type=int, default=None)
    parser.add_argument("--phase2_batch_size", type=int, default=None)
    parser.add_argument("--feature_batch_size", type=int, default=None)
    parser.add_argument("--cbl_epochs", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--small_loss_ratio", type=float, default=None)
    args = parser.parse_args()

    cfg = _apply_overrides(load_yaml(args.config), args)
    for warning in validate_config(cfg):
        print(f"[Config warning] {warning}")
    deterministic = bool(cfg.get("experiment", {}).get("deterministic", True))
    set_seed(args.seed, deterministic=deterministic)
    device = device_from_arg(args.device)
    suffix = f"_{args.tag}" if args.tag else ""
    out_dir = make_output_dir(cfg, args.seed, suffix=suffix)
    copy_config(args.config, out_dir)
    save_json(cfg, os.path.join(out_dir, "resolved_config.json"))
    print(f"[Run] output_dir={out_dir}")
    print(f"[Run] device={device} seed={args.seed} deterministic={deterministic}")

    bundle = build_dataset(cfg, seed=args.seed, device=device)
    print(
        f"[Data] {bundle.name}: train={len(bundle.train_dataset)} "
        f"eval({bundle.eval_name})={len(bundle.test_dataset)} C={bundle.num_classes}"
    )
    if bundle.is_noise is not None:
        print(f"[Data] actual_noise={float(bundle.is_noise.mean()):.4f}")

    if args.skip_phase1:
        phase1_checkpoint = args.phase1_ckpt or os.path.join(out_dir, "phase1_checkpoint.pt")
        if not os.path.exists(phase1_checkpoint):
            raise FileNotFoundError(f"Missing Phase-1 checkpoint: {phase1_checkpoint}")
        model = load_phase1_model(bundle, device, phase1_checkpoint)
    else:
        model, _, phase1_checkpoint = phase1_finetune(
            bundle, cfg, device, out_dir, seed=args.seed
        )

    # External caches are accepted only after exact checkpoint/config metadata validation.
    feature_data = extract_features(
        model,
        bundle,
        cfg,
        device,
        out_dir,
        phase1_checkpoint,
        features_path=args.features_path,
    )

    phase2_summary, _ = phase2_train(
        feature_data, cfg, device, out_dir, phase1_checkpoint, seed=args.seed
    )

    final = {
        "method": "GARDEN",
        "seed": args.seed,
        "dataset": bundle.name,
        "eval_name": bundle.eval_name,
        "noise_type": cfg.get("noise", {}).get("type"),
        "noise_rate": cfg.get("noise", {}).get("rate"),
        "realized_noise_rate": float(bundle.is_noise.mean()),
        "observed_labels_sha256": hashlib.sha256(bundle.noisy_labels.astype("<i8", copy=False).tobytes()).hexdigest(),
        "out_dir": out_dir,
        "phase1_selected_acc": float(
            safe_torch_load(phase1_checkpoint, map_location="cpu").get("selected_eval_acc")
        ),
        "phase2": phase2_summary,
    }

    save_json(final, os.path.join(out_dir, "final_summary.json"))
    print("\n[Done]")
    print(final)


if __name__ == "__main__":
    main()

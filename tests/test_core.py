from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from garden.config import validate_config
from garden.core import ClassGradientPrototypeBank, compute_batch_gradient
from garden.train import phase2_train


class CoreGradientTests(unittest.TestCase):
    def test_analytic_cross_entropy_gradient_matches_autograd(self):
        torch.manual_seed(7)
        features = F.normalize(torch.randn(13, 11), dim=1)
        labels = torch.randint(0, 5, (13,))
        weight = torch.randn(5, 11, requires_grad=True)
        loss = F.cross_entropy(features @ weight.t(), labels)
        loss.backward()
        expected = weight.grad.detach().clone()
        actual = compute_batch_gradient(
            weight.detach(), features, labels, chunk_size=4
        ).gradient
        self.assertLess(float((actual - expected).abs().max()), 1e-6)

    def test_full_dataset_prototype_selection_and_rdps(self):
        rng = np.random.default_rng(3)
        classes, dimension, per_class = 4, 9, 20
        labels = np.repeat(np.arange(classes), per_class).astype(np.int64)
        features = rng.normal(size=(len(labels), dimension)).astype(np.float32)
        features /= np.linalg.norm(features, axis=1, keepdims=True)
        weight = torch.tensor(rng.normal(size=(classes, dimension)), dtype=torch.float32)
        bank = ClassGradientPrototypeBank(
            classes,
            dimension,
            momentum=0.0,
            small_loss_ratio=0.5,
            warmup_epochs=0,
            min_samples=2,
            device="cpu",
        )
        stats = bank.update_from_full_dataset(weight, features, labels, epoch=1, prototype_batch_size=7)
        self.assertEqual(bank.coverage(), classes)
        self.assertEqual(stats["selected_min"], per_class * 0.5)
        self.assertEqual(stats["selected_max"], per_class * 0.5)

        x = torch.from_numpy(features[:17])
        y = torch.from_numpy(labels[:17])
        result = compute_batch_gradient(
            weight,
            x,
            y,
            prototype_bank=bank,
            active=True,
            alpha=0.2,
            chunk_size=5,
        )
        self.assertTrue(torch.isfinite(result.gradient).all())
        self.assertTrue(np.isfinite(result.gas).all())
        self.assertGreaterEqual(result.mean_alignment_gain, -1e-6)

    def test_warmup_matches_cross_entropy(self):
        torch.manual_seed(11)
        features = F.normalize(torch.randn(16, 7), dim=1)
        labels = torch.randint(0, 3, (16,))
        weight = torch.randn(3, 7)
        bank = ClassGradientPrototypeBank(3, 7, warmup_epochs=5, device="cpu")
        bank.prototypes.normal_()
        bank.prototypes.div_(bank.prototypes.flatten(1).norm(dim=1)[:, None, None])
        bank.initialized[:] = True
        bank.current_epoch = 1
        cross_entropy = compute_batch_gradient(weight, features, labels).gradient
        warmup = compute_batch_gradient(
            weight,
            features,
            labels,
            prototype_bank=bank,
            active=False,
        ).gradient
        self.assertLess(float((cross_entropy - warmup).abs().max()), 1e-7)


class TinyPhase2Tests(unittest.TestCase):
    def test_phase2_starts_from_phase1_head_and_saves_final_checkpoint(self):
        rng = np.random.default_rng(9)
        n_train, n_eval, classes, dimension = 48, 24, 10, 8
        features = rng.normal(size=(n_train, dimension)).astype(np.float32)
        features /= np.linalg.norm(features, axis=1, keepdims=True)
        eval_features = rng.normal(size=(n_eval, dimension)).astype(np.float32)
        eval_features /= np.linalg.norm(eval_features, axis=1, keepdims=True)
        labels = rng.integers(0, classes, size=n_train, dtype=np.int64)
        eval_labels = rng.integers(0, classes, size=n_eval, dtype=np.int64)
        initial_weight = torch.tensor(rng.normal(size=(classes, dimension)), dtype=torch.float32)
        logits = torch.from_numpy(eval_features) @ initial_weight.t()
        initial_acc = float((logits.argmax(1).numpy() == eval_labels).mean() * 100.0)

        feature_data = {
            "feats": features,
            "noisy_labels": labels,
            "test_feats": eval_features,
            "test_labels": eval_labels,
        }
        cfg = {
            "dataset": {"name": "cifar10", "num_classes": classes},
            "noise": {"type": "PDL", "rate": 0.4},
            "phase2": {
                "epochs": 2,
                "batch_size": 12,
                "num_workers": 0,
                "lr": 0.01,
                "momentum": 0.0,
                "weight_decay": 0.0,
                "checkpoint_selection": "final",
                "warmup_epochs": 0,
                "small_loss_ratio": 0.5,
                "ema_momentum": 0.9,
                "alpha": 0.2,
                "prototype_loss_batch_size": 32,
                "prototype_batch_size": 16,
                "intervention_chunk_size": 6,
                "shuffle_seed_offset": 10,
            },
        }
        validate_config(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "phase1_checkpoint.pt"
            torch.save(
                {
                    "model_state_dict": {"head.weight": initial_weight},
                    "selected_eval_acc": initial_acc,
                },
                checkpoint,
            )
            summary, histories = phase2_train(
                feature_data, cfg, "cpu", tmp, str(checkpoint), seed=5
            )
            self.assertEqual(set(summary), {"rd_ps"})
            self.assertAlmostEqual(summary["rd_ps"]["initial_eval_acc"], initial_acc)
            self.assertEqual(summary["rd_ps"]["selected_epoch"], 2)
            self.assertEqual(len(histories["rd_ps"]), 2)
            self.assertTrue(Path(summary["rd_ps"]["head_path"]).exists())


if __name__ == "__main__":
    unittest.main()

import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from garden.data import add_cbl_noise


class TinyAuxiliary(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(3, 10)

    def forward(self, images):
        return self.fc(images.mean(dim=(2, 3)))


class CBLTests(unittest.TestCase):
    def test_candidate_cache_does_not_change_training_rng_or_labels(self):
        images = np.random.default_rng(9).integers(0, 256, (20, 8, 8, 3), dtype=np.uint8)
        labels = np.tile(np.arange(10), 2)
        original_loader = torch.utils.data.DataLoader

        def single_process_loader(*args, **kwargs):
            kwargs["num_workers"] = 0
            return original_loader(*args, **kwargs)

        with (
            tempfile.TemporaryDirectory() as cache,
            patch("torchvision.models.resnet18", side_effect=lambda **_: TinyAuxiliary()) as build,
            patch("torch.utils.data.DataLoader", side_effect=single_process_loader),
        ):
            options = dict(device="cpu", seed=3, train_epochs=1, img_size=8, cache_dir=cache)
            original_state = torch.random.get_rng_state()
            noisy_fresh, changed_fresh = add_cbl_noise(images, labels, 0.6, **options)
            self.assertTrue(torch.equal(original_state, torch.random.get_rng_state()))
            noisy_cached, changed_cached = add_cbl_noise(images, labels, 0.6, **options)
            noisy_lower, changed_lower = add_cbl_noise(images, labels, 0.4, **options)
            self.assertTrue(torch.equal(original_state, torch.random.get_rng_state()))
            np.testing.assert_array_equal(noisy_fresh, noisy_cached)
            np.testing.assert_array_equal(changed_fresh, changed_cached)
            self.assertEqual(int(changed_fresh.sum()), round(0.6 * len(labels)))
            self.assertEqual(int(changed_lower.sum()), round(0.4 * len(labels)))
            self.assertTrue(np.all(changed_lower <= changed_fresh))
            np.testing.assert_array_equal(noisy_lower[changed_lower == 1], noisy_fresh[changed_lower == 1])
            self.assertEqual(build.call_count, 1)

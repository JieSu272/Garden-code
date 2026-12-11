import json
import os
import tempfile
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from PIL import Image
from scipy import stats
from torch.utils.data import Dataset
from torchvision import datasets, transforms
from tqdm import tqdm


CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

# CIFAR statistics used only by the synthetic IDN noise generators.
# This matches the first NoiseGenerator implementation: ToTensor() + dataset-level Normalize.
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)
CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)


def _get_cifar_idn_normalize(num_classes: int):
    """Return CIFAR-10/CIFAR-100 normalization for synthetic IDN generation.

    Important: this transform is used only for generating PDL/CBL noisy labels.
    It is intentionally independent from the CLIP transform used for model training.
    """
    if int(num_classes) == 10:
        return transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)
    if int(num_classes) == 100:
        return transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD)
    raise ValueError(f"CIFAR IDN normalization is defined only for 10/100 classes, got C={num_classes}.")


def get_idn_pdl_transform(num_classes: int):
    """Transform used by the PDL random-projection generator.

    This follows the first NoiseGenerator code: ToTensor() + CIFAR Normalize.
    """
    return transforms.Compose([
        transforms.ToTensor(),
        _get_cifar_idn_normalize(num_classes),
    ])


def get_idn_cbl_transform(num_classes: int, img_size: int = 64):
    """Transform used by the CBL auxiliary ResNet generator.

    This follows the first NoiseGenerator code: ToPILImage -> Resize(64) ->
    ToTensor() -> CIFAR Normalize.
    """
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        _get_cifar_idn_normalize(num_classes),
    ])


def get_clip_eval_transform(input_size=224):
    """Deterministic CLIP preprocessing used for evaluation and feature caching."""
    return transforms.Compose([
        transforms.Resize(input_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
        transforms.Normalize(CLIP_MEAN, CLIP_STD),
    ])


def get_clip_train_transform(input_size=224, use_augmentation=False):
    """CLIP preprocessing for Phase 1.

    Augmentation is explicit and opt-in. Feature extraction never reuses this
    transform, preventing random cached features.
    """
    if not use_augmentation:
        return get_clip_eval_transform(input_size)
    return transforms.Compose([
        transforms.RandomResizedCrop(
            input_size,
            scale=(0.8, 1.0),
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CLIP_MEAN, CLIP_STD),
    ])


def _to_pil(img):
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    return Image.fromarray(img).convert("RGB")


class ArrayNoisyDataset(Dataset):
    """CIFAR images paired with the labels used by their data split."""

    def __init__(self, images, labels, transform):
        self.images = images
        self.labels = np.asarray(labels, dtype=np.int64)
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.transform(_to_pil(self.images[idx])), int(self.labels[idx])


@dataclass
class DatasetBundle:
    name: str
    num_classes: int
    train_dataset: Dataset
    test_dataset: Dataset
    noisy_labels: np.ndarray
    is_noise: np.ndarray
    # Deterministic copy of the training set used only for cached features.
    feature_dataset: Optional[Dataset] = None
    # Human-readable name for the evaluation split (test).
    eval_name: str = "test"


NOISE_CACHE_VERSION = 2


def _noise_cache_metadata(dataset_id, seed, num_classes, n_samples, **kwargs):
    return {
        "version": NOISE_CACHE_VERSION,
        "dataset_id": str(dataset_id),
        "seed": int(seed),
        "num_classes": int(num_classes),
        "n_samples": int(n_samples),
        **kwargs,
    }


def _load_validated_noise_cache(path, expected):
    if not path or not os.path.exists(path):
        return None
    with np.load(path, allow_pickle=False) as data:
        if "metadata_json" not in data.files:
            return None
        cached = json.loads(str(data["metadata_json"].item()))
        if cached != expected:
            print(f"[Noise] Ignoring stale cache with mismatched metadata: {path}")
            return None
        return {key: data[key] for key in data.files if key != "metadata_json"}


def _save_noise_cache(path, metadata, **arrays):
    with tempfile.NamedTemporaryFile(dir=os.path.dirname(path), suffix=".npz", delete=False) as handle:
        temporary_path = handle.name
    try:
        np.savez(temporary_path, metadata_json=np.array(json.dumps(metadata, sort_keys=True)), **arrays)
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)


def add_pdl_noise(images, labels, noise_rate, num_classes=None, device="cuda", seed=42,
                  cache_dir=None, dataset_id="dataset"):
    """Generate Part-Dependent Label Noise with validated caching."""
    num_classes = int(num_classes or labels.max() + 1)
    noise_rate = float(noise_rate)
    rng = np.random.default_rng(seed)
    print(f"[Noise] PDL tau={noise_rate:.2f}")
    metadata = _noise_cache_metadata(
        dataset_id, seed, num_classes, len(labels), noise_type="PDL",
        noise_rate=noise_rate, normalization="cifar_dataset_stats",
    )
    cache_path = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(
            cache_dir,
            f"pdl_v{NOISE_CACHE_VERSION}_{dataset_id}_rate{int(noise_rate*100)}_"
            f"seed{seed}_C{num_classes}_N{len(labels)}.npz",
        )
        cached = _load_validated_noise_cache(cache_path, metadata)
        if cached is not None:
            print(f"[Noise] Loading validated PDL labels: {cache_path}")
            return cached["noisy_labels"].astype(np.int64), cached["is_noise"].astype(np.int64)

    std = 0.1
    flip_distribution = stats.truncnorm(
        (0 - noise_rate) / std, (1 - noise_rate) / std,
        loc=noise_rate, scale=std,
    )
    per_sample_rate = flip_distribution.rvs(len(labels), random_state=rng)
    transform = get_idn_pdl_transform(num_classes)
    feature_size = int(np.prod(images.shape[1:]))
    projection = torch.as_tensor(
        rng.standard_normal((num_classes, feature_size, num_classes)),
        dtype=torch.float32,
        device=device,
    )
    noisy = labels.copy().astype(np.int64)
    for index in tqdm(range(len(labels)), desc="  PDL", leave=False):
        feature = transform(Image.fromarray(images[index])).to(device).reshape(1, -1)
        true_label = int(labels[index])
        logits = feature.matmul(projection[true_label]).squeeze(0)
        logits[true_label] = -float("inf")
        wrong_class_probability = torch.softmax(logits, dim=0)
        probability = per_sample_rate[index] * wrong_class_probability
        probability[true_label] += 1.0 - per_sample_rate[index]
        noisy[index] = rng.choice(num_classes, p=probability.cpu().numpy())
    del projection
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    is_noise = (noisy != labels).astype(np.int64)
    print(f"[Noise] PDL actual={is_noise.mean():.4f}")
    if cache_path:
        _save_noise_cache(
            cache_path,
            metadata,
            noisy_labels=noisy,
            is_noise=is_noise,
        )
        print(f"[Noise] Saved PDL labels: {cache_path}")
    return noisy, is_noise


class _CBLAuxiliaryDataset(Dataset):
    def __init__(self, images, labels, transform):
        self.images = images
        self.labels = np.asarray(labels, dtype=np.int64)
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.transform(self.images[index]), int(self.labels[index]), int(index)


def add_cbl_noise(images, labels, noise_rate, num_classes=None, device="cuda", seed=42,
                  train_epochs=100, img_size=64, cache_dir=None, dataset_id="dataset"):
    """Generate Classification-Based Label Noise without materializing all images."""
    import torchvision.models as tvmodels

    num_classes = int(num_classes or labels.max() + 1)
    noise_rate = float(noise_rate)
    print(f"[Noise] CBL tau={noise_rate:.2f}, auxiliary ResNet-18 epochs={train_epochs}")
    metadata = _noise_cache_metadata(
        dataset_id, seed, num_classes, len(labels), noise_type="CBL-candidates",
        train_epochs=int(train_epochs), img_size=int(img_size),
        normalization="cifar_dataset_stats", architecture="resnet18",
    )
    cache_path = None
    candidates = None
    candidate_scores = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(
            cache_dir,
            f"cbl_v{NOISE_CACHE_VERSION}_candidates_{dataset_id}_seed{seed}_"
            f"C{num_classes}_N{len(labels)}_ep{train_epochs}_s{img_size}.npz",
        )
        cached = _load_validated_noise_cache(cache_path, metadata)
        if cached is not None:
            print(f"[Noise] Loading validated CBL candidates: {cache_path}")
            candidates = cached["candidates"].astype(np.int64)
            candidate_scores = cached["candidate_scores"].astype(np.float32)

    if candidates is None:
        print("[Noise] Training CBL auxiliary ResNet-18 ...")
        torch_device = torch.device(device)
        cuda_devices = []
        if torch_device.type == "cuda":
            cuda_devices = [torch_device.index if torch_device.index is not None else torch.cuda.current_device()]
        # Keep classifier initialization independent of the CBL cache state.
        with torch.random.fork_rng(devices=cuda_devices):
            torch.random.default_generator.manual_seed(seed)
            if cuda_devices:
                with torch.cuda.device(cuda_devices[0]):
                    torch.cuda.manual_seed(seed)
            transform = get_idn_cbl_transform(num_classes, img_size)
            auxiliary_dataset = _CBLAuxiliaryDataset(images, labels, transform)
            train_loader = torch.utils.data.DataLoader(
                auxiliary_dataset,
                batch_size=128,
                shuffle=True,
                num_workers=4,
                pin_memory=torch.cuda.is_available(),
                generator=torch.Generator().manual_seed(seed),
            )
            eval_loader = torch.utils.data.DataLoader(
                auxiliary_dataset,
                batch_size=256,
                shuffle=False,
                num_workers=4,
                pin_memory=torch.cuda.is_available(),
            )
            model = tvmodels.resnet18(weights=None)
            model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
            model = model.to(device)
            optimizer = torch.optim.SGD(
                model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4
            )
            criterion = torch.nn.CrossEntropyLoss()
            prediction_sum = torch.zeros(len(labels), num_classes, dtype=torch.float32)
            for _ in tqdm(range(train_epochs), desc="  CBL ResNet", leave=False):
                model.train()
                for batch_images, batch_labels, _ in train_loader:
                    batch_images = batch_images.to(device, non_blocking=True)
                    batch_labels = batch_labels.to(device, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    loss = criterion(model(batch_images), batch_labels)
                    loss.backward()
                    optimizer.step()
                model.eval()
                with torch.no_grad():
                    for batch_images, _, indices in eval_loader:
                        probabilities = torch.softmax(
                            model(batch_images.to(device, non_blocking=True)), dim=1
                        ).cpu()
                        prediction_sum[indices] += probabilities

            scores = prediction_sum / float(train_epochs)
            true_indices = torch.as_tensor(labels, dtype=torch.long)
            scores[torch.arange(len(labels)), true_indices] = -1.0
            candidate_scores_tensor, candidate_tensor = scores.max(dim=1)
            candidates = candidate_tensor.numpy().astype(np.int64)
            candidate_scores = candidate_scores_tensor.numpy().astype(np.float32)
        if cache_path:
            _save_noise_cache(
                cache_path,
                metadata,
                candidates=candidates,
                candidate_scores=candidate_scores,
            )
            print(f"[Noise] Saved CBL candidates: {cache_path}")
        del model, prediction_sum, scores
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # CBL flips exactly the requested fraction of highest-confusion instances.
    n_flip = int(round(len(labels) * noise_rate))
    flip_indices = np.argsort(candidate_scores)[::-1][:n_flip]
    noisy = labels.copy().astype(np.int64)
    noisy[flip_indices] = candidates[flip_indices]
    is_noise = (noisy != labels).astype(np.int64)
    print(f"[Noise] CBL actual={is_noise.mean():.4f}")
    return noisy, is_noise


def _load_cifar_base(name, root):
    if name == "cifar10":
        train = datasets.CIFAR10(root=root, train=True, download=True)
        test = datasets.CIFAR10(root=root, train=False, download=True)
        num_classes = 10
    elif name == "cifar100":
        train = datasets.CIFAR100(root=root, train=True, download=True)
        test = datasets.CIFAR100(root=root, train=False, download=True)
        num_classes = 100
    else:
        raise ValueError(name)
    images = np.asarray(train.data)
    clean_labels = np.asarray(train.targets, dtype=np.int64)
    test_images = np.asarray(test.data)
    test_labels = np.asarray(test.targets, dtype=np.int64)
    return images, clean_labels, test_images, test_labels, num_classes


def build_dataset(cfg, seed=42, device="cuda"):
    dcfg = cfg.get("dataset", {})
    ncfg = cfg.get("noise", {})
    name = str(dcfg.get("name", "")).lower()
    root = dcfg.get("data_root", "./data")
    input_size = int(dcfg.get("input_size", 224))
    train_transform = get_clip_train_transform(
        input_size, use_augmentation=bool(dcfg.get("train_augmentation", False))
    )
    eval_transform = get_clip_eval_transform(input_size)

    if name not in {"cifar10", "cifar100"}:
        raise ValueError(f"Unsupported dataset: {name}")

    images, clean_labels, test_images, test_labels, num_classes = _load_cifar_base(name, root)
    noise_type = str(ncfg.get("type", "none")).lower()
    rate = ncfg.get("rate", None)
    noise_cache_dir = dcfg.get("noise_cache_dir") or os.path.join(root, ".garden_noise_cache")
    if noise_type == "pdl":
        noisy_labels, is_noise = add_pdl_noise(
            images, clean_labels, rate, num_classes, device, seed,
            cache_dir=noise_cache_dir, dataset_id=name,
        )
    elif noise_type == "cbl":
        noisy_labels, is_noise = add_cbl_noise(
            images, clean_labels, rate, num_classes, device, seed,
            train_epochs=int(ncfg.get("cbl_epochs", 100)),
            img_size=int(ncfg.get("cbl_img_size", 64)),
            cache_dir=noise_cache_dir, dataset_id=name,
        )
    else:
        raise ValueError(f"Unknown synthetic noise type: {noise_type}. Use PDL or CBL.")
    train_ds = ArrayNoisyDataset(images, noisy_labels, train_transform)
    feature_ds = ArrayNoisyDataset(images, noisy_labels, eval_transform)
    test_ds = ArrayNoisyDataset(test_images, test_labels, eval_transform)
    return DatasetBundle(
        name, num_classes, train_ds, test_ds, noisy_labels, is_noise,
        feature_dataset=feature_ds, eval_name="test",
    )

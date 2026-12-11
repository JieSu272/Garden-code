"""Shared utilities for reproducible GARDEN experiments."""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch.

    Deterministic cuDNN settings help reproduce training runs with the same seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    else:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False


def make_generator(seed: int) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return {} if data is None else data


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if torch.is_tensor(obj):
        return obj.detach().cpu().tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def save_json(obj: Any, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False, default=_json_default)


def stable_hash(obj: Any, length: Optional[int] = None) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=_json_default).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return digest if length is None else digest[:length]


def sha256_file(path: str, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def safe_torch_load(path: str, map_location: Any = "cpu") -> Any:
    """Load trusted local checkpoints without the noisy FutureWarning.

    Older PyTorch releases do not support ``weights_only``; the fallback keeps
    compatibility with those installations.
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def make_output_dir(cfg: Dict[str, Any], seed: int, suffix: str = "") -> str:
    exp = cfg.get("experiment", {})
    dataset = cfg.get("dataset", {}).get("name", "dataset")
    noise = cfg.get("noise", {})
    noise_type = noise.get("type", "real")
    rate = noise.get("rate", None)
    rate_str = "real" if rate is None else f"{int(float(rate) * 100)}"
    name = exp.get("name", f"{dataset}_{noise_type}_{rate_str}")
    root = exp.get("output_root", "results")
    out_dir = Path(root) / f"{name}/seed{seed}{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    return str(out_dir)


def copy_config(config_path: Optional[str], out_dir: str) -> None:
    if config_path is not None:
        shutil.copy2(config_path, os.path.join(out_dir, "config.yaml"))


def write_csv_rows(rows: Any, path: str) -> None:
    import pandas as pd

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def device_from_arg(device_arg: str) -> str:
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device_arg.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device '{device_arg}', but CUDA is unavailable.")
    return device_arg

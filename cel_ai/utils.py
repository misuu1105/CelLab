"""Shared torch utilities for the Lab 11 models: device, seeding, checkpoints, timing.

This module needs the optional `[ai]` extra (torch). `cel_ai/__init__.py` does
not import it, so the rest of `cel_ai` (rule sets, dataset generation) keeps
working without torch.
"""

from __future__ import annotations

import os
import random
import subprocess
import time
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import torch
from torch import nn

CHECKPOINT_FORMAT = 1

M = TypeVar("M", bound=nn.Module)


def get_device(prefer: str | None = None) -> torch.device:
    """Pick the compute device: `prefer` if given, else mps -> cuda -> cpu.

    `CELLAB_DEVICE` in the environment overrides the automatic choice.
    """
    choice = prefer or os.environ.get("CELLAB_DEVICE")
    if choice:
        return torch.device(choice)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy and torch (all devices).

    `deterministic=True` also asks torch for deterministic kernels; ops without
    one then raise instead of silently varying.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA and MPS generators
    if deterministic:
        torch.use_deterministic_algorithms(True)


def git_commit(cwd: Path | str | None = None) -> str:
    """Current HEAD hash, or "unknown" outside a git checkout."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd or Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _plain(obj: Any) -> Any:
    """Convert NumPy scalars/arrays and tuples to plain Python, so the payload
    loads with `torch.load(weights_only=True)`."""
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_checkpoint(
    path: Path | str,
    model: nn.Module,
    config: dict[str, Any],
    metrics: dict[str, Any] | None = None,
    dataset_version: str | None = None,
    half: bool = False,
) -> Path:
    """Write state_dict + config + metrics + dataset version + git hash.

    `config` must hold the constructor kwargs of the model so `load_checkpoint`
    can rebuild it. Tensors are moved to CPU so the file loads on any device.
    `half=True` stores floating-point tensors as float16 (half the file size);
    `load_checkpoint` casts them back to the model's dtype on load.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": CHECKPOINT_FORMAT,
        "model_class": type(model).__name__,
        "state_dict": {
            k: (v.detach().cpu().half() if half and v.is_floating_point() else v.detach().cpu())
            for k, v in model.state_dict().items()
        },
        "config": _plain(dict(config)),
        "metrics": _plain(dict(metrics or {})),
        "dataset_version": dataset_version,
        "git_commit": git_commit(),
        "torch_version": str(torch.__version__),  # TorchVersion isn't weights_only-safe
    }
    torch.save(payload, path)
    return path


def load_checkpoint(
    path: Path | str,
    model_cls: type[M],
    device: torch.device | str | None = None,
) -> tuple[M, dict[str, Any]]:
    """Rebuild `model_cls(**config)`, load its weights, return (model in eval mode, payload)."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: unsupported checkpoint format {payload.get('format')!r}")
    if payload["model_class"] != model_cls.__name__:
        raise TypeError(f"{path}: checkpoint is a {payload['model_class']}, not {model_cls.__name__}")
    model = model_cls(**payload["config"])
    model.load_state_dict(payload["state_dict"])
    model.to(device if device is not None else get_device())
    model.eval()
    return model, payload


class Timer:
    """Wall-clock timer: `with Timer() as t: ...; t.seconds`.

    Pass `sync=device` to wait for queued GPU/MPS work before reading the clock,
    so model timings are comparable to the (synchronous) oracle.
    """

    def __init__(self, sync: torch.device | str | None = None) -> None:
        self.sync = torch.device(sync) if sync is not None else None
        self.seconds = 0.0
        self._start = 0.0

    def _synchronize(self) -> None:
        if self.sync is None:
            return
        if self.sync.type == "cuda":
            torch.cuda.synchronize(self.sync)
        elif self.sync.type == "mps":
            torch.mps.synchronize()

    def __enter__(self) -> Timer:
        self._synchronize()
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self._synchronize()
        self.seconds = time.perf_counter() - self._start


__all__ = [
    "CHECKPOINT_FORMAT",
    "Timer",
    "get_device",
    "git_commit",
    "load_checkpoint",
    "save_checkpoint",
    "seed_everything",
]

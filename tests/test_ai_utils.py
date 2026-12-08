"""Tests for cel_ai.utils (needs the optional [ai] extra) and the torch-free package root."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from cel_ai.utils import (  # noqa: E402
    Timer,
    get_device,
    git_commit,
    load_checkpoint,
    save_checkpoint,
    seed_everything,
)


class TinyNet(nn.Module):
    def __init__(self, width: int = 4, layers: list[int] | None = None) -> None:
        super().__init__()
        self.width = width
        self.layers = layers or [width]
        self.lin = nn.Linear(width, self.layers[-1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x)


def test_package_root_does_not_import_torch():
    code = "import sys, cel_ai; print('torch' in sys.modules)"
    root = Path(__file__).resolve().parents[1]
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "False"


def test_get_device_override():
    assert get_device("cpu").type == "cpu"
    assert get_device().type in {"mps", "cuda", "cpu"}


def test_seed_everything_reproducible():
    seed_everything(123)
    a = (torch.rand(5), np.random.rand(3))
    seed_everything(123)
    b = (torch.rand(5), np.random.rand(3))
    assert torch.equal(a[0], b[0])
    assert np.array_equal(a[1], b[1])


def test_checkpoint_round_trip(tmp_path):
    seed_everything(0)
    model = TinyNet(width=6, layers=[6, 3])
    config = {"width": 6, "layers": (6, 3)}
    metrics = {"acc": np.float32(0.875), "per_class": np.array([1, 2]), "n": np.int64(7)}
    path = save_checkpoint(tmp_path / "m.pt", model, config, metrics, dataset_version="lab11_v2")

    loaded, payload = load_checkpoint(path, TinyNet, device="cpu")
    assert not loaded.training
    for k, v in model.state_dict().items():
        assert torch.equal(v, loaded.state_dict()[k])
    x = torch.randn(2, 6)
    assert torch.allclose(model(x), loaded(x))
    assert payload["config"] == {"width": 6, "layers": [6, 3]}
    assert payload["metrics"] == {"acc": 0.875, "per_class": [1, 2], "n": 7}
    assert payload["dataset_version"] == "lab11_v2"
    assert payload["git_commit"] == git_commit()
    assert payload["model_class"] == "TinyNet"


def test_load_checkpoint_rejects_wrong_class(tmp_path):
    class Other(TinyNet):
        pass

    path = save_checkpoint(tmp_path / "m.pt", TinyNet(), {"width": 4})
    with pytest.raises(TypeError):
        load_checkpoint(path, Other, device="cpu")


def test_timer_measures():
    with Timer(sync="cpu") as t:
        sum(range(10_000))
    assert t.seconds > 0

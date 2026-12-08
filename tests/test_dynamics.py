"""Step-5 checks: DynamicsNet shapes, boundary padding, consistency of `predict`, fp16 checkpoints."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cel_ai.dataset import REGIMES  # noqa: E402
from cel_ai.evaluation import dynamics_metrics, f1_binary, macro_f1  # noqa: E402
from cel_ai.models.dynamics import PERIOD_CLASSES, PERIOD_OTHER, DynamicsNet, pad_features, period_class  # noqa: E402
from cel_ai.models.stepper import pad_boundary  # noqa: E402
from cel_ai.rule_embedding import C_MAX, LANGTON_DIM, rule_embedding  # noqa: E402
from cel_ai.torch_data import K_WARMUP, one_hot  # noqa: E402
from cel_ai.utils import load_checkpoint, save_checkpoint  # noqa: E402
from cel_core.spec import LifeLikeSpec  # noqa: E402


def _clause_batch(b: int = 4, stochastic: bool = False) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    k = torch.tensor([1, 2, 3, 4][:b])
    frames = torch.randint(0, 2, (b, K_WARMUP, 8, 8), generator=g, dtype=torch.uint8)
    mask = torch.arange(K_WARMUP)[None] < k[:, None]
    frames[~mask] = 0
    rule = torch.from_numpy(rule_embedding(LifeLikeSpec())).expand(b, -1).clone()
    return {
        "frames": frames,
        "frame_mask": mask,
        "rule": rule,
        "boundary": torch.tensor([0, 1, 2, 0][:b]),
        "fixed_state": torch.tensor([0, 1, 0, 0][:b]),
        "stochastic": torch.full((b,), stochastic),
    }


def test_pad_features_matches_count_conv_padding() -> None:
    x = one_hot(torch.randint(0, 3, (3, 5, 6)), C_MAX)
    bnd = torch.tensor([0, 1, 2])
    fixed = torch.tensor([2, 2, 2])
    fill = torch.nn.functional.one_hot(fixed, C_MAX).float()
    assert torch.equal(pad_features(x, bnd, fill), pad_boundary(x, bnd, fixed))


def test_period_class() -> None:
    L = torch.tensor([-1, 1, 2, 7, 32, 792])
    got = period_class(L).tolist()
    assert got == [PERIOD_OTHER, 0, 1, PERIOD_OTHER, PERIOD_CLASSES.index(32), PERIOD_OTHER]


@pytest.mark.parametrize("stochastic", [False, True])
def test_dynamics_forward_and_consistent_predict(stochastic: bool) -> None:
    torch.manual_seed(0)
    model = DynamicsNet(width=16, n_blocks=1, d_model=16, d_rule=16, encoder_layers=1, d_head=32)
    batch = _clause_batch(stochastic=stochastic)
    out = model(batch)
    assert out["regime"].shape == (4, len(REGIMES))
    assert out["log_t"].shape == (4,)
    assert out["embed"].shape == (4, model.embed_dim)
    p = model.predict(batch)
    regime = p["regime"]
    if stochastic:
        assert (regime == REGIMES.index("stochastic_no_exact_cycle")).all()
        assert (p["T"] == -1).all() and (p["L"] == -1).all()
    else:
        assert (regime != REGIMES.index("stochastic_no_exact_cycle")).all()
        fixed = regime == 0
        assert torch.equal(p["stable"], fixed)
        assert ((p["L"] == 1) == fixed).all()
        assert torch.equal(p["t_stable"][fixed], p["T"][fixed] + 1)
        assert (p["L"][regime == 1] > 1).all()


def test_langton_dynamics_forward() -> None:
    model = DynamicsNet(family="agent", width=16, n_blocks=1, d_rule=16, d_head=32)
    b = 2
    rule = torch.zeros(b, LANGTON_DIM)
    rule[:, 0] = rule[:, 5] = 1  # colour 0 -> R, colour 1 -> L
    rule[:, 64] = 1  # wrap
    ants = torch.tensor([[[1, 2, 0]] * K_WARMUP] * b)
    batch = {
        "frames": torch.zeros(b, K_WARMUP, 8, 8, dtype=torch.uint8),
        "frame_mask": torch.ones(b, K_WARMUP, dtype=torch.bool),
        "ants": ants,
        "rule": rule,
        "stochastic": torch.zeros(b, dtype=torch.bool),
    }
    out = model(batch)
    assert out["regime"].shape == (b, len(REGIMES))


def test_half_checkpoint_round_trip(tmp_path) -> None:
    torch.manual_seed(0)
    model = DynamicsNet(width=16, n_blocks=1, d_model=16, d_rule=16, encoder_layers=1, d_head=32)
    path = save_checkpoint(tmp_path / "m.pt", model, model.config, {"x": 1}, "test", half=True)
    loaded, payload = load_checkpoint(path, DynamicsNet, device="cpu")
    assert all(v.dtype != torch.float32 for v in payload["state_dict"].values() if v.is_floating_point())
    assert all(p.dtype == torch.float32 for p in loaded.parameters())
    batch = _clause_batch()
    model.eval()
    assert torch.allclose(model(batch)["regime"], loaded(batch)["regime"], atol=1e-2)


def test_metric_helpers() -> None:
    assert f1_binary(np.array([1, 0, 1]), np.array([1, 0, 0])) == pytest.approx(2 / 3)
    assert macro_f1(np.array([0, 1, 1]), np.array([0, 1, 0]), range(4)) == pytest.approx((2 / 3 + 2 / 3) / 2)
    rows = {
        "true_regime": np.array([0, 1]),
        "pred_regime": np.array([0, 1]),
        "true_T": np.array([3, 5]),
        "pred_T": np.array([3, 5]),
        "raw_log_t": np.log1p(np.array([3.0, 5.0])),
        "true_L": np.array([1, 2]),
        "pred_L": np.array([1, 2]),
        "true_stable": np.array([True, False]),
        "pred_stable": np.array([True, False]),
        "true_t_stable": np.array([4, -1]),
        "pred_t_stable": np.array([4, -1]),
        "has_cycle": np.array([True, True]),
    }
    m = dynamics_metrics(rows, np.ones(2, bool))
    assert m["regime_acc"] == 1 and m["period_top1"] == 1 and m["T_mae"] == pytest.approx(0) and m["t_stable_mae"] == 0

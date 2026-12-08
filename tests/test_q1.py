"""Step-6 checks: N reduction, rollout mechanics (with an exact stub stepper), JumpNet shapes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cel_ai.models.jump import JumpNet  # noqa: E402
from cel_ai.models.stepper import ClauseStepper, neighbor_counts  # noqa: E402
from cel_ai.q1 import Q1Pipeline, reduce_n  # noqa: E402
from cel_ai.rule_embedding import C_MAX, rule_embedding  # noqa: E402
from cel_ai.torch_data import K_WARMUP, one_hot  # noqa: E402
from cel_core.engine import SimulationEngine  # noqa: E402
from cel_core.spec import LifeLikeSpec  # noqa: E402
from cel_core.types import WorldState  # noqa: E402

MODELS = Path(__file__).resolve().parents[1] / "models"


def test_reduce_n() -> None:
    n = torch.tensor([10, 3, 1000, 5, 7])
    k = torch.tensor([4, 4, 1, 4, 4])
    has = torch.tensor([True, True, True, False, True])
    T = torch.tensor([2, 2, 0, -1, 0])
    L = torch.tensor([3, 3, 1, -1, 4])
    got = reduce_n(n, k, has, T, L).tolist()
    # 10 -> 2 + 8 % 3 = 4; 3 -> 2 + 1 % 3 = 3; 1000 with L=1, T=0 -> 0 lifted to >= k-1 = 0;
    # no cycle -> unchanged; 7 -> 0 + 7 % 4 = 3 (>= k - 1 = 3)
    assert got == [4, 3, 0, 5, 3]


class ExactLife(torch.nn.Module):
    """Stub stepper with the ClauseStepper call signature that computes Game of Life exactly."""

    def forward(self, state, rule, num_states, boundary, neighborhood, fixed_state):  # noqa: ANN001
        x = one_hot(state, C_MAX)
        live = neighbor_counts(x, boundary, neighborhood, fixed_state)[:, 1]
        alive = state == 1
        nxt = ((~alive) & (live == 3)) | (alive & ((live == 2) | (live == 3)))
        return one_hot(nxt.long(), C_MAX) * 20.0


def _life_batch(ns: list[int], k: int = 2) -> tuple[dict[str, torch.Tensor], list[np.ndarray]]:
    rng = np.random.default_rng(0)
    spec = LifeLikeSpec()
    b = len(ns)
    frames = np.zeros((b, K_WARMUP, 8, 8), np.uint8)
    truth = []
    for i, n in enumerate(ns):
        g0 = (rng.random((8, 8)) < 0.4).astype(np.uint8)
        eng = SimulationEngine(spec, WorldState(grid=g0))
        for t in range(k):
            frames[i, t] = eng.state_at(t).grid
        truth.append(eng.state_at(n).grid)
    batch = {
        "frames": torch.from_numpy(frames),
        "frame_mask": torch.arange(K_WARMUP)[None].expand(b, -1) < k,
        "k": torch.full((b,), k),
        "n": torch.tensor(ns),
        "rule": torch.from_numpy(rule_embedding(spec)).expand(b, -1).clone(),
        "num_states": torch.full((b,), 2),
        "boundary": torch.zeros(b, dtype=torch.long),
        "neighborhood": torch.zeros(b, dtype=torch.long),
        "fixed_state": torch.zeros(b, dtype=torch.long),
        "stochastic": torch.zeros(b, dtype=torch.bool),
    }
    return batch, truth


def test_rollout_with_exact_stepper_matches_oracle() -> None:
    ns = [0, 1, 2, 5, 17]
    batch, truth = _life_batch(ns)
    pipe = Q1Pipeline(ExactLife(), None, device="cpu", use_dynamics=False)
    res = pipe.predict_batch(batch)
    for i in range(len(ns)):
        np.testing.assert_array_equal(res.state[i].numpy(), truth[i])
    assert res.steps.tolist() == [0, 0, 1, 4, 16]
    assert not res.unsure.any()


def test_rollout_cap_flags_unsure() -> None:
    batch, _ = _life_batch([50])
    res = Q1Pipeline(ExactLife(), None, device="cpu", use_dynamics=False, max_rollout=10).predict_batch(batch)
    assert bool(res.unsure[0]) and int(res.steps[0]) == 10


def test_stochastic_rollout_gives_probabilities() -> None:
    class Coin(torch.nn.Module):
        def forward(self, state, rule, num_states, boundary, neighborhood, fixed_state):  # noqa: ANN001
            logits = torch.full((state.shape[0], C_MAX, *state.shape[1:]), -1e4)
            logits[:, :2] = 0.0  # 50/50 between states 0 and 1
            return logits

    batch, _ = _life_batch([3, 3])
    batch["stochastic"][:] = True
    res = Q1Pipeline(Coin(), None, device="cpu", use_dynamics=False, mc_samples=64).predict_batch(batch)
    p1 = res.probs[:, 1].mean().item()
    assert 0.4 < p1 < 0.6
    assert torch.allclose(res.probs.sum(1), torch.ones(2, 8, 8))


def test_jumpnet_shapes() -> None:
    batch, _ = _life_batch([5, 9])
    model = JumpNet(width=16, d_model=16, d_rule=16, encoder_layers=1)
    logits, ant = model(batch)
    assert logits.shape == (2, C_MAX, 8, 8) and ant is None
    assert (logits[:, 2:] < -1e3).all()


@pytest.mark.skipif(not (MODELS / "stepper_clause.pt").exists(), reason="trained stepper checkpoint missing")
def test_trained_stepper_rollout_on_life() -> None:
    from cel_ai.utils import load_checkpoint

    stepper, _ = load_checkpoint(MODELS / "stepper_clause.pt", ClauseStepper, device="cpu")
    batch, truth = _life_batch([1, 3, 8])
    res = Q1Pipeline(stepper, None, device="cpu", use_dynamics=False).predict_batch(batch)
    for i in range(3):
        np.testing.assert_array_equal(res.state[i].numpy(), truth[i])


class _FixedDynamics(torch.nn.Module):
    """Stub dynamics model that predicts the given (T, L) cycle for every item."""

    def __init__(self, T: list[int], L: list[int]) -> None:
        super().__init__()
        self.T, self.L = torch.tensor(T), torch.tensor(L)

    def predict(self, b):  # noqa: ANN001
        n = len(self.T)
        return {"regime": torch.ones(n, dtype=torch.long), "T": self.T, "L": self.L, "has_cycle": torch.ones(n, dtype=torch.bool)}


def _true_cycle(g0: np.ndarray, limit: int = 400) -> tuple[int, int]:
    eng = SimulationEngine(LifeLikeSpec(), WorldState(grid=g0))
    seen: dict[bytes, int] = {}
    for t in range(limit):
        key = eng.state_at(t).grid.tobytes()
        if key in seen:
            return seen[key], t - seen[key]
        seen[key] = t
    raise AssertionError("no cycle within limit")


def test_check_cycles_refines_transient_with_predicted_period() -> None:
    batch, truth = _life_batch([300, 300])
    T, L = _true_cycle(batch["frames"][0, 0].numpy())
    for key in ("frames", "rule"):
        batch[key][1] = batch[key][0]
    truth[1] = truth[0]
    assert T >= 1
    # item 0: the true cycle; item 1: T underestimated by one, the right period
    pipe = Q1Pipeline(ExactLife(), _FixedDynamics([T, T - 1], [L, L]), device="cpu")
    res = pipe.predict_batch(batch)
    assert res.cycle_verified.tolist() == [True, True]
    assert res.T.tolist() == [T, T]
    for i in range(2):
        np.testing.assert_array_equal(res.state[i].numpy(), truth[i])
    assert int(res.steps.max()) < 300 - 1  # both reduced, no full rollout


class _Counter(torch.nn.Module):
    """Stub stepper: every cell goes s -> s + 1 mod 16, so the true period is 16."""

    def forward(self, state, rule, num_states, boundary, neighborhood, fixed_state):  # noqa: ANN001
        return one_hot((state + 1) % C_MAX, C_MAX) * 20.0


def test_check_cycles_drops_a_period_that_never_closes() -> None:
    batch, _ = _life_batch([500, 500])
    pipe = Q1Pipeline(_Counter(), _FixedDynamics([0, 0], [3, 16]), device="cpu")
    res = pipe.predict_batch(batch)
    assert res.cycle_verified.tolist() == [False, True]
    assert int(res.steps[0]) == 500 - 1  # period 3 rejected: full rollout
    exp = (batch["frames"][1, 1].long() + 500 - 1) % C_MAX  # rolled from the last warmup frame (k=2)
    np.testing.assert_array_equal(res.state[1].numpy(), exp.numpy())

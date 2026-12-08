"""Step-7/8 checks: population features, CountsModel shapes, and the Q3 rollout matcher vs the oracle."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cel_ai.evaluation import auroc, balanced_accuracy  # noqa: E402
from cel_ai.models.counts import POP_DIM, CountsModel, gate_features, population_features  # noqa: E402
from cel_ai.models.dynamics import DynamicsNet  # noqa: E402
from cel_ai.q1 import Q1Pipeline  # noqa: E402
from cel_ai.q3 import rollout_occurs_batch  # noqa: E402
from cel_ai.rule_embedding import C_MAX  # noqa: E402
from cel_core.engine import SimulationEngine  # noqa: E402
from cel_core.oracle import AutomataOracle  # noqa: E402
from cel_core.spec import LifeLikeSpec  # noqa: E402
from cel_core.types import WorldState  # noqa: E402
from tests.test_q1 import ExactLife, _life_batch  # noqa: E402


def test_population_features() -> None:
    g = np.zeros((2, 6, 6), np.uint8)
    g[0, :2, :2] = 1  # one 2x2 cluster of state 1
    g[1, :2, :2] = 1
    g[1, 4, 4] = 1  # second cluster
    f = population_features(g, 2, 2)
    assert f.shape == (POP_DIM,)
    dens = f[: 4 * C_MAX].reshape(4, C_MAX)
    assert dens[0, 1] == pytest.approx(4 / 36) and dens[1, 1] == pytest.approx(5 / 36)
    assert dens[2:].sum() == 0  # padded frames
    delta = f[4 * C_MAX : 5 * C_MAX]
    assert delta[1] == pytest.approx(1 / 36)
    stats = f[5 * C_MAX :].reshape(4, C_MAX)
    assert stats[0, 1] == pytest.approx(2 / 36)  # two clusters of state 1 in the last frame
    assert stats[2, 1] == pytest.approx(4 / 36)  # largest cluster has 4 cells


def test_counts_model_shapes() -> None:
    batch, _ = _life_batch([3, 7])
    dyn = DynamicsNet(width=16, n_blocks=1, d_model=16, d_rule=16, encoder_layers=1, d_head=32)
    model = CountsModel(embed_dim=dyn.embed_dim, d_rule=16, d_hidden=32, gate_hidden=8)
    out = dyn.predict(batch)
    r, _, _ = dyn.encoder(batch["rule"])
    pop = torch.from_numpy(np.stack([population_features(batch["frames"][i, :2].numpy(), 2, 2) for i in range(2)]))
    logp = model.net(pop, out["embed"], r, batch)
    assert logp.shape == (2, C_MAX)
    assert torch.allclose(logp.exp().sum(1), torch.ones(2))
    assert (logp.exp()[:, 2:] < 1e-6).all()
    p = logp.exp()
    g = model.gate(gate_features(batch, out["regime_probs"], out["period_other_prob"], torch.zeros(2, dtype=torch.bool), p, p))
    assert g.shape == (2,) and ((g > 0) & (g < 1)).all()


def test_rollout_matcher_equals_oracle_with_exact_stepper() -> None:
    """With an exact stepper the matcher must reproduce AutomataOracle.occurs exactly."""
    ns = [0, 3, 10, 25, 40, 60]
    batch, _ = _life_batch(ns)
    rng = np.random.default_rng(1)
    pipe = Q1Pipeline(ExactLife(), None, device="cpu", use_dynamics=False)
    pats, want = [], []
    for i, n in enumerate(ns):
        g0 = batch["frames"][i, 0].numpy()
        eng = SimulationEngine(LifeLikeSpec(), WorldState(grid=g0))
        src = eng.state_at(int(rng.integers(0, n + 1))).grid
        y, x = rng.integers(0, 7, 2)
        pat = src[y : y + 2, x : x + 2].copy()
        if i % 2:  # half of them are random patterns that may not occur
            pat = rng.integers(0, 2, (2, 2)).astype(np.uint8)
        pats.append(pat)
        r = AutomataOracle(SimulationEngine(LifeLikeSpec(), WorldState(grid=g0))).occurs(pat, n)
        want.append((r.found, r.first_step if r.found else -1))
    batch["pattern"] = torch.from_numpy(np.stack(pats))
    res = rollout_occurs_batch(pipe, batch)
    got = list(zip(res["found"].tolist(), res["t_hit"].tolist()))
    assert got == want


def test_auroc_and_balanced_accuracy() -> None:
    y = np.array([0, 0, 1, 1])
    assert auroc(y, np.array([0.1, 0.4, 0.35, 0.8])) == pytest.approx(0.75)
    assert auroc(np.ones(3), np.zeros(3)) is None
    assert balanced_accuracy(y, np.array([0, 1, 1, 1])) == pytest.approx(0.75)

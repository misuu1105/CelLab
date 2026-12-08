"""Step-4 checks: the fixed count conv equals cel_core's neighbor_count, and tiny steppers overfit a batch."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cel_ai.canonical import to_clause_spec  # noqa: E402
from cel_ai.models.stepper import (  # noqa: E402
    ClauseStepper,
    LangtonStepper,
    ant_cell_target,
    ant_scores,
    ant_target_index,
    decode_ant,
    neighbor_counts,
)
from cel_ai.rule_embedding import _BOUNDARIES, _NEIGHBORHOODS, C_MAX, langton_embedding, rule_embedding  # noqa: E402
from cel_ai.torch_data import one_hot  # noqa: E402
from cel_core.grid import neighbor_count  # noqa: E402
from cel_core.rules import build_rule  # noqa: E402
from cel_core.spec import CustomRuleSpec, LangtonSpec, LifeLikeSpec, TransitionClause  # noqa: E402
from cel_core.types import Agent, Direction, WorldState  # noqa: E402


@pytest.mark.parametrize(
    ("boundary", "neighborhood"), list(itertools.product(range(len(_BOUNDARIES)), range(len(_NEIGHBORHOODS))))
)
@pytest.mark.parametrize("shape", [(7, 7), (5, 9)])
def test_count_conv_matches_neighbor_count(boundary: int, neighborhood: int, shape: tuple[int, int]) -> None:
    rng = np.random.default_rng(boundary * 10 + neighborhood)
    n_states = 5
    grids = rng.integers(0, n_states, size=(n_states, *shape), dtype=np.uint8)
    fixed = np.arange(n_states)  # every fixed_boundary_state value, one per grid
    b = len(grids)
    got = neighbor_counts(
        one_hot(torch.from_numpy(grids), C_MAX),
        torch.full((b,), boundary),
        torch.full((b,), neighborhood),
        torch.from_numpy(fixed),
    ).numpy()
    for i, g in enumerate(grids):
        for s in range(C_MAX):
            want = neighbor_count(
                g,
                state=s,
                neighborhood=_NEIGHBORHOODS[neighborhood],
                boundary=_BOUNDARIES[boundary],
                fixed_value=int(fixed[i]),
            )
            np.testing.assert_array_equal(got[i, s], want, err_msg=f"grid {i}, state {s}")


def test_count_conv_mixed_batch() -> None:
    """Per-sample boundary/neighbourhood selection inside one batch."""
    rng = np.random.default_rng(0)
    combos = list(itertools.product(range(3), range(2)))
    grids = rng.integers(0, 3, size=(len(combos), 6, 6), dtype=np.uint8)
    bnd = torch.tensor([c[0] for c in combos])
    nb = torch.tensor([c[1] for c in combos])
    fixed = torch.tensor([2] * len(combos))
    got = neighbor_counts(one_hot(torch.from_numpy(grids), C_MAX), bnd, nb, fixed).numpy()
    for i, (bi, ni) in enumerate(combos):
        for s in range(3):
            want = neighbor_count(grids[i], s, _NEIGHBORHOODS[ni], _BOUNDARIES[bi], fixed_value=2)
            np.testing.assert_array_equal(got[i, s], want)


def _clause_batch(seed: int = 0) -> dict[str, torch.Tensor]:
    specs = [
        LifeLikeSpec(),
        CustomRuleSpec(
            num_states=3,
            state_names=["a", "b", "c"],
            boundary="fixed",
            neighborhood="von_neumann",
            fixed_boundary_state=1,
            transitions=[
                TransitionClause(from_state=0, to_state=1, neighbor_state=1, min_neighbors=2),
                TransitionClause(from_state=1, to_state=2),
                TransitionClause(from_state=2, to_state=0, neighbor_state=0, min_neighbors=1, max_neighbors=3),
            ],
        ),
    ]
    rng = np.random.default_rng(seed)
    out: dict[str, list] = {k: [] for k in ("state", "next", "rule", "num_states", "boundary", "neighborhood", "fixed_state")}
    for i in range(8):
        spec = specs[i % 2]
        c = to_clause_spec(spec)
        g = rng.integers(0, c.num_states, size=(8, 8), dtype=np.uint8)
        nxt = build_rule(spec).step(WorldState(grid=g)).grid
        out["state"].append(torch.from_numpy(g))
        out["next"].append(torch.from_numpy(nxt))
        out["rule"].append(torch.from_numpy(rule_embedding(spec)))
        out["num_states"].append(torch.tensor(c.num_states))
        out["boundary"].append(torch.tensor(_BOUNDARIES.index(c.boundary)))
        out["neighborhood"].append(torch.tensor(_NEIGHBORHOODS.index(c.neighborhood)))
        out["fixed_state"].append(torch.tensor(c.fixed_boundary_state))
    return {k: torch.stack(v) for k, v in out.items()}


@pytest.mark.parametrize("cross_attn", [False, True])
def test_clause_stepper_overfits_one_batch(cross_attn: bool) -> None:
    torch.manual_seed(0)
    batch = _clause_batch()
    model = ClauseStepper(d_cell=32, d_hidden=64, n_blocks=2, d_model=32, d_rule=32, encoder_layers=1, cross_attn=cross_attn)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    target = batch["next"].long()
    for _ in range(300):
        logits = model.forward_batch(batch)
        loss = torch.nn.functional.cross_entropy(logits, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    acc = (model.forward_batch(batch).argmax(1) == target).float().mean().item()
    assert acc == 1.0, f"cell accuracy {acc:.4f}, loss {loss.item():.4f}"
    # masked states never win
    assert int(model.forward_batch(batch).argmax(1)[1::2].max()) < 3


def test_langton_stepper_overfits_one_batch() -> None:
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    states, nexts, ants, next_ants, rules, ns = [], [], [], [], [], []
    for i, turns in enumerate(["RL", "LLR", "RLUN", "RRL"] * 2):
        spec = LangtonSpec(num_states=len(turns), turn_rules=turns, border_policy="wrap")
        g = (rng.random((8, 8)) < 0.2).astype(np.uint8) * rng.integers(0, len(turns), (8, 8)).astype(np.uint8)
        a = Agent(y=int(rng.integers(8)), x=int(rng.integers(8)), direction=Direction(int(rng.integers(4))))
        nxt = build_rule(spec).step(WorldState(grid=g, agents=[a]))
        states.append(g)
        nexts.append(nxt.grid)
        ants.append([a.y, a.x, int(a.direction)])
        na = nxt.agents[0]
        next_ants.append([na.y, na.x, int(na.direction)])
        rules.append(langton_embedding(spec))
        ns.append(len(turns))
    state = torch.from_numpy(np.stack(states))
    nxt_t = torch.from_numpy(np.stack(nexts)).long()
    ant = torch.tensor(ants)
    next_ant = torch.tensor(next_ants)
    rule = torch.from_numpy(np.stack(rules))
    num_states = torch.tensor(ns)

    model = LangtonStepper(d=32, d_hidden=64, n_blocks=1, d_rule=32)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    cell_tgt = ant_cell_target(next_ant, 8, 8)
    flat_tgt = ant_target_index(next_ant, 8, 8)
    F = torch.nn.functional
    for _ in range(300):
        col, al = model(state, ant, rule, num_states)
        loss = F.cross_entropy(col, nxt_t) + F.cross_entropy(al, cell_tgt) + F.cross_entropy(ant_scores(al), flat_tgt)
        opt.zero_grad()
        loss.backward()
        opt.step()
    col, al = model(state, ant, rule, num_states)
    assert torch.equal(col.argmax(1), nxt_t)
    assert torch.equal(decode_ant(al), next_ant)

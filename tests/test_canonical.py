"""Tests for cel_ai.canonical and the family-aware rule embeddings (Lab 11 step 1)."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pytest

from cel_ai.canonical import permute_states, rule_family, to_clause_spec
from cel_ai.rule_catalog import curated_rules, lifelike_clauses
from cel_ai.rule_embedding import (
    LANGTON_DIM,
    langton_embedding,
    rule_embedding,
    rule_embedding_parts,
)
from cel_core import (
    CustomRuleSpec,
    ForestFireSpec,
    GenerationsSpec,
    LangtonSpec,
    LifeLikeSpec,
    SimulationEngine,
    WorldState,
)
from cel_core.init_world import random_grid
from cel_core.spec import BaseAutomatonSpec

BOUNDARIES = ("toroidal", "fixed", "reflective")


def _trajectory(spec: BaseAutomatonSpec, grid: np.ndarray, n: int) -> list[np.ndarray]:
    eng = SimulationEngine(spec, WorldState(grid=grid.copy()), store_history=False)
    return [eng.step().grid.copy() for _ in range(n)]


# ---------------------------------------------------------------- family


class _DummySpec(BaseAutomatonSpec):
    kind: Literal["dummy"] = "dummy"


def test_rule_family() -> None:
    assert rule_family(LifeLikeSpec()) == "clause"
    assert rule_family(GenerationsSpec()) == "clause"
    assert rule_family(ForestFireSpec()) == "clause"
    assert rule_family(CustomRuleSpec()) == "clause"
    assert rule_family(LangtonSpec()) == "agent"
    assert rule_family(_DummySpec()) is None


def test_to_clause_spec_rejects_other_families() -> None:
    with pytest.raises(TypeError):
        to_clause_spec(LangtonSpec())
    with pytest.raises(TypeError):
        to_clause_spec(_DummySpec())


def test_to_clause_spec_keeps_custom_and_metadata() -> None:
    custom = curated_rules()[0].spec
    assert to_clause_spec(custom) is custom
    ff = ForestFireSpec(
        p_growth=0.02, p_lightning=1e-3, seed=7, boundary="fixed", fixed_boundary_state=1,
        neighborhood="von_neumann", min_fire_neighbors=2,
    )
    c = to_clause_spec(ff)
    assert (c.boundary, c.neighborhood, c.fixed_boundary_state, c.seed) == (
        ff.boundary, ff.neighborhood, 1, 7,
    )
    assert c.state_names == ["EMPTY", "TREE", "FIRE"]
    assert [(t.from_state, t.to_state, t.neighbor_state, t.min_neighbors, t.probability)
            for t in c.transitions] == [
        (1, 2, 2, 2, 1.0), (1, 2, None, 0, 1e-3), (2, 0, None, 0, 1.0), (0, 1, None, 0, 0.02),
    ]
    assert c.is_stochastic == ff.is_stochastic


# ---------------------------------------------------------------- exact equivalence


def _bs(counts: set[int], nh: str) -> set[int]:
    """Drop counts the neighborhood can't reach (von Neumann has at most 4)."""
    return {c for c in counts if c <= (8 if nh == "moore" else 4)}


NATIVE_DETERMINISTIC = [
    ("life", lambda b, nh: LifeLikeSpec(birth={3}, survival={2, 3}, boundary=b, neighborhood=nh), {1: 0.35}),
    ("highlife", lambda b, nh: LifeLikeSpec(birth=_bs({3, 6}, nh), survival={2, 3}, boundary=b,
                                            neighborhood=nh), {1: 0.35}),
    ("seeds", lambda b, nh: LifeLikeSpec(birth={2}, survival=set(), boundary=b, neighborhood=nh), {1: 0.1}),
    ("brians_brain", lambda b, nh: GenerationsSpec(birth={2}, survival=set(), num_states=3,
                                                    boundary=b, neighborhood=nh), {1: 0.2, 2: 0.1}),
    ("star_wars", lambda b, nh: GenerationsSpec(birth={2}, survival=_bs({3, 4, 5}, nh), num_states=4,
                                                 boundary=b, neighborhood=nh), {1: 0.3, 2: 0.05, 3: 0.05}),
]


@pytest.mark.parametrize("neighborhood", ["moore", "von_neumann"])
@pytest.mark.parametrize("boundary", BOUNDARIES)
@pytest.mark.parametrize(("name", "make", "densities"), NATIVE_DETERMINISTIC, ids=[r[0] for r in NATIVE_DETERMINISTIC])
def test_clause_form_matches_native_exactly(name, make, densities, boundary: str, neighborhood: str) -> None:
    native = make(boundary, neighborhood)
    if boundary == "fixed":
        native = native.model_copy(update={"fixed_boundary_state": 1})
    clause = to_clause_spec(native)
    assert clause.fixed_boundary_state == native.fixed_boundary_state
    for seed in (0, 1):
        grid = random_grid((24, 24), densities, seed=seed)
        for t, (a, b) in enumerate(zip(_trajectory(native, grid, 50), _trajectory(clause, grid, 50)), 1):
            assert np.array_equal(a, b), f"{name}/{boundary}/{neighborhood} differs at step {t}"


@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_deterministic_forest_fire_matches_exactly(boundary: str) -> None:
    """With p = q = 0 there are no draws, so the clause form is exact."""
    native = ForestFireSpec(boundary=boundary, min_fire_neighbors=2)
    clause = to_clause_spec(native)
    assert not clause.is_stochastic
    grid = random_grid((24, 24), {1: 0.6, 2: 0.05}, seed=4)
    for a, b in zip(_trajectory(native, grid, 50), _trajectory(clause, grid, 50)):
        assert np.array_equal(a, b)


# ---------------------------------------------------------------- forest fire in distribution


def _mean_densities(spec: BaseAutomatonSpec, seed: int) -> np.ndarray:
    grid = random_grid((64, 64), {1: 0.5, 2: 0.01}, seed=seed)
    eng = SimulationEngine(spec.model_copy(update={"seed": seed}), WorldState(grid=grid), store_history=False)
    out = []
    for t in range(1, 301):
        s = eng.step()
        if t >= 100:
            out.append(np.bincount(s.grid.ravel(), minlength=3) / s.grid.size)
    return np.mean(out, axis=0)


@pytest.mark.parametrize(
    "params",
    [
        {"p_growth": 0.05, "p_lightning": 1e-3},
        {"p_growth": 0.01, "p_lightning": 1e-4, "neighborhood": "von_neumann"},
    ],
)
def test_forest_fire_clause_form_matches_in_distribution(params: dict) -> None:
    """Mean density of each state over steps 100–300, 20 seeds per form, 64x64 grid.

    The native rule reuses one uniform draw for lightning and growth while the
    clause engine draws per clause, so trajectories differ but per-cell
    transition probabilities are equal. The per-seed mean densities are i.i.d.
    across seeds, so the difference of the two 20-seed averages has standard
    error SE = sqrt(var_a/20 + var_b/20). We require |diff| <= 5·SE + 1e-3 per
    state: a true-equal pair fails this with probability ~1e-6 under a normal
    approximation, while a real bias of a few SE (≈0.01 density for these
    settings, measured σ ≈ 0.004–0.01) would be caught. The 1e-3 floor covers the
    FIRE state, whose σ is ~3e-4 and whose SE estimate is noisy.
    """
    native = ForestFireSpec(**params)
    clause = to_clause_spec(native)
    a = np.array([_mean_densities(native, s) for s in range(20)])
    b = np.array([_mean_densities(clause, s + 1000) for s in range(20)])
    se = np.sqrt(a.var(axis=0, ddof=1) / len(a) + b.var(axis=0, ddof=1) / len(b))
    diff = np.abs(a.mean(axis=0) - b.mean(axis=0))
    assert np.all(diff <= 5 * se + 1e-3), f"diff={diff}, se={se}"


# ---------------------------------------------------------------- embeddings


def test_lifelike_embedding_equals_equivalent_custom() -> None:
    custom = CustomRuleSpec(num_states=2, state_names=["DEAD", "ALIVE"],
                            transitions=lifelike_clauses({3}, {2, 3}))
    assert np.array_equal(rule_embedding(LifeLikeSpec()), rule_embedding(custom))
    for a, b in zip(rule_embedding_parts(LifeLikeSpec()), rule_embedding_parts(custom)):
        assert np.array_equal(a, b)


def test_native_embedding_equals_canonical() -> None:
    for spec in (GenerationsSpec(), ForestFireSpec(p_growth=0.01, p_lightning=1e-4)):
        assert np.array_equal(rule_embedding(spec), rule_embedding(to_clause_spec(spec)))


def test_custom_embedding_unchanged_for_curated_rules() -> None:
    """A CustomRuleSpec goes through canonicalisation untouched (v1 dataset stays valid)."""
    for r in curated_rules():
        assert to_clause_spec(r.spec) is r.spec


def test_rule_embedding_rejects_agent_family() -> None:
    with pytest.raises(TypeError):
        rule_embedding(LangtonSpec())


def test_langton_embedding() -> None:
    e = langton_embedding(LangtonSpec(turn_rules="RL"))
    assert e.shape == (LANGTON_DIM,) and e.dtype == np.float32
    turns = e[: 16 * 4].reshape(16, 4)
    assert turns[0].tolist() == [1, 0, 0, 0] and turns[1].tolist() == [0, 1, 0, 0]
    assert turns[2:].sum() == 0
    vecs = {s: langton_embedding(LangtonSpec(turn_rules=s)).tobytes()
            for s in ("RL", "LR", "RLR", "RRL", "LLRR", "RNU", "RL")}
    assert len(set(vecs.values())) == len(vecs)  # dict dedups the repeated "RL"
    assert not np.array_equal(
        langton_embedding(LangtonSpec(border_policy="wrap")),
        langton_embedding(LangtonSpec(border_policy="bounce")),
    )
    with pytest.raises(TypeError):
        langton_embedding(LifeLikeSpec())


# ---------------------------------------------------------------- state permutation


@pytest.mark.parametrize(
    "rule_id",
    [r.rule_id for r in curated_rules() if not r.spec.is_stochastic][:6],
)
@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_permute_states_commutes_with_step(rule_id: str, boundary: str) -> None:
    rule = next(r for r in curated_rules() if r.rule_id == rule_id)
    spec = rule.spec.model_copy(update={"boundary": boundary, "fixed_boundary_state": 1 % rule.spec.num_states})
    rng = np.random.default_rng(11)
    perm = rng.permutation(spec.num_states)
    pspec = permute_states(spec, perm)
    grid = random_grid((20, 20), [1.0 / spec.num_states] * spec.num_states, seed=2)
    for a, b in zip(_trajectory(pspec, perm[grid], 10), _trajectory(spec, grid, 10)):
        assert np.array_equal(a, perm[b])


def test_permute_states_stochastic_and_native() -> None:
    """Clause order is preserved, so RNG draws line up and stochastic rules commute too."""
    spec = ForestFireSpec(p_growth=0.05, p_lightning=1e-3, seed=3)
    perm = np.array([2, 0, 1])
    pspec = permute_states(spec, perm)
    assert pspec.state_names == ["TREE", "FIRE", "EMPTY"]
    grid = random_grid((24, 24), {1: 0.5, 2: 0.02}, seed=1)
    clause = to_clause_spec(spec)
    for a, b in zip(_trajectory(pspec, perm[grid], 30), _trajectory(clause, grid, 30)):
        assert np.array_equal(a, perm[b])


def test_permute_states_validates_perm() -> None:
    with pytest.raises(ValueError):
        permute_states(LifeLikeSpec(), [0, 0])
    assert permute_states(LifeLikeSpec(), [0, 1]).transitions == to_clause_spec(LifeLikeSpec()).transitions

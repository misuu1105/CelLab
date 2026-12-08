"""Canonical rule forms for the Lab 11 models.

Every spec kind the models support belongs to a *family*:

- ``"clause"``: lifelike, generations, forest_fire and custom. These all convert
  to an equivalent `CustomRuleSpec` (`to_clause_spec`), so they share one rule
  embedding and one set of models. A Game of Life written as `LifeLikeSpec`
  and as clauses gets the same R.
- ``"agent"``: langton. It moves an agent, which count clauses cannot express,
  so it has its own encoding (see `cel_ai.rule_embedding.langton_embedding`).

Any other kind has family ``None`` and no AI path until it is added here.

Equivalence notes:

- lifelike / generations: the clause form reproduces the native trajectory
  exactly (same counting stencil, same boundary, first-match-wins clauses).
- forest_fire: equal *in distribution* only. The native rule draws one uniform
  array per step and reuses it for both lightning and growth, while the clause
  engine draws one array per stochastic clause. Per-cell transition
  probabilities are identical; the realised random streams are not. With
  p_growth = p_lightning = 0 the two are exactly equal.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

from cel_ai.rule_catalog import generations_clauses, lifelike_clauses
from cel_core.grid import neighbor_count
from cel_core.spec import (
    BaseAutomatonSpec,
    CustomRuleSpec,
    ForestFireSpec,
    GenerationsSpec,
    LifeLikeSpec,
    TransitionClause,
)

RuleFamily = Literal["clause", "agent"]

CLAUSE_KINDS: frozenset[str] = frozenset({"lifelike", "generations", "forest_fire", "custom"})
AGENT_KINDS: frozenset[str] = frozenset({"langton"})

# Forest-fire state labels (see cel_core.rules.forest_fire).
_EMPTY, _TREE, _FIRE = 0, 1, 2


def rule_family(spec: BaseAutomatonSpec) -> RuleFamily | None:
    """Return the model family of `spec`, or None if no AI path supports its kind."""
    kind = getattr(spec, "kind", None)
    if kind in CLAUSE_KINDS:
        return "clause"
    if kind in AGENT_KINDS:
        return "agent"
    return None


def forest_fire_clauses(spec: ForestFireSpec) -> list[TransitionClause]:
    """Clauses for a forest-fire rule, in first-match order.

    1. TREE -> FIRE if #FIRE >= min_fire_neighbors
    2. TREE -> FIRE with p = p_lightning
    3. FIRE -> EMPTY
    4. EMPTY -> TREE with p = p_growth

    Zero-probability clauses are kept (the clause engine skips them), so every
    forest-fire rule has the same four clause slots in its embedding.
    """
    return [
        TransitionClause(
            from_state=_TREE,
            to_state=_FIRE,
            neighbor_state=_FIRE,
            min_neighbors=spec.min_fire_neighbors,
        ),
        TransitionClause(from_state=_TREE, to_state=_FIRE, probability=spec.p_lightning),
        TransitionClause(from_state=_FIRE, to_state=_EMPTY),
        TransitionClause(from_state=_EMPTY, to_state=_TREE, probability=spec.p_growth),
    ]


def _custom_from(
    spec: BaseAutomatonSpec, clauses: list[TransitionClause], seed: int | None = None
) -> CustomRuleSpec:
    return CustomRuleSpec(
        name=spec.name,
        num_states=spec.num_states,
        state_names=list(spec.state_names),
        boundary=spec.boundary,
        neighborhood=spec.neighborhood,
        fixed_boundary_state=spec.fixed_boundary_state,
        transitions=clauses,
        seed=seed,
    )


def to_clause_spec(spec: BaseAutomatonSpec) -> CustomRuleSpec:
    """Convert a clause-family spec to an equivalent `CustomRuleSpec`.

    A `CustomRuleSpec` is returned unchanged (same object). Raises `TypeError`
    for kinds outside the clause family (e.g. langton).
    """
    if isinstance(spec, CustomRuleSpec):
        return spec
    if isinstance(spec, LifeLikeSpec):
        return _custom_from(spec, lifelike_clauses(spec.birth, spec.survival))
    if isinstance(spec, GenerationsSpec):
        return _custom_from(
            spec, generations_clauses(spec.birth, spec.survival, spec.num_states)
        )
    if isinstance(spec, ForestFireSpec):
        return _custom_from(spec, forest_fire_clauses(spec), seed=spec.seed)
    raise TypeError(
        f"{type(spec).__name__} (kind={getattr(spec, 'kind', None)!r}) "
        "is not in the clause family"
    )


def permute_states(spec: BaseAutomatonSpec, perm: Sequence[int]) -> CustomRuleSpec:
    """Relabel states: old state `s` becomes `perm[s]`.

    Applies to clause from/to/neighbor states, `fixed_boundary_state` and the
    order of `state_names`. Clause order is kept, so for stochastic rules the
    RNG draws happen in the same order and the trajectory is still exactly
    equivariant: step(perm(grid)) == perm(step(grid)) under the same seed.
    """
    custom = to_clause_spec(spec)
    n = custom.num_states
    p = [int(x) for x in perm]
    if sorted(p) != list(range(n)):
        raise ValueError(f"perm must be a permutation of range({n}), got {list(perm)}")

    clauses = [
        c.model_copy(
            update={
                "from_state": p[c.from_state],
                "to_state": p[c.to_state],
                "neighbor_state": None if c.neighbor_state is None else p[c.neighbor_state],
            }
        )
        for c in custom.transitions
    ]
    names = [""] * n
    for old, new in enumerate(p):
        names[new] = custom.state_names[old]
    return CustomRuleSpec(
        name=custom.name,
        num_states=n,
        state_names=names,
        boundary=custom.boundary,
        neighborhood=custom.neighborhood,
        fixed_boundary_state=p[custom.fixed_boundary_state],
        transitions=clauses,
        seed=custom.seed,
    )


def clause_transition_probs(spec: BaseAutomatonSpec, grid: np.ndarray) -> np.ndarray:
    """Exact per-cell next-state distribution of a clause-family rule.

    Returns float64 [num_states, H, W] with ``out[s, y, x] = P(S_{t+1}[y, x] = s | S_t = grid)``.
    It mirrors the clause engine: conditions are read from the current grid,
    the first matching clause that fires wins, and every stochastic clause
    draws an independent uniform per cell, so a matching clause with
    probability p fires with p times the probability that no earlier clause
    fired. A cell no clause fires on keeps its state. For deterministic rules
    the result is one-hot and equals `step`. For forest_fire it gives the
    native rule's per-cell marginals too (see the module docstring).
    """
    custom = to_clause_spec(spec)
    g = np.asarray(grid)
    n, max_n = custom.num_states, custom.max_neighbors
    counts = {
        s: neighbor_count(
            g,
            state=s,
            neighborhood=custom.neighborhood,
            boundary=custom.boundary,
            fixed_value=custom.fixed_boundary_state,
        )
        for s in {c.neighbor_state for c in custom.transitions if c.neighbor_state is not None}
    }
    probs = np.zeros((n, *g.shape), dtype=np.float64)
    remaining = np.ones(g.shape, dtype=np.float64)  # P(no earlier clause fired)
    for c in custom.transitions:
        if c.probability == 0.0:
            continue
        cond = g == c.from_state
        if c.neighbor_state is not None:
            hi = c.max_neighbors if c.max_neighbors is not None else max_n
            cnt = counts[c.neighbor_state]
            cond &= (cnt >= c.min_neighbors) & (cnt <= hi)
        fire = np.where(cond, remaining * c.probability, 0.0)
        probs[c.to_state] += fire
        remaining -= fire
    ys, xs = np.indices(g.shape)
    probs[g.astype(np.intp), ys, xs] += remaining
    return probs


__all__ = [
    "AGENT_KINDS",
    "CLAUSE_KINDS",
    "RuleFamily",
    "clause_transition_probs",
    "forest_fire_clauses",
    "permute_states",
    "rule_family",
    "to_clause_spec",
]

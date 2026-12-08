"""Deterministic rule embeddings R for the clause and agent families.

Clause family (lifelike, generations, forest_fire, custom): every spec is first
canonicalised to a `CustomRuleSpec` (`cel_ai.canonical.to_clause_spec`), so
equivalent rules written as different kinds get the same R. For a spec that is
already custom the output is identical to the v1 embedding.

Layout (all float32, fixed size so every rule maps to the same vector length):

- global block (GLOBAL_DIM):
  num_states one-hot [C_MAX] | neighborhood one-hot [2] | boundary one-hot [3] |
  fixed_boundary_state one-hot [C_MAX] (zeros unless boundary is fixed) |
  stochastic flag [1] | num_clauses / K_MAX [1]
- clause block, K_MAX slots in rule order (first match wins, so order matters),
  each CLAUSE_DIM wide:
  present [1] | from one-hot [C_MAX] | to one-hot [C_MAX] |
  neighbor_state one-hot [C_MAX + 1] (last slot = unconditional) |
  count mask [MAX_COUNT + 1] (1 where the clause fires for that neighbor count) |
  probability [1]

`rule_embedding` returns the flat vector; `rule_embedding_parts` returns the
pieces for set/sequence encoders (global, clauses, clause mask).

Agent family (langton), `langton_embedding`, LANGTON_DIM wide:
  per-colour turn one-hot [C_MAX x 4] in (R, L, N, U) order, zero rows for unused
  colours | border policy one-hot [3] (wrap, halt, bounce) | num_states / C_MAX [1]
"""

from __future__ import annotations

import numpy as np

from cel_ai.canonical import to_clause_spec
from cel_core.spec import BaseAutomatonSpec, CustomRuleSpec, LangtonSpec
from cel_core.types import BoundaryCondition, Neighborhood

C_MAX = 16  # max number of states
K_MAX = 16  # max number of clauses
MAX_COUNT = 8  # Moore neighborhood

_NEIGHBORHOODS = (Neighborhood.MOORE, Neighborhood.VON_NEUMANN)
_BOUNDARIES = (BoundaryCondition.TOROIDAL, BoundaryCondition.FIXED, BoundaryCondition.REFLECTIVE)

GLOBAL_DIM = C_MAX + len(_NEIGHBORHOODS) + len(_BOUNDARIES) + C_MAX + 2
CLAUSE_DIM = 1 + C_MAX + C_MAX + (C_MAX + 1) + (MAX_COUNT + 1) + 1
EMBED_DIM = GLOBAL_DIM + K_MAX * CLAUSE_DIM

_TURNS = ("R", "L", "N", "U")
_BORDER_POLICIES = ("wrap", "halt", "bounce")
LANGTON_DIM = C_MAX * len(_TURNS) + len(_BORDER_POLICIES) + 1


def _check(spec: BaseAutomatonSpec) -> CustomRuleSpec:
    spec = to_clause_spec(spec)  # TypeError for non-clause kinds
    if spec.num_states > C_MAX:
        raise ValueError(f"num_states={spec.num_states} exceeds C_MAX={C_MAX}")
    if len(spec.transitions) > K_MAX:
        raise ValueError(f"{len(spec.transitions)} clauses exceed K_MAX={K_MAX}")
    return spec


def rule_embedding_parts(spec: BaseAutomatonSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (global [GLOBAL_DIM], clauses [K_MAX, CLAUSE_DIM], mask [K_MAX] bool)."""
    spec = _check(spec)
    g = np.zeros(GLOBAL_DIM, dtype=np.float32)
    o = 0
    g[o + spec.num_states - 1] = 1.0
    o += C_MAX
    g[o + _NEIGHBORHOODS.index(spec.neighborhood)] = 1.0
    o += len(_NEIGHBORHOODS)
    g[o + _BOUNDARIES.index(spec.boundary)] = 1.0
    o += len(_BOUNDARIES)
    if spec.boundary == BoundaryCondition.FIXED:
        g[o + spec.fixed_boundary_state] = 1.0
    o += C_MAX
    g[o] = float(spec.is_stochastic)
    g[o + 1] = len(spec.transitions) / K_MAX

    max_n = spec.max_neighbors
    clauses = np.zeros((K_MAX, CLAUSE_DIM), dtype=np.float32)
    mask = np.zeros(K_MAX, dtype=bool)
    for i, c in enumerate(spec.transitions):
        row = clauses[i]
        mask[i] = True
        row[0] = 1.0
        o = 1
        row[o + c.from_state] = 1.0
        o += C_MAX
        row[o + c.to_state] = 1.0
        o += C_MAX
        if c.neighbor_state is None:
            row[o + C_MAX] = 1.0
            o += C_MAX + 1
            row[o : o + max_n + 1] = 1.0
        else:
            row[o + c.neighbor_state] = 1.0
            o += C_MAX + 1
            hi = c.max_neighbors if c.max_neighbors is not None else max_n
            row[o + c.min_neighbors : o + min(hi, max_n) + 1] = 1.0
        o += MAX_COUNT + 1
        row[o] = c.probability
    return g, clauses, mask


def rule_embedding(spec: BaseAutomatonSpec) -> np.ndarray:
    """Flat float32 vector of length EMBED_DIM."""
    g, clauses, _ = rule_embedding_parts(spec)
    return np.concatenate([g, clauses.ravel()])


def langton_embedding(spec: LangtonSpec) -> np.ndarray:
    """Flat float32 vector of length LANGTON_DIM for a Langton/turmite spec."""
    if not isinstance(spec, LangtonSpec):
        raise TypeError(f"langton_embedding supports LangtonSpec only, got {type(spec).__name__}")
    if spec.num_states > C_MAX:
        raise ValueError(f"num_states={spec.num_states} exceeds C_MAX={C_MAX}")
    v = np.zeros(LANGTON_DIM, dtype=np.float32)
    turns = v[: C_MAX * len(_TURNS)].reshape(C_MAX, len(_TURNS))
    for colour, ch in enumerate(spec.turn_rules):
        turns[colour, _TURNS.index(ch)] = 1.0
    o = C_MAX * len(_TURNS)
    v[o + _BORDER_POLICIES.index(spec.border_policy)] = 1.0
    v[o + len(_BORDER_POLICIES)] = spec.num_states / C_MAX
    return v


__all__ = [
    "CLAUSE_DIM",
    "C_MAX",
    "EMBED_DIM",
    "GLOBAL_DIM",
    "K_MAX",
    "LANGTON_DIM",
    "MAX_COUNT",
    "langton_embedding",
    "rule_embedding",
    "rule_embedding_parts",
]

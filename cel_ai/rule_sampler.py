"""Seeded sampling of random CustomRuleSpec rules, screened and balanced by regime.

Uniformly random rules are mostly trivial (everything dies or fills the grid),
so a naive sample would teach the Q2/Q5 heads to always answer "fixed point".
This module samples from structured families, simulates every candidate on a
few seeded soups, buckets it by observed regime and keeps sampling until each
bucket hits its quota.

Families (weights in FAMILY_WEIGHTS):
- lifelike:    2-state B/S sets drawn with Langton-lambda control.
- generations: B/S sets plus a refractory chain of 3..6 states.
- cyclic:      k-state cyclic CA with threshold theta.
- excitable:   Greenberg–Hastings with k states and threshold theta.
- free:        2..8 arbitrary clauses over 2..5 states (the closest to what the
               Lab 13 parser can produce from free text).
- stochastic:  one of the above with some clause probabilities in (0, 1) and a seed.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from cel_ai.rule_catalog import (
    cyclic_clauses,
    excitable_clauses,
    generations_clauses,
    lifelike_clauses,
)
from cel_core.hashing import state_key
from cel_core.init_world import random_grid
from cel_core.rules import build_rule
from cel_core.spec import CustomRuleSpec, TransitionClause, max_neighbors_for
from cel_core.types import BoundaryCondition, Neighborhood, WorldState

Bucket = Literal["uniform", "fixed_point", "periodic", "complex", "stochastic"]
BUCKETS: tuple[Bucket, ...] = ("uniform", "fixed_point", "periodic", "complex", "stochastic")

# Richer behaviour wins when a rule's soups disagree.
_BUCKET_RANK = {"uniform": 0, "fixed_point": 1, "periodic": 2, "complex": 3, "stochastic": 4}

DEFAULT_QUOTAS: dict[Bucket, float] = {
    "uniform": 0.10,
    "fixed_point": 0.20,
    "periodic": 0.25,
    "complex": 0.30,
    "stochastic": 0.15,
}

FAMILY_WEIGHTS: dict[str, float] = {
    "lifelike": 0.25,
    "generations": 0.15,
    "cyclic": 0.12,
    "excitable": 0.08,
    "free": 0.25,
    "stochastic": 0.15,
}


# ----------------------------------------------------------------- sampling


def _choice(rng: np.random.Generator, items: list[Any], p: list[float] | None = None) -> Any:
    return items[int(rng.choice(len(items), p=p))]


def _neighborhood(rng: np.random.Generator) -> Neighborhood:
    return Neighborhood.MOORE if rng.random() < 0.75 else Neighborhood.VON_NEUMANN


def _boundary(rng: np.random.Generator) -> BoundaryCondition:
    return _choice(
        rng,
        [BoundaryCondition.TOROIDAL, BoundaryCondition.FIXED, BoundaryCondition.REFLECTIVE],
        [0.8, 0.1, 0.1],
    )


def _bs_sets(rng: np.random.Generator, max_n: int, lam: float) -> tuple[set[int], set[int]]:
    """Birth from 1..max_n (B0 excluded: it strobes the background), survival from 0..max_n."""
    while True:
        birth = {c for c in range(1, max_n + 1) if rng.random() < lam}
        survival = {c for c in range(0, max_n + 1) if rng.random() < lam}
        if birth:
            return birth, survival


def _init_densities(rng: np.random.Generator, num_states: int) -> dict[int, float]:
    """Quiescent state 0 keeps 40–90% of cells; the rest is Dirichlet-split."""
    background = float(rng.uniform(0.4, 0.9))
    rest = rng.dirichlet(np.ones(num_states - 1)) * (1.0 - background)
    return _with_background({s + 1: float(v) for s, v in enumerate(rest)})


def _with_background(others: dict[int, float]) -> dict[int, float]:
    """Round the non-zero states to 4 decimals and give state 0 the exact remainder."""
    rounded = {k: round(v, 4) for k, v in others.items()}
    return {0: round(1.0 - sum(rounded.values()), 6), **rounded}


def _sample_free(rng: np.random.Generator, num_states: int, nh: Neighborhood) -> list[TransitionClause]:
    max_n = max_neighbors_for(nh)
    clauses: list[TransitionClause] = []
    for _ in range(int(rng.integers(2, 9))):
        frm = int(rng.integers(num_states))
        to = int((frm + rng.integers(1, num_states)) % num_states)  # never a no-op
        if rng.random() < 0.15:
            clauses.append(TransitionClause(from_state=frm, to_state=to))
            continue
        lo = int(rng.integers(0, max_n + 1))
        hi = None if rng.random() < 0.3 else int(rng.integers(lo, max_n + 1))
        clauses.append(
            TransitionClause(
                from_state=frm,
                to_state=to,
                neighbor_state=int(rng.integers(num_states)),
                min_neighbors=lo,
                max_neighbors=hi,
            )
        )
    return clauses


def _make_stochastic(rng: np.random.Generator, clauses: list[TransitionClause]) -> list[TransitionClause]:
    """Give 1..all clauses a probability in [0.05, 0.95]; at least one becomes stochastic."""
    picks = set(rng.choice(len(clauses), size=int(rng.integers(1, len(clauses) + 1)), replace=False).tolist())
    return [
        TransitionClause(**{**c.model_dump(), "probability": round(float(rng.uniform(0.05, 0.95)), 3)})
        if i in picks
        else c
        for i, c in enumerate(clauses)
    ]


def sample_rule(rng: np.random.Generator, family: str | None = None) -> tuple[CustomRuleSpec, dict[str, Any]]:
    """Draw one validated CustomRuleSpec and its sampling metadata."""
    fams = list(FAMILY_WEIGHTS)
    family = family or _choice(rng, fams, [FAMILY_WEIGHTS[f] for f in fams])
    stochastic = family == "stochastic"
    base = _choice(rng, ["lifelike", "generations", "cyclic", "free"]) if stochastic else family

    nh = _neighborhood(rng)
    max_n = max_neighbors_for(nh)
    meta: dict[str, Any] = {"family": family, "base_family": base}

    if base == "lifelike":
        num_states = 2
        lam = float(rng.uniform(0.05, 0.6))
        birth, survival = _bs_sets(rng, max_n, lam)
        clauses = lifelike_clauses(birth, survival)
        meta.update(**{"lambda": round(lam, 3)}, birth=sorted(birth), survival=sorted(survival))
    elif base == "generations":
        num_states = int(rng.integers(3, 7))
        lam = float(rng.uniform(0.05, 0.5))
        birth, survival = _bs_sets(rng, max_n, lam)
        clauses = generations_clauses(birth, survival, num_states)
        meta.update(**{"lambda": round(lam, 3)}, birth=sorted(birth), survival=sorted(survival))
    elif base == "cyclic":
        num_states = int(rng.integers(3, 11))
        theta = int(rng.integers(1, (4 if nh == Neighborhood.MOORE else 2) + 1))
        clauses = cyclic_clauses(num_states, theta)
        meta.update(threshold=theta)
    elif base == "excitable":
        num_states = int(rng.integers(3, 9))
        theta = int(rng.integers(1, (3 if nh == Neighborhood.MOORE else 2) + 1))
        clauses = excitable_clauses(num_states, theta)
        meta.update(threshold=theta)
    else:  # free
        num_states = int(rng.integers(2, 6))
        clauses = _sample_free(rng, num_states, nh)

    seed = None
    if stochastic:
        clauses = _make_stochastic(rng, clauses)
        seed = int(rng.integers(0, 2**31 - 1))

    spec = CustomRuleSpec(
        name=f"Sampled {family}",
        num_states=num_states,
        neighborhood=nh,
        boundary=_boundary(rng),
        transitions=clauses,
        seed=seed,
    )
    if base == "cyclic":
        meta["init_densities"] = _with_background({s: 1 / num_states for s in range(1, num_states)})
    else:
        meta["init_densities"] = _init_densities(rng, num_states)
    return spec, meta


def rule_fingerprint(spec: CustomRuleSpec) -> str:
    """Hash of everything that defines the dynamics (name excluded) for deduplication."""
    payload = spec.model_dump(mode="json", exclude={"name", "state_names", "seed"})
    blob = json.dumps(payload, sort_keys=True).encode()
    return hashlib.blake2b(blob, digest_size=10).hexdigest()


# ---------------------------------------------------------------- screening


@dataclass
class ScreenResult:
    """Observed behaviour of one rule on one or more seeded random soups."""

    bucket: Bucket
    per_seed: list[dict[str, Any]] = field(default_factory=list)


def _screen_one(
    spec: CustomRuleSpec, grid: np.ndarray, max_steps: int
) -> dict[str, Any]:
    rule = build_rule(spec)
    stochastic = spec.is_stochastic
    state = WorldState(grid=grid)
    seen: dict[bytes, int] = {state_key(state, stochastic): 0}
    changed_tail: list[float] = []
    transient = period = None
    for t in range(1, max_steps + 1):
        nxt = rule.step(state)
        changed_tail.append(float(np.mean(nxt.grid != state.grid)))
        changed_tail = changed_tail[-16:]
        state = nxt
        key = state_key(state, stochastic)
        if not stochastic:
            if key in seen:
                transient, period = seen[key], t - seen[key]
                break
            seen[key] = t
    g = state.grid
    uniform = bool(np.all(g == g.flat[0]))
    if stochastic:
        bucket: Bucket = "stochastic"
    elif period is None:
        bucket = "complex"
    elif uniform:
        bucket = "uniform"
    else:
        bucket = "fixed_point" if period == 1 else "periodic"
    return {
        "bucket": bucket,
        "transient": transient,
        "period": period,
        "steps_run": int(state.step),
        "final_uniform": uniform,
        "final_counts": np.bincount(g.ravel(), minlength=spec.num_states).tolist(),
        "activity": round(float(np.mean(changed_tail)) if changed_tail else 0.0, 4),
    }


def screen_rule(
    spec: CustomRuleSpec,
    init_densities: dict[int, float],
    shape: tuple[int, int] = (32, 32),
    seeds: tuple[int, ...] = (0, 1),
    max_steps: int = 256,
) -> ScreenResult:
    """Simulate `spec` on seeded soups and bucket it by its richest observed regime."""
    per_seed = [
        _screen_one(spec, random_grid(shape, init_densities, seed=s), max_steps) for s in seeds
    ]
    bucket = max((r["bucket"] for r in per_seed), key=_BUCKET_RANK.__getitem__)
    # A stochastic rule that froze (absorbing state, zero activity) on every soup is
    # behaviourally a fixed point; keep it out of the stochastic quota.
    if bucket == "stochastic" and all(r["final_uniform"] and r["activity"] == 0 for r in per_seed):
        bucket = "uniform"
    return ScreenResult(bucket=bucket, per_seed=per_seed)


# ----------------------------------------------------------------- building


@dataclass
class SampledRule:
    rule_id: str
    spec: CustomRuleSpec
    meta: dict[str, Any]
    screen: ScreenResult
    fingerprint: str
    split: str = "train"

    def manifest_entry(self, path: str) -> dict[str, Any]:
        meta = {k: v for k, v in self.meta.items() if k != "init_densities"}
        return {
            "rule_id": self.rule_id,
            "origin": "sampled",
            "family": self.meta["family"],
            "path": path,
            "num_states": self.spec.num_states,
            "neighborhood": self.spec.neighborhood.value,
            "boundary": self.spec.boundary.value,
            "stochastic": self.spec.is_stochastic,
            "num_clauses": len(self.spec.transitions),
            "init_densities": {str(k): v for k, v in self.meta["init_densities"].items()},
            "split": self.split,
            "bucket": self.screen.bucket,
            "screen": self.screen.per_seed,
            "fingerprint": self.fingerprint,
            "sampling": meta,
        }


def _assign_splits(rules: list[SampledRule], rng: np.random.Generator, fractions: tuple[float, float, float]) -> None:
    """Stratified by bucket so every split sees every regime; splits are disjoint by rule."""
    for bucket in BUCKETS:
        group = [r for r in rules if r.screen.bucket == bucket]
        order = rng.permutation(len(group))
        n_train = int(round(fractions[0] * len(group)))
        n_val = int(round(fractions[1] * len(group)))
        for rank, idx in enumerate(order):
            group[idx].split = "train" if rank < n_train else "val" if rank < n_train + n_val else "test"


def build_sampled_rules(
    n: int,
    seed: int = 2026,
    quotas: dict[Bucket, float] | None = None,
    max_attempts: int | None = None,
    split_fractions: tuple[float, float, float] = (0.7, 0.15, 0.15),
    screen_kwargs: dict[str, Any] | None = None,
    exclude_fingerprints: set[str] | None = None,
    progress: bool = False,
) -> tuple[list[SampledRule], dict[str, Any]]:
    """Sample until every regime bucket reaches its quota of `n` rules (or attempts run out)."""
    quotas = quotas or DEFAULT_QUOTAS
    targets = {b: int(round(quotas.get(b, 0.0) * n)) for b in BUCKETS}
    max_attempts = max_attempts or 40 * n
    rng = np.random.default_rng(seed)
    seen = set(exclude_fingerprints or ())
    kept: list[SampledRule] = []
    filled: Counter[str] = Counter()
    stats: Counter[str] = Counter()

    def need(bucket: str) -> bool:
        return filled[bucket] < targets[bucket]

    attempts = 0
    while attempts < max_attempts and any(need(b) for b in BUCKETS):
        attempts += 1
        family = None
        # Steer the family choice once the stochastic quota is full or empty.
        if not need("stochastic"):
            family = _choice(rng, [f for f in FAMILY_WEIGHTS if f != "stochastic"])
        elif all(not need(b) for b in BUCKETS if b != "stochastic"):
            family = "stochastic"
        spec, meta = sample_rule(rng, family)
        fp = rule_fingerprint(spec)
        if fp in seen:
            stats["duplicate"] += 1
            continue
        seen.add(fp)
        screen = screen_rule(spec, meta["init_densities"], **(screen_kwargs or {}))
        stats[f"screened_{screen.bucket}"] += 1
        if not need(screen.bucket):
            continue
        filled[screen.bucket] += 1
        idx = len(kept)
        rule_id = f"s_{idx:04d}_{meta['family']}"
        spec = spec.model_copy(update={"name": f"Sampled {meta['family']} #{idx:04d}"})
        kept.append(SampledRule(rule_id, spec, meta, screen, fp))
        if progress and len(kept) % 50 == 0:
            print(f"  kept {len(kept)}/{n} after {attempts} attempts: {dict(filled)}", flush=True)

    _assign_splits(kept, rng, split_fractions)
    report = {
        "seed": seed,
        "requested": n,
        "kept": len(kept),
        "attempts": attempts,
        "targets": targets,
        "filled": dict(filled),
        "shortfall": {b: targets[b] - filled[b] for b in BUCKETS if filled[b] < targets[b]},
        "candidate_stats": dict(stats),
        "splits": dict(Counter(r.split for r in kept)),
        "families": dict(Counter(r.meta["family"] for r in kept)),
    }
    return kept, report


__all__ = [
    "BUCKETS",
    "DEFAULT_QUOTAS",
    "FAMILY_WEIGHTS",
    "SampledRule",
    "ScreenResult",
    "build_sampled_rules",
    "rule_fingerprint",
    "sample_rule",
    "screen_rule",
]

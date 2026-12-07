"""Tests for the Lab 11 custom-rule catalog and sampler (cel_ai)."""

from __future__ import annotations

import numpy as np
import pytest

from cel_ai.rule_catalog import count_ranges, curated_rules
from cel_ai.rule_sampler import (
    BUCKETS,
    FAMILY_WEIGHTS,
    build_sampled_rules,
    rule_fingerprint,
    sample_rule,
    screen_rule,
)
from cel_core import (
    CustomRuleSpec,
    GenerationsSpec,
    LifeLikeSpec,
    SimulationEngine,
    WorldState,
    parse_spec,
)
from cel_core.init_world import random_grid

CURATED = {r.rule_id: r for r in curated_rules()}


def _run(spec, grid: np.ndarray, n: int) -> np.ndarray:
    return SimulationEngine(spec, WorldState(grid=grid.copy()), store_history=False).run(n).grid


def test_count_ranges() -> None:
    assert count_ranges({3, 6, 7, 8, 1}) == [(1, 1), (3, 3), (6, 8)]
    assert count_ranges(set()) == []


@pytest.mark.parametrize(
    ("rule_id", "birth", "survival"),
    [
        ("c_game_of_life", {3}, {2, 3}),
        ("c_highlife", {3, 6}, {2, 3}),
        ("c_day_and_night", {3, 6, 7, 8}, {3, 4, 6, 7, 8}),
        ("c_replicator", {1, 3, 5, 7}, {1, 3, 5, 7}),
    ],
)
def test_curated_lifelike_matches_native_kind(rule_id: str, birth: set[int], survival: set[int]) -> None:
    grid = random_grid((24, 24), {1: 0.4}, seed=3)
    native = LifeLikeSpec(birth=birth, survival=survival)
    for n in (1, 7, 40):
        assert np.array_equal(_run(CURATED[rule_id].spec, grid, n), _run(native, grid, n))


@pytest.mark.parametrize(
    ("rule_id", "birth", "survival", "c"),
    [("c_brians_brain", {2}, set(), 3), ("c_star_wars", {2}, {3, 4, 5}, 4)],
)
def test_curated_generations_matches_native_kind(rule_id: str, birth: set[int], survival: set[int], c: int) -> None:
    grid = random_grid((24, 24), {1: 0.3, 2: 0.1}, seed=5)
    native = GenerationsSpec(birth=birth, survival=survival, num_states=c)
    for n in (1, 9, 30):
        assert np.array_equal(_run(CURATED[rule_id].spec, grid, n), _run(native, grid, n))


def test_wireworld_electron_travels_along_wire() -> None:
    grid = np.zeros((5, 10), dtype=np.uint8)
    grid[2, 1:9] = 3
    grid[2, 1], grid[2, 2] = 2, 1  # tail, head moving right
    out = _run(CURATED["c_wireworld"].spec, grid, 3)
    assert out[2, 5] == 1 and out[2, 4] == 2


@pytest.mark.parametrize("rule", curated_rules(), ids=lambda r: r.rule_id)
def test_curated_rule_round_trips_and_is_reproducible(rule) -> None:
    spec_dict = rule.spec.model_dump(mode="json")
    assert parse_spec(spec_dict) == rule.spec
    assert abs(sum(rule.init_densities.values()) - 1.0) < 1e-9 or 0 not in rule.init_densities
    grid = random_grid((16, 16), rule.init_densities, seed=11)
    assert np.array_equal(_run(rule.spec, grid, 20), _run(parse_spec(spec_dict), grid, 20))
    if rule.spec.is_stochastic:
        assert rule.spec.seed is not None


def test_sample_rule_every_family_validates() -> None:
    rng = np.random.default_rng(0)
    for family in FAMILY_WEIGHTS:
        for _ in range(20):
            spec, meta = sample_rule(rng, family)
            assert isinstance(spec, CustomRuleSpec)
            assert meta["family"] == family
            assert abs(sum(meta["init_densities"].values()) - 1.0) < 1e-9
            assert spec.is_stochastic == (family == "stochastic")
            parse_spec(spec.model_dump(mode="json"))


def test_fingerprint_ignores_name_and_seed() -> None:
    spec, _ = sample_rule(np.random.default_rng(1), "stochastic")
    renamed = spec.model_copy(update={"name": "other", "seed": 99})
    assert rule_fingerprint(spec) == rule_fingerprint(renamed)


def test_screen_buckets() -> None:
    seeds = CURATED["c_seeds"]
    lwd = CURATED["c_life_without_death"]
    assert screen_rule(lwd.spec, lwd.init_densities, max_steps=400).bucket == "fixed_point"
    assert screen_rule(seeds.spec, seeds.init_densities).bucket in ("complex", "periodic")
    die = CustomRuleSpec(transitions=[{"from_state": 1, "to_state": 0}])
    assert screen_rule(die, {1: 0.5}).bucket == "uniform"


def test_build_sampled_rules_is_deterministic_and_balanced() -> None:
    kw = {"seed": 5, "screen_kwargs": {"shape": (16, 16), "max_steps": 96}}
    a, rep = build_sampled_rules(30, **kw)
    b, _ = build_sampled_rules(30, **kw)
    assert [r.fingerprint for r in a] == [r.fingerprint for r in b]
    assert [r.split for r in a] == [r.split for r in b]
    assert len({r.fingerprint for r in a}) == len(a)
    for bucket in BUCKETS:
        assert rep["filled"].get(bucket, 0) <= rep["targets"][bucket]
    assert {r.split for r in a} <= {"train", "val", "test"}

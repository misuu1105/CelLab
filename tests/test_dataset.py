"""Tests for the Lab 11 rule embedding and oracle-labeled dataset generator (cel_ai)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from cel_ai.canonical import to_clause_spec
from cel_ai.dataset import (
    LATE_MIN_STEP,
    PATTERN_KINDS,
    REGIMES,
    DatasetConfig,
    build_dataset,
    generate_langton,
    generate_rule,
    load_rule_set,
)
from cel_ai.rule_catalog import curated_rules
from cel_ai.rule_embedding import (
    CLAUSE_DIM,
    EMBED_DIM,
    GLOBAL_DIM,
    langton_embedding,
    rule_embedding,
    rule_embedding_parts,
)
from cel_core import (
    AutomataOracle,
    ForestFireSpec,
    GenerationsSpec,
    LangtonSpec,
    LifeLikeSpec,
    SimulationEngine,
    WorldState,
    parse_spec,
)
from cel_core.rules import make_rng_state
from cel_core.types import Agent, Direction

RULE_ROOT = Path(__file__).resolve().parents[1] / "data" / "rules" / "custom"
CURATED = {r.rule_id: r for r in curated_rules()}
SMALL = DatasetConfig(
    grid=16,
    trajectories_per_rule=3,
    traj_len=6,
    horizon=96,
    queries_per_traj=5,
    patterns_per_traj=6,
    pattern_size=3,
    far_fraction=0.5,
    far_n_max=10_000,
    verify_fraction=1.0,  # every Q1/Q3/Q4 label re-checked through the oracle API
)


@pytest.fixture(scope="module")
def rule_set():
    return load_rule_set(RULE_ROOT)


def _pick(rule_set, **want):
    return next(r for r in rule_set if all(getattr(r, k) == v for k, v in want.items()))


# ---------------------------------------------------------------- embedding


def test_embedding_shape_and_determinism() -> None:
    gol = CURATED["c_game_of_life"].spec
    e = rule_embedding(gol)
    assert e.shape == (EMBED_DIM,) and e.dtype == np.float32
    assert np.array_equal(e, rule_embedding(gol.model_copy(update={"name": "renamed"})))
    g, clauses, mask = rule_embedding_parts(gol)
    assert g.shape == (GLOBAL_DIM,) and clauses.shape[1] == CLAUSE_DIM
    assert mask.sum() == len(gol.transitions) and not clauses[~mask].any()
    assert g[1] == 1.0  # num_states == 2 one-hot


def test_embedding_count_mask_matches_clause() -> None:
    spec = CURATED["c_game_of_life"].spec
    _, clauses, _ = rule_embedding_parts(spec)
    off = 1 + 16 + 16 + 17
    for c, row in zip(spec.transitions, clauses):
        fires = np.nonzero(row[off : off + 9])[0]
        if c.neighbor_state is None:
            assert fires.tolist() == list(range(9))
        else:
            hi = c.max_neighbors if c.max_neighbors is not None else 8
            assert fires.tolist() == list(range(c.min_neighbors, hi + 1))


def test_embedding_distinguishes_all_rules(rule_set) -> None:
    emb = np.stack([rule_embedding(r.spec) for r in rule_set])
    assert len(np.unique(emb, axis=0)) == len(rule_set)


def test_embedding_rejects_non_clause_kinds() -> None:
    # Clause-family kinds (e.g. LifeLikeSpec) are canonicalised; see tests/test_canonical.py.
    with pytest.raises(TypeError):
        rule_embedding(LangtonSpec())


# ---------------------------------------------------------------- generator


@pytest.mark.parametrize(
    "want",
    [{"bucket": "periodic"}, {"bucket": "complex"}, {"bucket": "stochastic"}, {"boundary_fixed": True}],
)
def test_generate_rule_labels_match_oracle(rule_set, want) -> None:
    if want.get("boundary_fixed"):
        entry = next(r for r in rule_set if r.spec.boundary.value != "toroidal")
    else:
        entry = _pick(rule_set, **want)
    out = generate_rule(entry, 0, SMALL)
    m = SMALL.trajectories_per_rule
    assert out["traj"].shape == (m, SMALL.traj_len, 16, 16)
    assert int(out["_verified"]) > 0

    for j in range(m):
        seed = int(out["traj_seed"][j])
        rng_state = make_rng_state(seed) if entry.spec.is_stochastic else None
        init = WorldState(grid=out["traj"][j, 0], rng_state=rng_state)
        oracle = AutomataOracle(SimulationEngine(entry.spec, init, store_history=False))
        c = oracle.cycle(SMALL.horizon)
        assert out["q5_has_cycle"][j] == c.has_cycle
        assert REGIMES[out["q5_regime"][j]] == c.regime
        assert out["q5_T"][j] == (c.transient_t if c.has_cycle else -1)
        assert out["q5_L"][j] == (c.period_l if c.has_cycle else -1)
        st = oracle.stability(SMALL.horizon)
        assert out["q2_stable"][j] == st.reached and out["q2_t"][j] == (st.step if st.reached else -1)
        for t in range(1, SMALL.traj_len):
            assert np.array_equal(out["traj"][j, t], oracle.state_at(t).grid)
        for qi in np.nonzero(out["q_traj"] == j)[0]:
            n = int(out["q_n"][qi])
            assert out["q_far"][qi] == (n > SMALL.horizon)
            assert np.array_equal(out["q_state"][qi], oracle.state_at(n).grid)
            assert out["q_counts"][qi].sum() == 16 * 16

    if not out["q5_has_cycle"].any():
        assert not out["q_far"].any()
    crops = out["p_kind"] == 0
    assert out["p_found"][crops].all()  # a crop of S_t with t <= N always occurs by N
    assert (out["p_t_hit"][out["p_found"]] <= out["p_n"][out["p_found"]]).all()


def test_generate_rule_is_deterministic(rule_set) -> None:
    entry = _pick(rule_set, bucket="stochastic")
    cfg = replace(SMALL, verify_fraction=0.0)
    a, b = generate_rule(entry, 3, cfg), generate_rule(entry, 3, cfg)
    for key in a:
        assert np.array_equal(a[key], b[key]), key


def test_build_dataset_worker_count_invariant(tmp_path: Path) -> None:
    cfg = replace(SMALL, verify_fraction=0.0, trajectories_per_rule=2)
    m1 = build_dataset(RULE_ROOT, tmp_path / "w1", cfg, workers=1, limit_rules=6)
    build_dataset(RULE_ROOT, tmp_path / "w2", cfg, workers=2, limit_rules=6)
    files = sorted(p.name for p in (tmp_path / "w1").glob("*.npz"))
    assert files and files == sorted(p.name for p in (tmp_path / "w2").glob("*.npz"))
    for name in files:
        a, b = np.load(tmp_path / "w1" / name), np.load(tmp_path / "w2" / name)
        assert set(a.files) == set(b.files)
        for key in a.files:
            assert np.array_equal(a[key], b[key]), (name, key)
        assert a["q_traj"].max() < len(a["rule_idx"]) and a["p_traj"].max() < len(a["rule_idx"])
        assert {str(s) for s in a["rule_split"][a["rule_idx"]]} == {name.removesuffix(".npz")}
    meta = json.loads((tmp_path / "w1" / "meta.json").read_text())
    assert meta == m1 and meta["num_rules"] == 6


# ------------------------------------------------------------------- v2

NATIVE_ROOT = RULE_ROOT.parent / "native"
V1_DIR = RULE_ROOT.parents[1] / "datasets" / "lab11_v1"
SMALL_LT = replace(SMALL, agent_horizon=160)


@pytest.fixture(scope="module")
def native_set():
    return load_rule_set(NATIVE_ROOT)


def _native_root(tmp_path: Path, specs: dict[str, tuple[object, dict[int, float]]]) -> Path:
    """Write a tiny manifest + native spec files; every rule goes to the train split."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    rules = []
    for rid, (spec, dens) in specs.items():
        (tmp_path / f"{rid}.json").write_text(spec.model_dump_json(), encoding="utf-8")
        rules.append({"rule_id": rid, "family": spec.kind, "path": f"{rid}.json", "split": "train",
                      "bucket": "test", "init_densities": {str(k): v for k, v in dens.items()}})
    (tmp_path / "manifest.json").write_text(json.dumps({"rules": rules}), encoding="utf-8")
    return tmp_path


def test_load_rule_set_multiple_roots(rule_set, native_set) -> None:
    both = load_rule_set([RULE_ROOT, NATIVE_ROOT])
    assert len(both) == len(rule_set) + len(native_set)
    kinds = {r.kind for r in native_set}
    assert kinds == {"forest_fire", "lifelike", "generations", "langton"}
    assert {r.family for r in native_set} == {"clause", "agent"}
    with pytest.raises(ValueError, match="duplicate"):
        load_rule_set([RULE_ROOT, RULE_ROOT])


@pytest.mark.parametrize("rule_id", ["c_game_of_life", "n_ff_mo_p002_q0001_k1", "n_star_wars"])
def test_late_crop_first_hit_after_warmup(rule_set, native_set, rule_id) -> None:
    entry = next(r for r in rule_set + native_set if r.rule_id == rule_id)
    cfg = replace(SMALL, patterns_per_traj=24, verify_fraction=0.25)
    out = generate_rule(entry, 0, cfg)
    late = out["p_kind"] == PATTERN_KINDS.index("late_crop")
    assert late.any()
    assert (out["p_t_hit"][late] >= LATE_MIN_STEP).all()  # not visible in a k <= 4 warmup
    assert out["p_found"][late].all() and (out["p_t_hit"][late] <= out["p_n"][late]).all()
    # Fallbacks are stored as plain crops, which are always found.
    fb = out["p_late_fallback"]
    assert (out["p_kind"][fb] == PATTERN_KINDS.index("crop")).all() and out["p_found"][fb].all()


def test_version1_pattern_mix(rule_set) -> None:
    out = generate_rule(_pick(rule_set, bucket="complex"), 0, replace(SMALL, version=1, patterns_per_traj=24))
    assert "p_late_fallback" not in out and out["p_kind"].max() <= 2


@pytest.mark.skipif(not (V1_DIR / "val.npz").exists(), reason="lab11_v1 not generated")
def test_version1_reproduces_stored_v1(rule_set) -> None:
    d = np.load(V1_DIR / "val.npz")
    ids = list(d["rule_ids"])
    by_id = {r.rule_id: r for r in rule_set}
    for gi in sorted(set(d["rule_idx"].tolist()))[:2]:
        out = generate_rule(by_id[ids[gi]], gi, DatasetConfig(version=1))
        tm = d["rule_idx"] == gi
        tr = np.nonzero(tm)[0]
        for key in ("traj", "q5_T", "q5_L", "q2_t", "traj_seed"):
            assert np.array_equal(out[key], d[key][tm]), key
        qm, pm = np.isin(d["q_traj"], tr), np.isin(d["p_traj"], tr)
        for key in ("q_n", "q_state", "q_counts"):
            assert np.array_equal(out[key], d[key][qm]), key
        for key in ("p_n", "p_pattern", "p_kind", "p_found", "p_t_hit"):
            assert np.array_equal(out[key], d[key][pm]), key


@pytest.mark.parametrize("rule_id", ["n_lt_RL", "n_lt_RLU"])
def test_langton_labels_match_oracle(native_set, rule_id) -> None:
    entry = next(r for r in native_set if r.rule_id == rule_id)
    out = generate_langton(entry, 7, SMALL_LT)
    m = SMALL_LT.trajectories_per_rule
    assert set(out) - {"_verified"} == {k for k in out if k.startswith("lt_")}
    assert out["lt_traj"].shape == (m, SMALL_LT.traj_len, 16, 16)
    assert out["lt_ant_traj"].shape == (m, SMALL_LT.traj_len, 3)
    assert (out["lt_rule_idx"] == 7).all() and int(out["_verified"]) > 0
    for j in range(m):
        y, x, d = (int(v) for v in out["lt_ant_traj"][j, 0])
        init = WorldState(grid=out["lt_traj"][j, 0], agents=[Agent(y=y, x=x, direction=Direction(d))])
        oracle = AutomataOracle(SimulationEngine(entry.spec, init, store_history=False))
        c = oracle.cycle(SMALL_LT.agent_horizon)
        assert REGIMES[out["lt_q5_regime"][j]] == c.regime
        assert out["lt_q5_L"][j] == (c.period_l if c.has_cycle else -1)
        for t in range(1, SMALL_LT.traj_len):
            s = oracle.state_at(t)
            a = s.agents[0]
            assert np.array_equal(out["lt_traj"][j, t], s.grid)
            assert out["lt_ant_traj"][j, t].tolist() == [a.y, a.x, int(a.direction)]
        for qi in np.nonzero(out["lt_q_traj"] == j)[0]:
            s = oracle.state_at(int(out["lt_q_n"][qi]))
            a = s.agents[0]
            assert np.array_equal(out["lt_q_state"][qi], s.grid)
            assert out["lt_q_ant"][qi].tolist() == [a.y, a.x, int(a.direction)]
    with pytest.raises(TypeError):
        generate_rule(entry, 0, SMALL_LT)


def test_langton_is_deterministic(native_set) -> None:
    entry = next(r for r in native_set if r.rule_id == "n_lt_RRL")
    cfg = replace(SMALL_LT, verify_fraction=0.0)
    a, b = generate_langton(entry, 1, cfg), generate_langton(entry, 1, cfg)
    for key in a:
        assert np.array_equal(a[key], b[key]), key


def test_build_dataset_v2_native_kinds(tmp_path: Path) -> None:
    root = _native_root(tmp_path / "rules", {
        "life": (LifeLikeSpec(), {0: 0.7, 1: 0.3}),
        "brain": (GenerationsSpec(), {0: 0.7, 1: 0.2, 2: 0.1}),
        "fire": (ForestFireSpec(p_growth=0.02, p_lightning=0.001), {0: 0.45, 1: 0.5, 2: 0.05}),
        "ant": (LangtonSpec(turn_rules="RLR"), {0: 0.9, 1: 0.05, 2: 0.05}),
    })
    cfg = replace(SMALL_LT, verify_fraction=0.0, trajectories_per_rule=2)
    meta = build_dataset(root, tmp_path / "out", cfg, workers=1)
    d = np.load(tmp_path / "out" / "train.npz")
    ids = list(d["rule_ids"])
    assert list(d["rule_kind"]) == ["lifelike", "generations", "forest_fire", "langton"]
    assert list(d["rule_family"]) == ["clause", "clause", "clause", "agent"]
    assert list(d["rule_stochastic"]) == [False, False, True, False]
    for i, rid in enumerate(ids):
        spec = parse_spec(json.loads(str(d["rule_spec_json"][i])))
        if d["rule_family"][i] == "clause":
            assert np.array_equal(d["rule_embed"][i], rule_embedding(to_clause_spec(spec)))
            assert not d["lt_rule_embed"][i].any()
        else:
            assert np.array_equal(d["lt_rule_embed"][i], langton_embedding(spec))
            assert not d["rule_embed"][i].any()
    # Native Life gets the same R as the curated custom Game of Life.
    assert np.array_equal(d["rule_embed"][ids.index("life")], rule_embedding(CURATED["c_game_of_life"].spec))
    assert set(d["rule_idx"].tolist()) == {0, 1, 2} and set(d["lt_rule_idx"].tolist()) == {3}
    assert d["lt_q_traj"].max() < len(d["lt_rule_idx"]) and d["q_traj"].max() < len(d["rule_idx"])
    train = meta["splits"]["train"]
    assert meta["version"] == 2 and meta["num_rules_by_kind"]["langton"] == 1
    assert set(train) == {"clause", "agent"}
    assert set(train["clause"]["by_kind"]) == {"lifelike", "generations", "forest_fire"}
    assert train["agent"]["by_kind"]["langton"]["trajectories"] == 2

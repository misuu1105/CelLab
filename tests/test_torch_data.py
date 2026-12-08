"""Tests for the Lab 11 torch data layer (cel_ai.torch_data).

The core property: every augmentation commutes with the true dynamics. For a
pair (S_t, S_{t+1}) and an augmentation g with rule action g.R:
    step(g.R, g(S_t)) == g(S_{t+1})
exactly for deterministic rules (and for state permutation of stochastic ones,
under the same seed). D4/translation of stochastic rules commute in
distribution, checked exactly on the per-cell transition distribution.
Labels of the warmup datasets (Q1/Q4 state and counts at N, Q2/Q5, Q3) are
re-derived with the oracle from the augmented S_0 under the augmented rule.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cel_ai.canonical import clause_transition_probs, permute_states, to_clause_spec  # noqa: E402
from cel_ai.dataset import REGIMES, DatasetConfig, build_dataset  # noqa: E402
from cel_ai.rule_catalog import curated_rules  # noqa: E402
from cel_ai.rule_embedding import (  # noqa: E402
    C_MAX,
    EMBED_DIM,
    LANGTON_DIM,
    langton_embedding,
    rule_embedding,
    rule_embedding_parts,
)
from cel_ai.rule_sampler import rule_fingerprint, sample_rule  # noqa: E402
from cel_ai.torch_data import (  # noqa: E402
    D4,
    K_WARMUP,
    NO_ANT,
    Compose,
    OnTheFlyStepDataset,
    PatternDataset,
    PermuteStates,
    QueryDataset,
    Sample,
    StepPairDataset,
    TrajectoryDataset,
    Translate,
    ant_channels,
    default_augment,
    heldout_fingerprints,
    one_hot,
    sample_initial_state,
    split_rule,
)
from cel_core import AutomataOracle, LangtonSpec, SimulationEngine, WorldState, parse_spec  # noqa: E402
from cel_core.init_world import random_grid  # noqa: E402
from cel_core.rules import build_rule, make_rng_state  # noqa: E402
from cel_core.types import Agent, BoundaryCondition, Direction  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RULE_ROOTS = [ROOT / "data" / "rules" / "custom", ROOT / "data" / "rules" / "native"]
D4_ALL = [(k, f) for f in (False, True) for k in range(4)]
FIXTURE_RULES = {
    # rule_id: split. Covers every kind, boundary and neighborhood, plus stochastic rules.
    "c_game_of_life": "train",
    "c_cyclic_14_vn": "train",
    "s_0009_free": "train",  # fixed boundary
    "s_0006_generations": "train",  # reflective
    "c_sirs_epidemic": "train",  # stochastic
    "s_0007_stochastic": "val",  # stochastic, fixed boundary
    "n_life_fixed": "train",  # native lifelike
    "n_brians_brain": "train",  # native generations
    "n_spirals_like": "val",  # native generations, reflective
    "n_ff_mo_p0005_q00001_k1": "train",  # native forest fire
    "n_lt_RL": "train",
    "n_lt_RLR": "train",
    "n_lt_LLRR": "val",
}
CFG = DatasetConfig(
    grid=12,
    trajectories_per_rule=3,
    traj_len=6,
    horizon=96,
    agent_horizon=256,
    queries_per_traj=4,
    patterns_per_traj=4,
    pattern_size=3,
    far_fraction=0.5,
    far_n_max=10_000,
    verify_fraction=0.0,
)


# ------------------------------------------------------------------ fixtures


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny v2 dataset over FIXTURE_RULES, built with the real generator."""
    tmp = tmp_path_factory.mktemp("torch_data")
    rules = []
    for root in RULE_ROOTS:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        for r in manifest["rules"]:
            if r["rule_id"] in FIXTURE_RULES:
                rules.append({**r, "path": str(root / r["path"]), "split": FIXTURE_RULES[r["rule_id"]]})
    assert {r["rule_id"] for r in rules} == set(FIXTURE_RULES)
    (tmp / "rules").mkdir()
    (tmp / "rules" / "manifest.json").write_text(json.dumps({"rules": rules}), encoding="utf-8")
    build_dataset(tmp / "rules", tmp / "ds", CFG, splits=("train", "val"))
    return tmp / "ds"


def _det(sample: Sample) -> bool:
    return not sample.spec.is_stochastic


def _step(spec, state: WorldState) -> WorldState:
    return build_rule(spec).step(state)


def _rules_under_test() -> list:
    """Deterministic and stochastic clause rules over every boundary, incl. a nonzero fixed state."""
    rng = np.random.default_rng(7)
    specs = [r.spec for r in curated_rules()[:8]]
    for _ in range(40):
        specs.append(sample_rule(rng)[0])
    for bc in BoundaryCondition:
        specs.append(sample_rule(rng, "free")[0].model_copy(update={"boundary": bc}))
    fixed = next(s for s in specs if s.num_states >= 3 and not s.is_stochastic)
    specs.append(fixed.model_copy(update={"boundary": BoundaryCondition.FIXED, "fixed_boundary_state": 2}))
    return specs


def _pair_sample(spec, grid: np.ndarray, seed: int = 0) -> Sample:
    rng_state = make_rng_state(seed) if spec.is_stochastic else None
    nxt = _step(spec, WorldState(grid=grid, rng_state=rng_state))
    return Sample(family="clause", rule_idx=0, spec=spec, grids={"state": grid, "next": nxt.grid}, rule_key=(0,))


# ------------------------------------------------------------------ encoders


def test_one_hot_and_mask() -> None:
    g = torch.tensor([[[0, 1], [2, 3]], [[1, 1], [1, 1]]], dtype=torch.uint8)  # [K=2, 2, 2]
    oh = one_hot(g, 4)
    assert oh.shape == (2, 4, 2, 2) and oh.dtype == torch.float32
    assert torch.equal(oh.argmax(1), g.long()) and torch.all(oh.sum(1) == 1)
    masked = one_hot(g, 4, mask=torch.tensor([True, False]))
    assert torch.equal(masked[0], oh[0]) and not masked[1].any()
    assert one_hot(np.zeros((3, 5, 5), dtype=np.uint8)).shape == (3, C_MAX, 5, 5)


def test_ant_channels() -> None:
    ants = torch.tensor([[[1, 2, 3], [0, 0, NO_ANT]]])  # [B=1, K=2, 3]
    ch = ant_channels(ants, 4, 5)
    assert ch.shape == (1, 2, 4, 4, 5)
    assert ch[0, 0, 3, 1, 2] == 1 and ch[0, 0].sum() == 1
    assert not ch[0, 1].any()


def test_split_rule_matches_parts() -> None:
    spec = curated_rules()[0].spec
    g, clauses, mask = rule_embedding_parts(spec)
    tg, tc, tm = split_rule(torch.from_numpy(rule_embedding(spec))[None])
    assert np.array_equal(tg[0].numpy(), g) and np.array_equal(tc[0].numpy(), clauses)
    assert np.array_equal(tm[0].numpy(), mask)


# ------------------------------------------------------------------ transition probs


def test_transition_probs_match_engine() -> None:
    """Deterministic: one-hot of step. Stochastic: every sampled next state has p > 0, and
    empirical frequencies agree with the exact probabilities."""
    rng = np.random.default_rng(3)
    for spec in _rules_under_test():
        grid = random_grid((10, 10), [1.0 / spec.num_states] * spec.num_states, seed=rng)
        probs = clause_transition_probs(spec, grid)
        assert np.allclose(probs.sum(0), 1.0)
        if not spec.is_stochastic:
            nxt = _step(spec, WorldState(grid=grid)).grid
            assert np.array_equal(probs.argmax(0), nxt) and np.allclose(probs.max(0), 1.0)
            continue
        freq = np.zeros_like(probs)
        runs = 300
        for s in range(runs):
            nxt = _step(spec, WorldState(grid=grid, rng_state=make_rng_state(s))).grid
            assert np.all(np.take_along_axis(probs, nxt[None].astype(np.intp), 0) > 0)
            np.put_along_axis(freq, nxt[None].astype(np.intp), np.take_along_axis(freq, nxt[None].astype(np.intp), 0) + 1, 0)
        # Binomial std <= 0.5 / sqrt(300) ~ 0.029; 6 sigma bound over ~100 cells x states.
        assert np.abs(freq / runs - probs).max() < 0.18


# ------------------------------------------------------------------ augmentations commute (direct)


def test_d4_and_translate_commute_deterministic() -> None:
    rng = np.random.default_rng(11)
    for spec in _rules_under_test():
        if spec.is_stochastic:
            continue
        grid = random_grid((9, 9), [1.0 / spec.num_states] * spec.num_states, seed=rng)
        s = _pair_sample(spec, grid)
        for param in D4_ALL:
            a = D4().apply(s, param)
            assert np.array_equal(_step(a.spec, WorldState(grid=a.grids["state"])).grid, a.grids["next"]), (spec.name, param)
        if spec.boundary == BoundaryCondition.TOROIDAL:
            for shift in [(1, 0), (0, 4), (5, 7)]:
                a = Translate().apply(s, shift)
                assert np.array_equal(_step(a.spec, WorldState(grid=a.grids["state"])).grid, a.grids["next"])
        else:
            assert Translate().sample_param(rng, s) == (0, 0)


def test_permute_commutes_exactly_incl_stochastic() -> None:
    """Same seed: step(perm(R), perm(S)) == perm(step(R, S)), stochastic rules included."""
    rng = np.random.default_rng(12)
    for spec in _rules_under_test():
        grid = random_grid((9, 9), [1.0 / spec.num_states] * spec.num_states, seed=rng)
        s = _pair_sample(spec, grid, seed=5)
        for _ in range(3):
            perm = PermuteStates().sample_param(rng, s)
            a = PermuteStates().apply(s, perm)
            rng_state = make_rng_state(5) if spec.is_stochastic else None
            nxt = _step(a.spec, WorldState(grid=a.grids["state"], rng_state=rng_state)).grid
            assert np.array_equal(nxt, a.grids["next"]), (spec.name, perm)
            assert np.array_equal(rule_embedding(a.spec), rule_embedding(permute_states(spec, perm)))


def test_geometric_augs_commute_in_distribution_for_stochastic() -> None:
    """D4 / translation map the exact per-cell transition distribution onto itself."""
    rng = np.random.default_rng(13)
    stochastic = [s for s in _rules_under_test() if s.is_stochastic]
    assert len(stochastic) >= 5
    for spec in stochastic:
        grid = random_grid((9, 9), [1.0 / spec.num_states] * spec.num_states, seed=rng)
        probs = clause_transition_probs(spec, grid)
        s = Sample(family="clause", rule_idx=0, spec=spec, grids={"state": grid})
        for param in D4_ALL:
            a = D4().apply(s, param)
            assert np.allclose(clause_transition_probs(a.spec, a.grids["state"]), D4.grid(probs, *param))
        if spec.boundary == BoundaryCondition.TOROIDAL:
            a = Translate().apply(s, (3, 5))
            assert np.allclose(clause_transition_probs(a.spec, a.grids["state"]), np.roll(probs, (3, 5), (-2, -1)))


@pytest.mark.parametrize("policy", ["wrap", "halt", "bounce"])
def test_langton_d4_commutes(policy: str) -> None:
    """Rotations (and flips with R <-> L mirrored turns) commute with the ant dynamics, over many steps."""
    rng = np.random.default_rng(14)
    for turns in ["RL", "LLRR", "RLR", "RNUL"]:
        spec = LangtonSpec(turn_rules=turns, num_states=len(turns), state_names=[str(i) for i in range(len(turns))],
                           border_policy=policy)
        for _ in range(3):
            grid = (rng.random((10, 10)) < 0.2).astype(np.uint8) * rng.integers(0, len(turns), (10, 10)).astype(np.uint8)
            y, x, d = (int(v) for v in rng.integers(0, [10, 10, 4]))
            state = WorldState(grid=grid, agents=[Agent(y=y, x=x, direction=Direction(d))])
            states = [state]
            for _ in range(40):
                states.append(_step(spec, states[-1]))
            g = np.stack([st.grid for st in states])
            ants = np.array([[st.agents[0].y, st.agents[0].x, int(st.agents[0].direction)] for st in states])
            s = Sample(family="agent", rule_idx=0, spec=spec, grids={"traj": g}, ants={"traj": ants}, rule_key=(0,))
            for param in D4_ALL:
                a = D4(langton_flips=True).apply(s, param)
                cur = WorldState(grid=a.grids["traj"][0], agents=[Agent(*a.ants["traj"][0][:2], Direction(a.ants["traj"][0][2]))])
                for t in range(1, len(states)):
                    cur = _step(a.spec, cur)
                    assert np.array_equal(cur.grid, a.grids["traj"][t]), (turns, policy, param, t)
                    ant = cur.agents[0]
                    assert [ant.y, ant.x, int(ant.direction)] == a.ants["traj"][t].tolist()
                if param[1]:
                    assert a.spec.turn_rules == turns.translate(str.maketrans("RL", "LR"))
            if policy == "wrap":
                a = Translate().apply(s, (4, 7))
                cur = sample_initial_state(replace(a, grids={"traj": a.grids["traj"]}), "traj")
                for t in range(1, len(states)):
                    cur = _step(a.spec, cur)
                    assert np.array_equal(cur.grid, a.grids["traj"][t])


def test_langton_flips_off_by_default() -> None:
    s = Sample(family="agent", rule_idx=0, spec=LangtonSpec(), grids={"g": np.zeros((4, 4), np.uint8)},
               ants={"g": np.array([1, 1, 0])})
    rng = np.random.default_rng(0)
    assert all(not D4().sample_param(rng, s)[1] for _ in range(50))
    assert PermuteStates().sample_param(rng, s) == ()
    with pytest.raises(ValueError):
        D4().apply(s, (0, True))


# ------------------------------------------------------------------ datasets vs the oracle


def _check_rule_tensor(item: dict, sample: Sample) -> None:
    want = langton_embedding(sample.spec) if sample.family == "agent" else rule_embedding(sample.spec)
    assert np.array_equal(item["rule"].numpy(), want)
    assert item["num_states"] == sample.spec.num_states


@pytest.mark.parametrize("family", ["clause", "agent"])
def test_step_pairs_augmented_match_dynamics(data_dir: Path, family: str) -> None:
    ds = StepPairDataset(data_dir / "train.npz", family=family, transform=default_augment(family, langton_flips=True), seed=1)
    assert len(ds) > 0
    for idx in range(0, len(ds), max(1, len(ds) // 60)):
        s = ds.get_sample(idx)
        _check_rule_tensor(ds[idx], s)
        if _det(s):
            nxt = _step(s.spec, sample_initial_state(s, "state"))
            assert np.array_equal(nxt.grid, s.grids["next"]), (s.rule_idx, idx)
            if family == "agent":
                a = nxt.agents[0]
                assert [a.y, a.x, int(a.direction)] == s.ants["next"].tolist()
        else:
            p = clause_transition_probs(s.spec, s.grids["state"])
            assert np.all(np.take_along_axis(p, s.grids["next"][None].astype(np.intp), 0) > 0)


@pytest.mark.parametrize("family", ["clause", "agent"])
def test_query_labels_under_augmentation(data_dir: Path, family: str) -> None:
    ds = QueryDataset(data_dir / "train.npz", family=family, transform=default_augment(family, langton_flips=True), seed=2)
    checked = 0
    for idx in range(0, len(ds), max(1, len(ds) // 40)):
        s = ds.get_sample(idx)
        if not _det(s):
            continue
        oracle = AutomataOracle(SimulationEngine(s.spec, sample_initial_state(s), store_history=False))
        st = oracle.state_at(s.labels["n"])
        assert np.array_equal(st.grid, s.grids["state_n"])
        assert np.array_equal(np.bincount(st.grid.ravel(), minlength=C_MAX), s.counts["counts"])
        if family == "agent":
            a = st.agents[0]
            assert [a.y, a.x, int(a.direction)] == s.ants["ant_n"].tolist()
        checked += 1
    assert checked >= 10


@pytest.mark.parametrize("family", ["clause", "agent"])
def test_trajectory_labels_under_augmentation(data_dir: Path, family: str) -> None:
    ds = TrajectoryDataset(data_dir / "train.npz", family=family, transform=default_augment(family, langton_flips=True), seed=3)
    horizon = CFG.agent_horizon if family == "agent" else CFG.horizon
    for idx in range(len(ds)):
        s = ds.get_sample(idx)
        if not _det(s):
            assert REGIMES[s.labels["regime"]] == "stochastic_no_exact_cycle"
            continue
        oracle = AutomataOracle(SimulationEngine(s.spec, sample_initial_state(s), store_history=False))
        c = oracle.cycle(horizon)
        assert REGIMES.index(c.regime) == s.labels["regime"]
        T = -1 if c.transient_t is None else c.transient_t
        L = -1 if c.period_l is None else c.period_l
        assert (T, L) == (s.labels["T"], s.labels["L"])
        st = oracle.stability(horizon)
        assert st.reached == s.labels["stable"]


@pytest.mark.parametrize("family", ["clause", "agent"])
def test_pattern_labels_under_augmentation(data_dir: Path, family: str) -> None:
    ds = PatternDataset(data_dir / "train.npz", family=family, transform=default_augment(family, langton_flips=True), seed=4)
    checked = 0
    for idx in range(0, len(ds), max(1, len(ds) // 40)):
        s = ds.get_sample(idx)
        if not _det(s):
            continue
        oracle = AutomataOracle(SimulationEngine(s.spec, sample_initial_state(s), store_history=False))
        r = oracle.occurs(s.patterns["pattern"], s.labels["n"])
        assert r.found == s.labels["found"]
        assert (r.first_step if r.found else -1) == s.labels["t_hit"]
        checked += 1
    assert checked >= 10


# ------------------------------------------------------------------ shapes, masks, determinism


def test_shapes_masks_and_k(data_dir: Path) -> None:
    for family, rdim in (("clause", EMBED_DIM), ("agent", LANGTON_DIM)):
        ds = QueryDataset(data_dir / "train.npz", family=family, transform=default_augment(family), seed=5)
        ks = set()
        for idx in range(len(ds)):
            it = ds[idx]
            k = int(it["k"])
            ks.add(k)
            assert it["frames"].shape == (K_WARMUP, CFG.grid, CFG.grid) and it["frames"].dtype == torch.uint8
            assert it["frame_mask"].tolist() == [i < k for i in range(K_WARMUP)]
            assert not it["frames"][k:].any()
            assert it["rule"].shape == (rdim,) and it["counts"].shape == (C_MAX,)
            assert int(it["counts"].sum()) == CFG.grid**2
            assert bool(it["n_in_warmup"]) == (int(it["n"]) < k)
            if family == "agent":
                assert it["ants"].shape == (K_WARMUP, 3)
                assert (it["ants"][k:, 2] == NO_ANT).all() and (it["ants"][:k, 2] >= 0).all()
        assert ks == set(range(1, K_WARMUP + 1))
    fixed = TrajectoryDataset(data_dir / "train.npz", k_range=(4, 4))
    assert all(int(fixed[i]["k"]) == 4 for i in range(len(fixed)))
    with pytest.raises(ValueError):
        TrajectoryDataset(data_dir / "train.npz", k_range=(0, 4))


def test_collate_batch(data_dir: Path) -> None:
    from torch.utils.data import DataLoader

    for cls in (StepPairDataset, TrajectoryDataset, QueryDataset, PatternDataset):
        for family in ("clause", "agent"):
            ds = cls(data_dir / "train.npz", family=family, transform=default_augment(family))
            batch = next(iter(DataLoader(ds, batch_size=4, shuffle=False)))
            assert all(v.shape[0] == 4 for v in batch.values())


def test_determinism(data_dir: Path) -> None:
    def items(seed: int, epoch: int) -> list[dict]:
        ds = PatternDataset(data_dir / "train.npz", transform=default_augment("clause"), seed=seed)
        ds.set_epoch(epoch)
        return [ds[i] for i in range(0, len(ds), 7)]

    def same(a: list[dict], b: list[dict]) -> bool:
        return all(all(torch.equal(x[k], y[k]) for k in x) for x, y in zip(a, b))

    a = items(9, 0)
    assert same(a, items(9, 0))
    ds = PatternDataset(data_dir / "train.npz", transform=default_augment("clause"), seed=9)
    assert all(torch.equal(ds[i]["frames"], ds[i]["frames"]) for i in (3, 0, 3))  # order independent
    assert not same(a, items(9, 1)) and not same(a, items(10, 0))


def test_val_split_and_native_embedding(data_dir: Path) -> None:
    """Native kinds get the canonical R; the val file indexes the same global rule table."""
    ds = TrajectoryDataset(data_dir / "val.npz")
    kinds = set()
    for i in range(len(ds)):
        s = ds.get_sample(i)
        kinds.add(s.spec.kind)
        assert np.array_equal(ds[i]["rule"].numpy(), rule_embedding(to_clause_spec(s.spec)))
    assert {"custom", "generations"} <= kinds


# ------------------------------------------------------------------ on the fly


def test_on_the_fly_pairs() -> None:
    ds = OnTheFlyStepDataset(seed=3, grid=10, epoch_size=40, pairs_per_rule=4, transform=default_augment("clause"))
    items = list(ds.iter_shard(0, 1))
    assert len(items) == 40 and all(int(it["rule_idx"]) == -1 for it in items)
    again = list(OnTheFlyStepDataset(seed=3, grid=10, epoch_size=40, pairs_per_rule=4,
                                     transform=default_augment("clause")).iter_shard(0, 1))
    assert all(all(torch.equal(a[k], b[k]) for k in a) for a, b in zip(items, again))
    shards = [list(ds.iter_shard(w, 3)) for w in range(3)]
    assert sum(map(len, shards)) == 40
    assert not torch.equal(shards[0][0]["state"], shards[1][0]["state"])
    # Pairs follow the rule given by R (deterministic ones exactly).
    for it in items:
        assert it["state"].shape == (10, 10) and it["rule"].shape == (EMBED_DIM,)


def test_on_the_fly_pairs_follow_dynamics() -> None:
    ds = OnTheFlyStepDataset(seed=4, grid=10, epoch_size=24, pairs_per_rule=3)
    rng_check = 0
    # Re-run the generator logic with transforms that record the sample.
    seen: list[Sample] = []

    def record(sample: Sample, rng: np.random.Generator) -> Sample:
        out = default_augment("clause")(sample, rng)
        seen.append(out)
        return out

    ds.transform = record
    list(ds.iter_shard(0, 1))
    for s in seen:
        if s.spec.is_stochastic:
            p = clause_transition_probs(s.spec, s.grids["state"])
            assert np.all(np.take_along_axis(p, s.grids["next"][None].astype(np.intp), 0) > 0)
        else:
            assert np.array_equal(_step(s.spec, WorldState(grid=s.grids["state"])).grid, s.grids["next"])
            rng_check += 1
    assert rng_check > 0


def test_on_the_fly_excludes_heldout() -> None:
    held = heldout_fingerprints(RULE_ROOTS)
    assert len(held) > 50
    # Exclude everything the sampler would draw first: those rules must be rejected and replaced.
    rng = np.random.default_rng(np.random.SeedSequence([5, 0, 0]))
    first = rule_fingerprint(sample_rule(rng)[0])
    ds = OnTheFlyStepDataset(seed=5, grid=8, epoch_size=4, pairs_per_rule=4, exclude=frozenset({first}) | held)
    list(ds.iter_shard(0, 1))
    assert ds.rejected >= 1


def test_compose_explicit_params() -> None:
    spec = parse_spec(curated_rules()[0].spec.model_dump())
    grid = random_grid((8, 8), [0.6, 0.4], seed=1)
    s = _pair_sample(spec, grid)
    aug = Compose([D4(), Translate(), PermuteStates()])
    a = aug.apply(s, [(1, True), (2, 3), (1, 0)])
    assert np.array_equal(_step(a.spec, WorldState(grid=a.grids["state"])).grid, a.grids["next"])
    assert a.rule_key == (0, ("perm", (1, 0)))

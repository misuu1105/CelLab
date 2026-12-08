"""Oracle-labeled Lab 11 dataset: (S_0:k, R, N) -> Q1..Q5 labels.

For every rule in the rule manifest(s) we run `trajectories_per_rule` seeded
soups. Each trajectory is simulated once with a history-keeping
`SimulationEngine` on the rule's **native** spec; labels come from the Lab 6
oracle:

- Q2 (stability) and Q5 (transient T, period L, regime) per trajectory, from
  `AutomataOracle.stability(horizon)` and `.cycle(horizon)`.
- Q1 (state at N) and Q4 (counts per state at N) per query, from
  `engine.state_at(N)` (the oracle's own Q1 path, with modular fast-forward).
  N is log-uniform in [1, horizon]; trajectories that closed a cycle also get
  "far" queries with N up to `far_n_max`, labeled in O(1) via (T, L).
- Q3 (pattern occurrence) per pattern query, matched against the stored
  history with the oracle's own matcher. Pattern kinds (`PATTERN_KINDS`):
  ``crop`` (a crop of S_t, t <= N: always found), ``perturbed`` (a crop with
  one cell changed), ``noise`` (i.i.d. from the initial densities) and, from
  v2 on, ``late_crop`` (a crop of S_t with t >= 4 whose oracle first hit is
  >= 4, so it is not already visible in a k <= 4 warmup).

Two rule families (see `cel_ai.canonical`):

- clause family (lifelike, generations, forest_fire, custom): arrays without
  prefix, rule vector `rule_embed` (canonicalised, so a native LifeLikeSpec
  gets the same R as the equivalent custom spec).
- agent family (langton): arrays prefixed ``lt_``, rule vector
  `lt_rule_embed`. Same labels plus the ant trajectory `lt_ant_traj`
  [m, traj_len, 3] = (y, x, dir) and the ant at N, `lt_q_ant`. Q3 patterns
  match colours only. Q2/Q5 use `agent_horizon`.

Rule tables (`rule_*`, `lt_rule_embed`) are global: every split file stores
all of them and `rule_idx` / `lt_rule_idx` index into them.

A random `verify_fraction` of Q1/Q3/Q4 labels is recomputed through the public
oracle API and must agree exactly.

Everything is deterministic: the seed of trajectory j of rule r is derived from
(seed, crc32(rule_id), j), so results don't depend on worker count or order.
`DatasetConfig(version=1)` reproduces the v1 pattern mix (and v1 arrays) exactly.
"""

from __future__ import annotations

import json
import zlib
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cel_ai.canonical import RuleFamily, rule_family
from cel_ai.rule_embedding import C_MAX, EMBED_DIM, LANGTON_DIM, langton_embedding, rule_embedding
from cel_core.engine import SimulationEngine
from cel_core.init_world import random_grid
from cel_core.oracle import AutomataOracle
from cel_core.rules import make_rng_state
from cel_core.spec import BaseAutomatonSpec, parse_spec
from cel_core.types import Agent, BoundaryCondition, Direction, WorldState

REGIMES = ("fixed_point", "periodic", "no_cycle_within_limit", "stochastic_no_exact_cycle")
# Indices 0..2 keep their v1 meaning, so v1 `p_kind` values stay valid.
PATTERN_KINDS = ("crop", "perturbed", "noise", "late_crop")
CROP, PERTURBED, NOISE, LATE_CROP = range(4)
PATTERN_MIX_V1 = (0.5, 0.25, 0.25)  # crop, perturbed, noise
PATTERN_MIX_V2 = (0.3, 0.2, 0.2, 0.3)  # crop, perturbed, noise, late_crop
LATE_MIN_STEP = 4  # = max warmup length k; late_crop first hits are >= this
LATE_RETRIES = 10
SPLITS = ("train", "val", "test", "test_ood")
FAMILY_PREFIX: dict[str, str] = {"clause": "", "agent": "lt_"}


@dataclass(frozen=True)
class DatasetConfig:
    grid: int = 32
    trajectories_per_rule: int = 16
    traj_len: int = 32  # stored steps 0..traj_len-1 (warmup S_0:k and Q1 jump pairs)
    horizon: int = 1024  # Q2/Q5 search limit and near-N range for Q1/Q3/Q4 (clause family)
    queries_per_traj: int = 8  # Q1/Q4 queries
    far_fraction: float = 0.25  # share of Q1/Q4 queries with N > horizon (cycled runs only)
    far_n_max: int = 1_000_000
    patterns_per_traj: int = 8  # Q3 queries
    pattern_size: int = 4
    density_concentration: float = 50.0  # Dirichlet jitter of init densities; 0 = exact
    seed: int = 2026
    verify_fraction: float = 0.02
    version: int = 2  # 1 = v1 pattern mix (no late_crop), v1 rule-table layout
    agent_horizon: int = 4096  # Q2/Q5 limit and near-N range for the agent family


@dataclass
class RuleEntry:
    rule_id: str
    spec: BaseAutomatonSpec
    densities: dict[int, float]
    split: str
    bucket: str
    group: str  # manifest "family": generator group (lifelike, free, forest_fire, langton, ...)

    @property
    def kind(self) -> str:
        return self.spec.kind

    @property
    def family(self) -> RuleFamily:
        fam = rule_family(self.spec)
        assert fam is not None, self.rule_id
        return fam


def load_rule_set(roots: Path | str | Sequence[Path | str]) -> list[RuleEntry]:
    """Read manifest.json of each root and every spec it lists, validated through parse_spec.

    Any kind with a model family (`cel_ai.canonical.rule_family`) is accepted.
    Rule ids must be unique across roots.
    """
    if isinstance(roots, (str, Path)):
        roots = [roots]
    out: list[RuleEntry] = []
    for root in map(Path, roots):
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        for r in manifest["rules"]:
            spec = parse_spec(json.loads((root / r["path"]).read_text(encoding="utf-8")))
            if rule_family(spec) is None:
                raise TypeError(f"{r['rule_id']}: kind {spec.kind!r} has no model family")
            out.append(
                RuleEntry(
                    rule_id=r["rule_id"],
                    spec=spec,
                    densities={int(k): float(v) for k, v in r["init_densities"].items()},
                    split=r["split"],
                    bucket=r["bucket"],
                    group=r["family"],
                )
            )
    dup = [k for k, c in Counter(r.rule_id for r in out).items() if c > 1]
    if dup:
        raise ValueError(f"duplicate rule ids across manifests: {dup}")
    return out


# ------------------------------------------------------------------ helpers


def _traj_rng(seed: int, rule_id: str, j: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(rule_id.encode()), j]))


def _jitter_densities(
    rng: np.random.Generator, densities: dict[int, float], conc: float
) -> dict[int, float]:
    states = [s for s, p in densities.items() if p > 0]
    if conc <= 0 or len(states) < 2:
        return dict(densities)
    p = np.array([densities[s] for s in states])
    q = rng.dirichlet(conc * p / p.sum())
    q = np.maximum(q, 0.0)
    q /= q.sum()
    return {s: float(v) for s, v in zip(states, q)}


def _log_uniform_int(rng: np.random.Generator, lo: int, hi: int) -> int:
    return int(min(hi, max(lo, np.floor(np.exp(rng.uniform(np.log(lo), np.log(hi + 1)))))))


def _crop(grid: np.ndarray, y: int, x: int, size: int, wrap: bool) -> np.ndarray:
    if wrap:
        ys = (np.arange(y, y + size) % grid.shape[0])[:, None]
        xs = (np.arange(x, x + size) % grid.shape[1])[None, :]
        return grid[ys, xs]
    return grid[y : y + size, x : x + size]


def _random_crop(rng: np.random.Generator, grid: np.ndarray, k: int, wrap: bool) -> np.ndarray:
    h, w = grid.shape
    y = int(rng.integers(0, h if wrap else h - k + 1))
    x = int(rng.integers(0, w if wrap else w - k + 1))
    return _crop(grid, y, x, k, wrap).copy()


def _first_hit(history: list[WorldState], pattern: np.ndarray, n: int, wrap: bool) -> int:
    """First step in [0, n] whose grid contains `pattern`; -1 if none.

    `history` holds every distinct state from step 0 until the cycle closed (or
    the horizon), so scanning it is the same scan AutomataOracle.occurs runs.
    """
    pat = pattern.astype(np.int16)
    for state in history:
        if state.step > n:
            break
        if AutomataOracle._match(state.grid, pat, False, wrap):
            return state.step
    return -1


def _sample_pattern(
    rng: np.random.Generator,
    cfg: DatasetConfig,
    history: list[WorldState],
    n: int,
    dens: dict[int, float],
    num_states: int,
    wrap: bool,
) -> tuple[int, np.ndarray, int, bool]:
    """Draw one Q3 pattern; return (kind, pattern, first_hit, late_crop_fell_back).

    The v1 branch consumes the RNG exactly as v1 did. A late_crop that finds no
    crop with first hit >= LATE_MIN_STEP in LATE_RETRIES tries (or has no step
    >= LATE_MIN_STEP to crop from) falls back to a plain crop, stored as kind
    ``crop`` with the fallback flag set.
    """
    k = cfg.pattern_size
    last = len(history) - 1
    if cfg.version == 1:
        kind = int(rng.choice(3, p=list(PATTERN_MIX_V1)))
    else:
        kind = int(rng.choice(len(PATTERN_KINDS), p=list(PATTERN_MIX_V2)))

    fell_back = False
    if kind == LATE_CROP:
        hi = min(n, last)
        if hi >= LATE_MIN_STEP:
            for _ in range(LATE_RETRIES):
                t_src = int(rng.integers(LATE_MIN_STEP, hi + 1))
                pat = _random_crop(rng, history[t_src].grid, k, wrap)
                hit = _first_hit(history, pat, n, wrap)
                if hit >= LATE_MIN_STEP:
                    return LATE_CROP, pat, hit, False
        kind, fell_back = CROP, True

    if kind == NOISE:
        states = np.array(sorted(dens))
        probs = np.array([dens[s] for s in states])
        pat = rng.choice(states, size=(k, k), p=probs / probs.sum()).astype(np.uint8)
    else:
        t_src = int(rng.integers(0, min(n, last) + 1))
        pat = _random_crop(rng, history[t_src].grid, k, wrap)
        if kind == PERTURBED:
            cy, cx = rng.integers(0, k, size=2)
            pat[cy, cx] = (int(pat[cy, cx]) + int(rng.integers(1, num_states))) % num_states
    return kind, pat, _first_hit(history, pat, n, wrap), fell_back


# --------------------------------------------------------------- per rule


def _generate(entry: RuleEntry, rule_index: int, cfg: DatasetConfig) -> dict[str, np.ndarray]:
    """Simulate and label all trajectories of one rule (either family), unprefixed keys."""
    spec = entry.spec
    agent = entry.family == "agent"
    h = w = cfg.grid
    # Same wrap rule as AutomataOracle.occurs (spec.boundary), also for Langton.
    wrap = spec.boundary == BoundaryCondition.TOROIDAL
    horizon = cfg.agent_horizon if agent else cfg.horizon
    k = cfg.pattern_size
    m = cfg.trajectories_per_rule

    traj = np.zeros((m, cfg.traj_len, h, w), dtype=np.uint8)
    t_seed = np.zeros(m, dtype=np.int64)
    t_dens = np.zeros((m, C_MAX), dtype=np.float32)
    q2_stable = np.zeros(m, dtype=bool)
    q2_t = np.full(m, -1, dtype=np.int32)
    q5_cycle = np.zeros(m, dtype=bool)
    q5_T = np.full(m, -1, dtype=np.int32)
    q5_L = np.full(m, -1, dtype=np.int32)
    q5_regime = np.zeros(m, dtype=np.int8)

    nq, npat = cfg.queries_per_traj, cfg.patterns_per_traj
    q_traj = np.repeat(np.arange(m, dtype=np.int32), nq)
    q_n = np.zeros(m * nq, dtype=np.int64)
    q_far = np.zeros(m * nq, dtype=bool)
    q_state = np.zeros((m * nq, h, w), dtype=np.uint8)
    q_counts = np.zeros((m * nq, C_MAX), dtype=np.int32)

    p_traj = np.repeat(np.arange(m, dtype=np.int32), npat)
    p_n = np.zeros(m * npat, dtype=np.int64)
    p_pattern = np.zeros((m * npat, k, k), dtype=np.uint8)
    p_kind = np.zeros(m * npat, dtype=np.int8)
    p_found = np.zeros(m * npat, dtype=bool)
    p_t_hit = np.full(m * npat, -1, dtype=np.int32)
    p_fallback = np.zeros(m * npat, dtype=bool)

    ant_traj = np.zeros((m, cfg.traj_len, 3), dtype=np.int16)
    q_ant = np.zeros((m * nq, 3), dtype=np.int16)

    def ant_row(state: WorldState) -> tuple[int, int, int]:
        a = state.agents[0]
        return a.y, a.x, int(a.direction)

    n_verified = 0
    for j in range(m):
        rng = _traj_rng(cfg.seed, entry.rule_id, j)
        seed = int(rng.integers(0, 2**31 - 1))
        dens = entry.densities if j == 0 else _jitter_densities(rng, entry.densities, cfg.density_concentration)
        grid0 = random_grid((h, w), dens, seed=seed)
        agents: list[Agent] = []
        if agent:
            y, x, d = (int(v) for v in rng.integers(0, [h, w, 4]))
            agents = [Agent(y=y, x=x, direction=Direction(d))]
        rng_state = make_rng_state(seed) if spec.is_stochastic else None
        init = WorldState(grid=grid0, agents=agents, rng_state=rng_state)
        engine = SimulationEngine(spec, init, store_history=True)
        oracle = AutomataOracle(engine)
        t_seed[j] = seed
        for s, p in dens.items():
            t_dens[j, s] = p

        # Q5 / Q2 (each replays from S_0 with its own tracker)
        c = oracle.cycle(horizon)
        q5_cycle[j] = c.has_cycle
        q5_T[j] = -1 if c.transient_t is None else c.transient_t
        q5_L[j] = -1 if c.period_l is None else c.period_l
        q5_regime[j] = REGIMES.index(c.regime)
        st = oracle.stability(horizon)
        q2_stable[j] = st.reached
        q2_t[j] = -1 if st.step is None else st.step

        # Fill history up to the horizon (stops early once the cycle closes).
        engine.run(horizon)
        for t in range(cfg.traj_len):
            s_t = engine.state_at(t)
            traj[j, t] = s_t.grid
            if agent:
                ant_traj[j, t] = ant_row(s_t)
        history = engine.history

        # Q1 / Q4
        for i in range(nq):
            qi = j * nq + i
            far = c.has_cycle and rng.random() < cfg.far_fraction
            n = _log_uniform_int(rng, horizon + 1, cfg.far_n_max) if far else _log_uniform_int(rng, 1, horizon)
            s_n = engine.state_at(n)
            g = s_n.grid
            q_n[qi], q_far[qi] = n, far
            q_state[qi] = g
            if agent:
                q_ant[qi] = ant_row(s_n)
            q_counts[qi, : spec.num_states] = np.bincount(g.ravel(), minlength=spec.num_states)[: spec.num_states]
            if rng.random() < cfg.verify_fraction:
                s_idx = int(rng.integers(spec.num_states))
                ref = AutomataOracle(SimulationEngine(spec, engine.initial_state, store_history=False))
                ref_n = ref.state_at(n)
                assert np.array_equal(ref_n.grid, g), (entry.rule_id, j, n)
                assert ref_n.agents == s_n.agents, (entry.rule_id, j, n)
                assert ref.count_at(s_idx, n).count == q_counts[qi, s_idx], (entry.rule_id, j, n)
                n_verified += 1

        # Q3
        for i in range(npat):
            pi = j * npat + i
            n = _log_uniform_int(rng, 1, horizon)
            kind, pat, hit, fell_back = _sample_pattern(rng, cfg, history, n, dens, spec.num_states, wrap)
            p_n[pi], p_kind[pi], p_pattern[pi], p_fallback[pi] = n, kind, pat, fell_back
            p_found[pi], p_t_hit[pi] = hit >= 0, hit
            if rng.random() < cfg.verify_fraction:
                r = oracle.occurs(pat, n)
                assert r.found == (hit >= 0) and (r.first_step if r.found else -1) == hit, (entry.rule_id, j, n)
                n_verified += 1

    out = {
        "rule_idx": np.full(m, rule_index, dtype=np.int32),
        "traj_seed": t_seed,
        "traj_densities": t_dens,
        "traj": traj,
        "q2_stable": q2_stable,
        "q2_t": q2_t,
        "q5_has_cycle": q5_cycle,
        "q5_T": q5_T,
        "q5_L": q5_L,
        "q5_regime": q5_regime,
        "q_traj": q_traj,
        "q_n": q_n,
        "q_far": q_far,
        "q_state": q_state,
        "q_counts": q_counts,
        "p_traj": p_traj,
        "p_n": p_n,
        "p_pattern": p_pattern,
        "p_kind": p_kind,
        "p_found": p_found,
        "p_t_hit": p_t_hit,
    }
    if cfg.version >= 2:
        out["p_late_fallback"] = p_fallback
    if agent:
        out["ant_traj"] = ant_traj
        out["q_ant"] = q_ant
    prefix = FAMILY_PREFIX[entry.family]
    return {prefix + key: v for key, v in out.items()} | {"_verified": np.array(n_verified)}


def generate_rule(entry: RuleEntry, rule_index: int, cfg: DatasetConfig) -> dict[str, np.ndarray]:
    """Simulate and label all trajectories of one clause-family rule. Pure function of its inputs."""
    if entry.family != "clause":
        raise TypeError(f"{entry.rule_id}: generate_rule takes clause-family rules, got {entry.kind!r}")
    return _generate(entry, rule_index, cfg)


def generate_langton(entry: RuleEntry, rule_index: int, cfg: DatasetConfig) -> dict[str, np.ndarray]:
    """Simulate and label all trajectories of one Langton rule; keys are prefixed ``lt_``.

    Each trajectory starts from a sparse colour soup (the rule's init densities)
    with one ant at a random cell and direction.
    """
    if entry.family != "agent":
        raise TypeError(f"{entry.rule_id}: generate_langton takes agent-family rules, got {entry.kind!r}")
    return _generate(entry, rule_index, cfg)


def _job(args: tuple[RuleEntry, int, DatasetConfig]) -> dict[str, np.ndarray]:
    return _generate(*args)


def concat_parts(parts: list[dict[str, np.ndarray]], prefix: str = "") -> dict[str, np.ndarray]:
    """Concatenate per-rule arrays of one family, re-basing q_traj / p_traj to global trajectory indices."""
    out: dict[str, list[np.ndarray]] = {}
    offset = 0
    for part in parts:
        m = len(part[prefix + "rule_idx"])
        for key, arr in part.items():
            if key == "_verified":
                continue
            if key in (prefix + "q_traj", prefix + "p_traj"):
                arr = arr + offset
            out.setdefault(key, []).append(arr)
        offset += m
    return {k: np.concatenate(v) for k, v in out.items()}


def build_dataset(
    rule_root: Path | str | Sequence[Path | str],
    out_dir: Path | str,
    cfg: DatasetConfig,
    workers: int = 1,
    splits: tuple[str, ...] = SPLITS,
    limit_rules: int | None = None,
    progress: bool = False,
) -> dict[str, Any]:
    """Generate one compressed NPZ per split plus meta.json; return the meta dict."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rules = [r for r in load_rule_set(rule_root) if r.split in splits]
    if limit_rules is not None:
        rules = rules[:limit_rules]
    if cfg.version == 1 and any(r.family != "clause" for r in rules):
        raise ValueError("version 1 supports clause-family rules only")

    jobs = [(r, i, cfg) for i, r in enumerate(rules)]
    # Slowest (agent, long horizon) jobs first for better load balance; results are re-ordered.
    order = sorted(range(len(jobs)), key=lambda i: rules[i].family != "agent")
    parts: list[dict[str, np.ndarray]] = [{} for _ in jobs]
    done = 0

    def _tick() -> None:
        if progress and (done % 25 == 0 or done == len(jobs)):
            print(f"  {done}/{len(jobs)} rules", flush=True)

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, part in zip(order, ex.map(_job, [jobs[i] for i in order], chunksize=1)):
                parts[i] = part
                done += 1
                _tick()
    else:
        for i in order:
            parts[i] = _job(jobs[i])
            done += 1
            _tick()

    tables = _rule_tables(rules, cfg)
    stats: dict[str, Any] = {}
    for split in splits:
        data: dict[str, np.ndarray] = {}
        split_stats: dict[str, Any] = {}
        for fam, prefix in FAMILY_PREFIX.items():
            idx = [i for i, r in enumerate(rules) if r.split == split and r.family == fam]
            if not idx:
                continue
            fam_data = concat_parts([parts[i] for i in idx], prefix)
            data |= fam_data
            split_stats[fam] = _split_stats(fam_data, prefix, rules, len(idx))
        if not data:
            continue
        # rule_idx stays global: it indexes the rule_* tables stored in every split file.
        np.savez_compressed(out_dir / f"{split}.npz", **tables, **data)
        stats[split] = split_stats["clause"] if cfg.version == 1 else split_stats

    meta = {
        "version": cfg.version,
        "config": asdict(cfg),
        "rule_root": [str(p) for p in rule_root] if not isinstance(rule_root, (str, Path)) else str(rule_root),
        "num_rules": len(rules),
        "num_rules_by_kind": dict(sorted(Counter(r.kind for r in rules).items())),
        "embed_dim": EMBED_DIM,
        "langton_dim": LANGTON_DIM,
        "c_max": C_MAX,
        "regimes": list(REGIMES),
        "pattern_kinds": list(PATTERN_KINDS if cfg.version >= 2 else PATTERN_KINDS[:3]),
        "verified_labels": int(sum(int(p["_verified"]) for p in parts)),
        "splits": stats,
    }
    if cfg.version == 1:
        for key in ("num_rules_by_kind", "langton_dim"):
            meta.pop(key)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def _rule_tables(rules: list[RuleEntry], cfg: DatasetConfig) -> dict[str, np.ndarray]:
    """Global per-rule arrays stored in every split file."""
    clause = [r.family == "clause" for r in rules]
    embed = np.zeros((len(rules), EMBED_DIM), dtype=np.float32)
    lt_embed = np.zeros((len(rules), LANGTON_DIM), dtype=np.float32)
    for i, r in enumerate(rules):
        if clause[i]:
            embed[i] = rule_embedding(r.spec)  # canonicalised; identical to v1 for custom specs
        else:
            lt_embed[i] = langton_embedding(r.spec)  # type: ignore[arg-type]
    tables = {
        "rule_ids": np.array([r.rule_id for r in rules]),
        "rule_embed": embed,
        "rule_num_states": np.array([r.spec.num_states for r in rules], dtype=np.int32),
        "rule_bucket": np.array([r.bucket for r in rules]),
        "rule_split": np.array([r.split for r in rules]),
    }
    if cfg.version == 1:
        tables["rule_family"] = np.array([r.group for r in rules])  # v1 layout: generator group
        return tables
    tables |= {
        "rule_family": np.array([r.family for r in rules]),  # "clause" | "agent"
        "rule_kind": np.array([r.kind for r in rules]),  # native spec kind
        "rule_group": np.array([r.group for r in rules]),  # generator group from the manifest
        "rule_stochastic": np.array([r.spec.is_stochastic for r in rules]),
        "rule_spec_json": np.array([r.spec.model_dump_json() for r in rules]),
        "lt_rule_embed": lt_embed,
    }
    return tables


def _rate(mask: np.ndarray) -> float | None:
    return round(float(mask.mean()), 4) if mask.size else None


def _split_stats(
    data: dict[str, np.ndarray], prefix: str, rules: list[RuleEntry], n_rules: int
) -> dict[str, Any]:
    d = {k.removeprefix(prefix): v for k, v in data.items()}
    regimes = np.bincount(d["q5_regime"], minlength=len(REGIMES))
    kinds = np.array([rules[i].kind for i in d["rule_idx"]])
    out: dict[str, Any] = {
        "rules": n_rules,
        "trajectories": int(len(d["rule_idx"])),
        "q1q4_queries": int(len(d["q_n"])),
        "q1q4_far_queries": int(d["q_far"].sum()),
        "q3_queries": int(len(d["p_n"])),
        "q3_found_rate": _rate(d["p_found"]),
        "q3_found_rate_by_kind": {
            k: _rate(d["p_found"][d["p_kind"] == i]) for i, k in enumerate(PATTERN_KINDS) if (d["p_kind"] == i).any()
        },
        "q2_stable_rate": _rate(d["q2_stable"]),
        "q5_regimes": {r: int(c) for r, c in zip(REGIMES, regimes)},
        "q5_T_median": float(np.median(d["q5_T"][d["q5_has_cycle"]])) if d["q5_has_cycle"].any() else None,
        "q5_L_max": int(d["q5_L"].max()),
    }
    if "p_late_fallback" in d:
        out["q3_queries_by_kind"] = {k: int((d["p_kind"] == i).sum()) for i, k in enumerate(PATTERN_KINDS)}
        late = d["p_kind"] == LATE_CROP
        out["q3_late_crop_fallbacks"] = int(d["p_late_fallback"].sum())
        out["q3_late_crop_first_hit_min"] = int(d["p_t_hit"][late].min()) if late.any() else None
        p_traj_kind = kinds[d["p_traj"]]
        out["by_kind"] = {}
        for kind in sorted(set(kinds.tolist())):
            tm = kinds == kind
            pm = p_traj_kind == kind
            out["by_kind"][kind] = {
                "rules": int(len(set(d["rule_idx"][tm].tolist()))),
                "trajectories": int(tm.sum()),
                "q2_stable_rate": _rate(d["q2_stable"][tm]),
                "q5_regimes": {
                    r: int(c) for r, c in zip(REGIMES, np.bincount(d["q5_regime"][tm], minlength=len(REGIMES)))
                },
                "q3_found_rate": _rate(d["p_found"][pm]),
            }
    return out


__all__ = [
    "FAMILY_PREFIX",
    "LATE_MIN_STEP",
    "PATTERN_KINDS",
    "REGIMES",
    "SPLITS",
    "DatasetConfig",
    "RuleEntry",
    "build_dataset",
    "concat_parts",
    "generate_langton",
    "generate_rule",
    "load_rule_set",
]

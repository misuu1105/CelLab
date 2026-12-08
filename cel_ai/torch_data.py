"""Torch data layer for the Lab 11 models: v2 NPZ files -> model-ready tensors.

Needs the optional `[ai]` extra (torch); `cel_ai/__init__.py` does not import it.

Datasets (one family each, ``family="clause"`` or ``"agent"``):

- `StepPairDataset`: ``(S_t, R) -> S_{t+1}`` from the stored trajectories.
- `OnTheFlyTrajectoryDataset`: unlimited clause-family ``(S_0:k, R) -> Q2/Q5``
  items from sampled rules, labelled by the oracle on the fly (step 5).
- `OnTheFlyStepDataset`: unlimited clause-family pairs from `cel_ai.rule_sampler`
  rules and `random_grid` soups, stepped with cel_core. Seeded per worker.
- `TrajectoryDataset`: ``(S_0:k, R) -> Q2/Q5 labels``.
- `QueryDataset`: ``(S_0:k, R, N) -> S_N, counts`` (Q1/Q4).
- `PatternDataset`: ``(S_0:k, R, N, P) -> found, t_hit`` (Q3).

Warmup: every warmup item draws k uniformly from `k_range` (default 1..4).
Frames are left-aligned, ``frames[i] = S_i`` for i < k, the rest are zeros, and
``frame_mask[i] = i < k``. For the agent family the warmup ants are ``ants[i] =
(y, x, dir)`` with ``dir = -1`` on padded frames.

Grids come out as uint8 tensors ``[..., H, W]``. Models expand them on device
with `one_hot` (and `ant_channels` for the ant), which keeps host->device
traffic 16x smaller than shipping float one-hots.

Rule tensors: ``rule`` is the flat clause embedding (EMBED_DIM; split it with
`split_rule`) or the Langton embedding (LANGTON_DIM). Clause items also carry
``num_states``, ``boundary`` / ``neighborhood`` indices (in the
`cel_ai.rule_embedding` order) and ``fixed_state``, which the step-4 count conv
needs.

Augmentations (`D4`, `Translate`, `PermuteStates`, combined with `Compose`)
act on a numpy `Sample` before tensor conversion and transform every grid,
pattern, ant, count vector and the rule consistently:

- `D4`: the 8 rotations/flips. Valid for every clause rule (all three paddings
  are symmetric). For Langton, rotations turn the ant direction too; flips
  mirror the turn string (R <-> L), which changes R, so they are off by
  default: a mirrored train string could equal a held-out val/test string.
- `Translate`: a random cyclic shift, only when the dynamics and the Q3 matcher
  both wrap (clause: toroidal boundary; Langton: also ``border_policy="wrap"``).
- `PermuteStates`: random state relabelling (clause family only). R is rebuilt
  from `cel_ai.canonical.permute_states`; counts are permuted along.

Exactness: for deterministic rules every augmentation commutes exactly with
the dynamics. For stochastic rules `PermuteStates` is still exact under the
same seed (clause order, hence RNG draw order, is kept), while `D4` /
`Translate` commute in distribution: the per-cell transition distribution
(`cel_ai.canonical.clause_transition_probs`) is equivariant, the realised
random stream is not. An augmented stored stochastic pair is therefore a valid
sample of the augmented rule, which is all training needs.

Determinism: map-style items draw their randomness from
``SeedSequence([seed, epoch, index])``, so a fixed (seed, epoch) gives the same
items in any order and with any number of workers. Call `set_epoch` to get new
draws. `OnTheFlyStepDataset` uses ``[seed, epoch, worker_id]`` and splits
`epoch_size` across workers.

DataLoader note: on macOS workers are spawned, so each worker gets its own
copy of the loaded split (the v2 train split is ~0.2 GB uncompressed).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, IterableDataset, get_worker_info

from cel_ai.canonical import RuleFamily, permute_states, to_clause_spec
from cel_ai.dataset import FAMILY_PREFIX, LATE_MIN_STEP, DatasetConfig, RuleEntry, load_rule_set
from cel_ai.rule_embedding import (
    _BOUNDARIES,
    _NEIGHBORHOODS,
    C_MAX,
    CLAUSE_DIM,
    GLOBAL_DIM,
    K_MAX,
    langton_embedding,
    rule_embedding,
)
from cel_ai.rule_sampler import rule_fingerprint, sample_rule
from cel_core.init_world import random_grid
from cel_core.rules import build_rule, make_rng_state
from cel_core.spec import BaseAutomatonSpec, LangtonSpec, parse_spec
from cel_core.types import Agent, BoundaryCondition, Direction, WorldState

K_WARMUP = LATE_MIN_STEP  # max warmup length k (= 4)
NUM_DIRECTIONS = 4
NO_ANT = -1  # direction value of a padded ant row

Array = np.ndarray


# ------------------------------------------------------------------ encoders


def one_hot(grid: torch.Tensor | Array, c_max: int = C_MAX, mask: torch.Tensor | Array | None = None) -> torch.Tensor:
    """Integer grid ``[..., H, W]`` -> float32 one-hot ``[..., c_max, H, W]``.

    `mask` (bool, shape = the leading ``...`` dims, e.g. ``frame_mask`` [B, K])
    zeroes the one-hot of masked-out frames, so padded frames are all-zero
    instead of "state 0 everywhere".
    """
    g = torch.as_tensor(grid).long()
    out = F.one_hot(g, c_max).movedim(-1, -3).float()
    if mask is not None:
        m = torch.as_tensor(mask, device=out.device).to(out.dtype)
        out = out * m[..., None, None, None]
    return out


def ant_channels(ant: torch.Tensor | Array, h: int, w: int) -> torch.Tensor:
    """Ant rows ``[..., 3]`` = (y, x, dir) -> float32 ``[..., 4, H, W]``.

    Channel ``dir`` is 1 at the ant cell, everything else 0. Rows with
    ``dir < 0`` (padded frames) give all-zero channels.
    """
    a = torch.as_tensor(ant).long()
    lead = a.shape[:-1]
    flat = a.reshape(-1, 3)
    out = torch.zeros(flat.shape[0], NUM_DIRECTIONS, h * w, dtype=torch.float32, device=a.device)
    valid = flat[:, 2] >= 0
    rows = torch.nonzero(valid).squeeze(1)
    if rows.numel():
        f = flat[rows]
        out[rows, f[:, 2], f[:, 0] * w + f[:, 1]] = 1.0
    return out.reshape(*lead, NUM_DIRECTIONS, h, w)


def split_rule(rule: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Flat clause embedding ``[..., EMBED_DIM]`` -> (global, clauses [..., K_MAX, CLAUSE_DIM], mask bool).

    Same pieces as `cel_ai.rule_embedding.rule_embedding_parts`.
    """
    g = rule[..., :GLOBAL_DIM]
    clauses = rule[..., GLOBAL_DIM:].reshape(*rule.shape[:-1], K_MAX, CLAUSE_DIM)
    return g, clauses, clauses[..., 0] > 0


# ------------------------------------------------------------------ samples


@dataclass
class Sample:
    """One item before tensor conversion; augmentations rewrite it.

    grids: name -> uint8 ``[..., H, W]`` (warmup frames hold only the k valid ones)
    ants: name -> int ``[..., 3]`` (y, x, dir), agent family only
    patterns: name -> uint8 ``[p, p]``
    counts: name -> int ``[C_MAX]`` per-state cell counts
    labels: augmentation-invariant labels and inputs (N, regime, T, ...)
    rule_key: identifies (rule, rule-changing augmentations) for the R cache
    """

    family: RuleFamily
    rule_idx: int
    spec: BaseAutomatonSpec
    grids: dict[str, Array]
    ants: dict[str, Array] = field(default_factory=dict)
    patterns: dict[str, Array] = field(default_factory=dict)
    counts: dict[str, Array] = field(default_factory=dict)
    labels: dict[str, Any] = field(default_factory=dict)
    rule_key: tuple[Any, ...] = ()

    @property
    def shape(self) -> tuple[int, int]:
        g = next(iter(self.grids.values()))
        return int(g.shape[-2]), int(g.shape[-1])


class Augmentation(Protocol):
    def sample_param(self, rng: np.random.Generator, sample: Sample) -> Any: ...
    def apply(self, sample: Sample, param: Any) -> Sample: ...
    def __call__(self, sample: Sample, rng: np.random.Generator) -> Sample: ...


class _Aug:
    def __call__(self, sample: Sample, rng: np.random.Generator) -> Sample:
        return self.apply(sample, self.sample_param(rng, sample))  # type: ignore[attr-defined]


def _periodic(spec: BaseAutomatonSpec) -> bool:
    """True when both the dynamics and the Q3 matcher wrap around the grid."""
    if spec.boundary != BoundaryCondition.TOROIDAL:
        return False
    return not isinstance(spec, LangtonSpec) or spec.border_policy == "wrap"


_MIRROR_TURNS = str.maketrans("RL", "LR")


class D4(_Aug):
    """Random element of the dihedral group: optional left-right flip, then k CCW quarter turns.

    `param = (k, flip)`. Agent family: flips only if `langton_flips` (they mirror
    the turn string, see the module docstring).
    """

    def __init__(self, langton_flips: bool = False) -> None:
        self.langton_flips = langton_flips

    def sample_param(self, rng: np.random.Generator, sample: Sample) -> tuple[int, bool]:
        can_flip = sample.family == "clause" or self.langton_flips
        return int(rng.integers(4)), bool(can_flip and rng.random() < 0.5)

    @staticmethod
    def grid(g: Array, k: int, flip: bool) -> Array:
        if flip:
            g = g[..., :, ::-1]
        return np.ascontiguousarray(np.rot90(g, k, axes=(-2, -1)))

    @staticmethod
    def ant(a: Array, k: int, flip: bool, h: int, w: int) -> Array:
        """(y, x, dir) under the same map as `grid` on an (h, w) grid; dir < 0 rows keep dir."""
        y, x, d = (a[..., i].astype(np.int64) for i in range(3))
        valid = d >= 0
        if flip:
            x = w - 1 - x
            d = np.where(valid, (4 - d) % 4, d)  # E <-> W
        for _ in range(k):  # CCW: (y, x) -> (w-1-x, y) and the grid becomes (w, h)
            y, x = w - 1 - x, y
            h, w = w, h
            d = np.where(valid, (d + 3) % 4, d)  # N -> W -> S -> E
        return np.stack([y, x, d], axis=-1).astype(a.dtype)

    def apply(self, sample: Sample, param: tuple[int, bool]) -> Sample:
        k, flip = param
        if not k and not flip:
            return sample
        if flip and sample.family == "agent" and not self.langton_flips:
            raise ValueError("Langton flips are disabled (langton_flips=False)")
        h, w = sample.shape
        spec, key = sample.spec, sample.rule_key
        if flip and isinstance(spec, LangtonSpec):
            spec = spec.model_copy(update={"turn_rules": spec.turn_rules.translate(_MIRROR_TURNS)})
            key = (*key, "mirror")
        return replace(
            sample,
            spec=spec,
            rule_key=key,
            grids={n: self.grid(g, k, flip) for n, g in sample.grids.items()},
            patterns={n: self.grid(p, k, flip) for n, p in sample.patterns.items()},
            ants={n: self.ant(a, k, flip, h, w) for n, a in sample.ants.items()},
        )


class Translate(_Aug):
    """Random cyclic shift `param = (dy, dx)`; identity unless the rule is periodic (see `_periodic`)."""

    def sample_param(self, rng: np.random.Generator, sample: Sample) -> tuple[int, int]:
        if not _periodic(sample.spec):
            return 0, 0
        h, w = sample.shape
        return int(rng.integers(h)), int(rng.integers(w))

    def apply(self, sample: Sample, param: tuple[int, int]) -> Sample:
        dy, dx = param
        if not dy and not dx:
            return sample
        if not _periodic(sample.spec):
            raise ValueError("translation needs a toroidal (and, for Langton, wrapping) rule")
        h, w = sample.shape

        def ant(a: Array) -> Array:
            out = a.copy()
            out[..., 0] = (a[..., 0] + dy) % h
            out[..., 1] = (a[..., 1] + dx) % w
            return out

        return replace(
            sample,
            grids={n: np.roll(g, (dy, dx), axis=(-2, -1)) for n, g in sample.grids.items()},
            ants={n: ant(a) for n, a in sample.ants.items()},
        )


class PermuteStates(_Aug):
    """Random relabelling `param = perm` (old state s -> perm[s]); identity for the agent family."""

    def sample_param(self, rng: np.random.Generator, sample: Sample) -> tuple[int, ...]:
        if sample.family != "clause":
            return ()
        return tuple(int(v) for v in rng.permutation(sample.spec.num_states))

    def apply(self, sample: Sample, param: Sequence[int]) -> Sample:
        perm = tuple(int(v) for v in param)
        if not perm or perm == tuple(range(len(perm))):
            return sample
        if sample.family != "clause":
            raise ValueError("state permutation is defined for the clause family only")
        n = len(perm)
        lut = np.arange(256, dtype=np.uint8)
        lut[:n] = perm

        def counts(c: Array) -> Array:
            out = c.copy()
            out[list(perm)] = c[:n]
            return out

        return replace(
            sample,
            spec=permute_states(sample.spec, perm),
            rule_key=(*sample.rule_key, ("perm", perm)),
            grids={k: lut[g] for k, g in sample.grids.items()},
            patterns={k: lut[p] for k, p in sample.patterns.items()},
            counts={k: counts(c) for k, c in sample.counts.items()},
        )


class Compose(_Aug):
    """Apply augmentations in order; `param` is the list of their params."""

    def __init__(self, augs: Sequence[Augmentation]) -> None:
        self.augs = list(augs)

    def __call__(self, sample: Sample, rng: np.random.Generator) -> Sample:
        for aug in self.augs:
            sample = aug(sample, rng)
        return sample

    def sample_param(self, rng: np.random.Generator, sample: Sample) -> list[Any]:
        raise NotImplementedError("params depend on the previous augmentations; use __call__")

    def apply(self, sample: Sample, param: Sequence[Any]) -> Sample:
        for aug, p in zip(self.augs, param, strict=True):
            sample = aug.apply(sample, p)
        return sample


def default_augment(family: RuleFamily, langton_flips: bool = False) -> Compose:
    """D4 + translation, plus state permutation for the clause family."""
    augs: list[Augmentation] = [D4(langton_flips=langton_flips), Translate()]
    if family == "clause":
        augs.append(PermuteStates())
    return Compose(augs)


Transform = Callable[[Sample, np.random.Generator], Sample]


# ------------------------------------------------------------------ rule tensors


class _RuleCache:
    """Embeddings per `Sample.rule_key`; stored rows for un-augmented rules."""

    def __init__(self, stored: Array | None = None, max_size: int = 65536) -> None:
        self.stored = stored
        self.max_size = max_size
        self._cache: dict[tuple[Any, ...], torch.Tensor] = {}

    def __call__(self, sample: Sample) -> torch.Tensor:
        key = sample.rule_key
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        if self.stored is not None and len(key) == 1 and sample.rule_idx >= 0:
            vec = self.stored[sample.rule_idx]
        elif sample.family == "agent":
            vec = langton_embedding(sample.spec)  # type: ignore[arg-type]
        else:
            vec = rule_embedding(sample.spec)
        if len(self._cache) >= self.max_size:
            self._cache.clear()
        t = torch.from_numpy(np.ascontiguousarray(vec, dtype=np.float32))
        self._cache[key] = t
        return t


def _rule_fields(sample: Sample, rule: torch.Tensor) -> dict[str, torch.Tensor]:
    spec = sample.spec
    out = {
        "rule": rule,
        "rule_idx": torch.tensor(sample.rule_idx, dtype=torch.int64),
        "num_states": torch.tensor(spec.num_states, dtype=torch.int64),
        "stochastic": torch.tensor(bool(spec.is_stochastic)),
    }
    if sample.family == "clause":
        out |= {
            "boundary": torch.tensor(_BOUNDARIES.index(spec.boundary), dtype=torch.int64),
            "neighborhood": torch.tensor(_NEIGHBORHOODS.index(spec.neighborhood), dtype=torch.int64),
            "fixed_state": torch.tensor(spec.fixed_boundary_state, dtype=torch.int64),
        }
    return out


def _pad_warmup(sample: Sample) -> dict[str, torch.Tensor]:
    """frames [k, H, W] -> [K_WARMUP, H, W] + mask (+ ants [K_WARMUP, 3])."""
    frames = sample.grids["frames"]
    k = frames.shape[0]
    h, w = frames.shape[-2:]
    padded = np.zeros((K_WARMUP, h, w), dtype=np.uint8)
    padded[:k] = frames
    out = {
        "frames": torch.from_numpy(padded),
        "frame_mask": torch.arange(K_WARMUP) < k,
        "k": torch.tensor(k, dtype=torch.int64),
    }
    if "frames" in sample.ants:
        ants = np.zeros((K_WARMUP, 3), dtype=np.int64)
        ants[:, 2] = NO_ANT
        ants[:k] = sample.ants["frames"]
        out["ants"] = torch.from_numpy(ants)
    return out


def _t(a: Array, dtype: torch.dtype | None = None) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(a))
    return t if dtype is None else t.to(dtype)


# ------------------------------------------------------------------ split loading


@dataclass
class SplitData:
    """One split NPZ in memory, plus its dataset config and parsed specs."""

    path: Path
    arrays: dict[str, Array]
    config: DatasetConfig
    _specs: dict[int, BaseAutomatonSpec] = field(default_factory=dict)

    def family_arrays(self, family: RuleFamily) -> dict[str, Array]:
        prefix = FAMILY_PREFIX[family]
        if prefix:
            return {k.removeprefix(prefix): v for k, v in self.arrays.items() if k.startswith(prefix)}
        return {k: v for k, v in self.arrays.items() if not any(k.startswith(p) for p in FAMILY_PREFIX.values() if p)}

    def spec(self, rule_idx: int) -> BaseAutomatonSpec:
        spec = self._specs.get(rule_idx)
        if spec is None:
            spec = parse_spec(json.loads(str(self.arrays["rule_spec_json"][rule_idx])))
            self._specs[rule_idx] = spec
        return spec

    def horizon(self, family: RuleFamily) -> int:
        return self.config.agent_horizon if family == "agent" else self.config.horizon


@lru_cache(maxsize=8)
def load_split(path: str | Path) -> SplitData:
    """Load a v2 split NPZ fully into memory (cached per process)."""
    path = Path(path).resolve()
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    if "rule_spec_json" not in arrays:
        raise ValueError(f"{path}: not a v2 dataset (no rule_spec_json); regenerate with --version v2")
    meta_path = path.parent / "meta.json"
    cfg = DatasetConfig()
    if meta_path.exists():
        cfg = DatasetConfig(**json.loads(meta_path.read_text(encoding="utf-8"))["config"])
    return SplitData(path=path, arrays=arrays, config=cfg)


# ------------------------------------------------------------------ map-style datasets


class _SplitDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        path: str | Path,
        family: RuleFamily = "clause",
        transform: Transform | None = None,
        seed: int = 0,
        k_range: tuple[int, int] = (1, K_WARMUP),
    ) -> None:
        if family not in FAMILY_PREFIX:
            raise ValueError(f"unknown family {family!r}")
        lo, hi = k_range
        if not 1 <= lo <= hi <= K_WARMUP:
            raise ValueError(f"k_range must satisfy 1 <= lo <= hi <= {K_WARMUP}, got {k_range}")
        self.split = load_split(path)
        self.family: RuleFamily = family
        self.a = self.split.family_arrays(family)
        self.transform = transform
        self.seed = seed
        self.k_range = (lo, hi)
        self.epoch = 0
        stored = self.split.arrays["lt_rule_embed" if family == "agent" else "rule_embed"]
        self._rules = _RuleCache(stored)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _rng(self, idx: int) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, int(idx)]))

    def _base(self, traj: int, grids: dict[str, Array], ants: dict[str, Array] | None = None) -> Sample:
        rule_idx = int(self.a["rule_idx"][traj])
        return Sample(
            family=self.family,
            rule_idx=rule_idx,
            spec=self.split.spec(rule_idx),
            grids=grids,
            ants=ants if self.family == "agent" and ants is not None else {},
            rule_key=(rule_idx,),
        )

    def _warmup(self, traj: int, k: int) -> tuple[dict[str, Array], dict[str, Array]]:
        grids = {"frames": self.a["traj"][traj, :k]}
        ants = {"frames": self.a["ant_traj"][traj, :k].astype(np.int64)} if self.family == "agent" else {}
        return grids, ants

    def get_sample(self, idx: int) -> Sample:
        """The (augmented) numpy sample behind item `idx`; tests and debugging use this."""
        rng = self._rng(idx)
        sample = self._build(idx, rng)
        if self.transform is not None:
            sample = self.transform(sample, rng)
        return sample

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        sample = self.get_sample(idx)
        return _rule_fields(sample, self._rules(sample)) | self._tensors(sample)

    def _build(self, idx: int, rng: np.random.Generator) -> Sample:
        raise NotImplementedError

    def _tensors(self, sample: Sample) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError


class StepPairDataset(_SplitDataset):
    """``(S_t, R) -> S_{t+1}`` for every stored trajectory and t in [0, traj_len - 2].

    Items: ``state``, ``next`` [H, W] uint8, ``t``; agent family adds ``ant``,
    ``next_ant`` [3] = (y, x, dir). `k_range` is unused.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.n_traj = len(self.a.get("rule_idx", ()))
        self.pairs_per_traj = (self.a["traj"].shape[1] - 1) if self.n_traj else 0

    def __len__(self) -> int:
        return self.n_traj * self.pairs_per_traj

    def _build(self, idx: int, rng: np.random.Generator) -> Sample:
        j, t = divmod(int(idx), self.pairs_per_traj)
        grids = {"state": self.a["traj"][j, t], "next": self.a["traj"][j, t + 1]}
        ants = None
        if self.family == "agent":
            at = self.a["ant_traj"][j].astype(np.int64)
            ants = {"state": at[t], "next": at[t + 1]}  # same keys as the grids
        s = self._base(j, grids, ants)
        s.labels["t"] = t
        return s

    def _tensors(self, sample: Sample) -> dict[str, torch.Tensor]:
        out = {k: _t(v) for k, v in sample.grids.items()}
        if sample.ants:
            out["ant"] = _t(sample.ants["state"], torch.int64)
            out["next_ant"] = _t(sample.ants["next"], torch.int64)
        out["t"] = torch.tensor(sample.labels["t"], dtype=torch.int64)
        return out


class TrajectoryDataset(_SplitDataset):
    """``(S_0:k, R) -> Q2/Q5`` per trajectory.

    Labels: ``regime`` (index into `cel_ai.dataset.REGIMES`), ``has_cycle``,
    ``T``, ``L`` (-1 without cycle), ``stable``, ``t_stable`` (-1 if not stable),
    ``cycle_in_warmup`` (T + L < k: the k frames already show the cycle) and
    ``horizon`` (the oracle search limit of this family).
    """

    def __len__(self) -> int:
        return len(self.a.get("rule_idx", ()))

    def _build(self, idx: int, rng: np.random.Generator) -> Sample:
        k = int(rng.integers(self.k_range[0], self.k_range[1] + 1))
        grids, ants = self._warmup(idx, k)
        s = self._base(idx, grids, ants)
        a = self.a
        T, L = int(a["q5_T"][idx]), int(a["q5_L"][idx])
        has = bool(a["q5_has_cycle"][idx])
        s.labels |= {
            "regime": int(a["q5_regime"][idx]),
            "has_cycle": has,
            "T": T,
            "L": L,
            "stable": bool(a["q2_stable"][idx]),
            "t_stable": int(a["q2_t"][idx]),
            "cycle_in_warmup": has and T + L < k,
            "horizon": self.split.horizon(self.family),
        }
        return s

    def _tensors(self, sample: Sample) -> dict[str, torch.Tensor]:
        lab = sample.labels
        return _pad_warmup(sample) | {
            "regime": torch.tensor(lab["regime"], dtype=torch.int64),
            "has_cycle": torch.tensor(lab["has_cycle"]),
            "T": torch.tensor(lab["T"], dtype=torch.int64),
            "L": torch.tensor(lab["L"], dtype=torch.int64),
            "stable": torch.tensor(lab["stable"]),
            "t_stable": torch.tensor(lab["t_stable"], dtype=torch.int64),
            "cycle_in_warmup": torch.tensor(lab["cycle_in_warmup"]),
            "horizon": torch.tensor(lab["horizon"], dtype=torch.int64),
        }


class QueryDataset(_SplitDataset):
    """``(S_0:k, R, N) -> S_N, counts`` per Q1/Q4 query.

    Items: warmup fields, ``n``, ``far`` (N > horizon), ``n_in_warmup`` (N < k),
    ``state_n`` [H, W] uint8, ``counts`` [C_MAX] int64; agent family adds
    ``ant_n`` [3].
    """

    def __len__(self) -> int:
        return len(self.a.get("q_n", ()))

    def _build(self, idx: int, rng: np.random.Generator) -> Sample:
        k = int(rng.integers(self.k_range[0], self.k_range[1] + 1))
        j = int(self.a["q_traj"][idx])
        grids, ants = self._warmup(j, k)
        grids["state_n"] = self.a["q_state"][idx]
        if self.family == "agent":
            ants["ant_n"] = self.a["q_ant"][idx].astype(np.int64)
        s = self._base(j, grids, ants)
        s.counts["counts"] = self.a["q_counts"][idx].astype(np.int64)
        n = int(self.a["q_n"][idx])
        s.labels |= {"n": n, "far": bool(self.a["q_far"][idx]), "n_in_warmup": n < k}
        return s

    def _tensors(self, sample: Sample) -> dict[str, torch.Tensor]:
        lab = sample.labels
        out = _pad_warmup(sample) | {
            "n": torch.tensor(lab["n"], dtype=torch.int64),
            "far": torch.tensor(lab["far"]),
            "n_in_warmup": torch.tensor(lab["n_in_warmup"]),
            "state_n": _t(sample.grids["state_n"]),
            "counts": _t(sample.counts["counts"]),
        }
        if "ant_n" in sample.ants:
            out["ant_n"] = _t(sample.ants["ant_n"], torch.int64)
        return out


class PatternDataset(_SplitDataset):
    """``(S_0:k, R, N, P) -> found, t_hit`` per Q3 query.

    Items: warmup fields, ``n``, ``pattern`` [p, p] uint8, ``pattern_kind``
    (index into `cel_ai.dataset.PATTERN_KINDS`), ``found``, ``t_hit`` (-1 if not
    found) and ``hit_in_warmup`` (found with t_hit < k).
    """

    def __len__(self) -> int:
        return len(self.a.get("p_n", ()))

    def _build(self, idx: int, rng: np.random.Generator) -> Sample:
        k = int(rng.integers(self.k_range[0], self.k_range[1] + 1))
        j = int(self.a["p_traj"][idx])
        grids, ants = self._warmup(j, k)
        s = self._base(j, grids, ants)
        s.patterns["pattern"] = self.a["p_pattern"][idx]
        found, t_hit = bool(self.a["p_found"][idx]), int(self.a["p_t_hit"][idx])
        s.labels |= {
            "n": int(self.a["p_n"][idx]),
            "pattern_kind": int(self.a["p_kind"][idx]),
            "found": found,
            "t_hit": t_hit,
            "hit_in_warmup": found and t_hit < k,
        }
        return s

    def _tensors(self, sample: Sample) -> dict[str, torch.Tensor]:
        lab = sample.labels
        return _pad_warmup(sample) | {
            "n": torch.tensor(lab["n"], dtype=torch.int64),
            "pattern": _t(sample.patterns["pattern"]),
            "pattern_kind": torch.tensor(lab["pattern_kind"], dtype=torch.int64),
            "found": torch.tensor(lab["found"]),
            "t_hit": torch.tensor(lab["t_hit"], dtype=torch.int64),
            "hit_in_warmup": torch.tensor(lab["hit_in_warmup"]),
        }


# ------------------------------------------------------------------ on-the-fly pairs


def heldout_fingerprints(
    rule_roots: str | Path | Sequence[str | Path],
    splits: Sequence[str] = ("val", "test", "test_ood"),
) -> frozenset[str]:
    """`rule_fingerprint` of every clause-family rule in `splits`, on its canonical clause form."""
    entries: list[RuleEntry] = load_rule_set(rule_roots)
    return frozenset(
        rule_fingerprint(to_clause_spec(e.spec)) for e in entries if e.split in splits and e.family == "clause"
    )


class OnTheFlyStepDataset(IterableDataset[dict[str, torch.Tensor]]):
    """Unlimited clause-family ``(S_t, R) -> S_{t+1}`` pairs.

    Each rule comes from `cel_ai.rule_sampler.sample_rule` (rejected if its
    fingerprint is in `exclude`, e.g. `heldout_fingerprints(...)`, so val/test
    rules never leak into training) and serves `pairs_per_rule` pairs, each
    from a fresh `random_grid` soup at the rule's init densities run for a
    random 0..`max_burn_in` steps, so not every input is an i.i.d. soup.
    Items have the `StepPairDataset` keys with ``rule_idx = -1``.

    Permuted relabellings of an excluded rule are not excluded (they have a
    different fingerprint); that is the same relation `PermuteStates` creates.
    """

    def __init__(
        self,
        seed: int = 0,
        grid: int = 32,
        epoch_size: int = 16384,
        pairs_per_rule: int = 8,
        max_burn_in: int = 8,
        exclude: frozenset[str] = frozenset(),
        transform: Transform | None = None,
    ) -> None:
        self.seed = seed
        self.grid = grid
        self.epoch_size = epoch_size
        self.pairs_per_rule = pairs_per_rule
        self.max_burn_in = max_burn_in
        self.exclude = exclude
        self.transform = transform
        self.epoch = 0
        self.rejected = 0  # rules rejected by `exclude` (per process)
        self._rules = _RuleCache()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.epoch_size

    def _draw_rule(self, rng: np.random.Generator) -> tuple[BaseAutomatonSpec, dict[int, float]]:
        while True:
            spec, meta = sample_rule(rng)
            if rule_fingerprint(spec) not in self.exclude:
                return spec, {int(k): float(v) for k, v in meta["init_densities"].items()}
            self.rejected += 1

    def iter_shard(self, worker_id: int, num_workers: int) -> Iterator[dict[str, torch.Tensor]]:
        """Items of one worker's shard; `__iter__` calls this with the DataLoader worker info."""
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, worker_id]))
        n_items = self.epoch_size // num_workers + (worker_id < self.epoch_size % num_workers)
        produced, rule_no = 0, 0
        while produced < n_items:
            spec, dens = self._draw_rule(rng)
            rule = build_rule(spec)
            key = ("otf", worker_id, rule_no)
            rule_no += 1
            for _ in range(min(self.pairs_per_rule, n_items - produced)):
                grid0 = random_grid((self.grid, self.grid), dens, seed=rng)
                rng_state = make_rng_state(int(rng.integers(0, 2**31 - 1))) if spec.is_stochastic else None
                state = WorldState(grid=grid0, rng_state=rng_state)
                for _ in range(int(rng.integers(0, self.max_burn_in + 1))):
                    state = rule.step(state)
                nxt = rule.step(state)
                sample = Sample(
                    family="clause",
                    rule_idx=-1,
                    spec=spec,
                    grids={"state": state.grid, "next": nxt.grid},
                    labels={"t": state.step},
                    rule_key=key,
                )
                if self.transform is not None:
                    sample = self.transform(sample, rng)
                yield (
                    _rule_fields(sample, self._rules(sample))
                    | {k: _t(v) for k, v in sample.grids.items()}
                    | {"t": torch.tensor(sample.labels["t"], dtype=torch.int64)}
                )
                produced += 1
            if len(self._rules._cache) > 4096:
                self._rules._cache.clear()

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        info = get_worker_info()
        return self.iter_shard(info.id if info else 0, info.num_workers if info else 1)


class OnTheFlyTrajectoryDataset(IterableDataset[dict[str, torch.Tensor]]):
    """Unlimited clause-family ``(S_0:k, R) -> Q2/Q5`` items labelled by the oracle.

    Rules come from `cel_ai.rule_sampler.sample_rule` (rejected if in `exclude`),
    `trajs_per_rule` soups each. Labels follow `TrajectoryDataset` (same keys,
    ``rule_idx = -1``). For deterministic rules Q2 is read off the Q5 scan
    (stable <=> fixed point, t_stable = T + 1, as the oracle defines them);
    stochastic rules run `AutomataOracle.stability` too. Seeded per
    (seed, epoch, worker) like `OnTheFlyStepDataset`.
    """

    def __init__(
        self,
        seed: int = 0,
        grid: int = 32,
        epoch_size: int = 4096,
        trajs_per_rule: int = 2,
        horizon: int = 1024,
        exclude: frozenset[str] = frozenset(),
        transform: Transform | None = None,
        k_range: tuple[int, int] = (1, K_WARMUP),
    ) -> None:
        self.seed = seed
        self.grid = grid
        self.epoch_size = epoch_size
        self.trajs_per_rule = trajs_per_rule
        self.horizon = horizon
        self.exclude = exclude
        self.transform = transform
        self.k_range = k_range
        self.epoch = 0
        self._rules = _RuleCache()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.epoch_size

    def iter_shard(self, worker_id: int, num_workers: int) -> Iterator[dict[str, torch.Tensor]]:
        from cel_ai.dataset import REGIMES
        from cel_core.engine import SimulationEngine
        from cel_core.oracle import AutomataOracle

        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, worker_id, 7]))
        n_items = self.epoch_size // num_workers + (worker_id < self.epoch_size % num_workers)
        produced, rule_no = 0, 0
        while produced < n_items:
            while True:
                spec, meta = sample_rule(rng)
                if rule_fingerprint(spec) not in self.exclude:
                    break
            dens = {int(k): float(v) for k, v in meta["init_densities"].items()}
            rule = build_rule(spec)
            key = ("otf_traj", worker_id, rule_no)
            rule_no += 1
            for _ in range(min(self.trajs_per_rule, n_items - produced)):
                g0 = random_grid((self.grid, self.grid), dens, seed=rng)
                rng_state = make_rng_state(int(rng.integers(0, 2**31 - 1))) if spec.is_stochastic else None
                init = WorldState(grid=g0, rng_state=rng_state)
                oracle = AutomataOracle(SimulationEngine(spec, init, store_history=False))
                c = oracle.cycle(self.horizon)
                T = -1 if c.transient_t is None else int(c.transient_t)
                L = -1 if c.period_l is None else int(c.period_l)
                if spec.is_stochastic:
                    st = oracle.stability(self.horizon)
                    stable, t_stable = bool(st.reached), (-1 if st.step is None else int(st.step))
                else:
                    stable = c.regime == "fixed_point"
                    t_stable = T + 1 if stable else -1
                k = int(rng.integers(self.k_range[0], self.k_range[1] + 1))
                frames = [init]
                for _ in range(k - 1):
                    frames.append(rule.step(frames[-1]))
                sample = Sample(
                    family="clause",
                    rule_idx=-1,
                    spec=spec,
                    grids={"frames": np.stack([f.grid for f in frames])},
                    rule_key=key,
                )
                sample.labels |= {
                    "regime": REGIMES.index(c.regime),
                    "has_cycle": bool(c.has_cycle),
                    "T": T,
                    "L": L,
                    "stable": stable,
                    "t_stable": t_stable,
                    "cycle_in_warmup": bool(c.has_cycle) and T + L < k,
                    "horizon": self.horizon,
                }
                if self.transform is not None:
                    sample = self.transform(sample, rng)
                lab = sample.labels
                yield _rule_fields(sample, self._rules(sample)) | _pad_warmup(sample) | {
                    "regime": torch.tensor(lab["regime"], dtype=torch.int64),
                    "has_cycle": torch.tensor(lab["has_cycle"]),
                    "T": torch.tensor(lab["T"], dtype=torch.int64),
                    "L": torch.tensor(lab["L"], dtype=torch.int64),
                    "stable": torch.tensor(lab["stable"]),
                    "t_stable": torch.tensor(lab["t_stable"], dtype=torch.int64),
                    "cycle_in_warmup": torch.tensor(lab["cycle_in_warmup"]),
                    "horizon": torch.tensor(lab["horizon"], dtype=torch.int64),
                }
                produced += 1
            if len(self._rules._cache) > 4096:
                self._rules._cache.clear()

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        info = get_worker_info()
        return self.iter_shard(info.id if info else 0, info.num_workers if info else 1)


# ------------------------------------------------------------------ helpers for checks


def sample_initial_state(sample: Sample, frame: str = "frames", index: int = 0) -> WorldState:
    """WorldState of a sample's grid (warmup frame `index` by default), with its ant if any.

    Stochastic rules get no RNG state here; use this for deterministic checks.
    """
    g = sample.grids[frame]
    grid = g[index] if g.ndim == 3 else g
    agents: list[Agent] = []
    if sample.family == "agent":
        a = sample.ants[frame]
        row = a[index] if a.ndim == 2 else a
        agents = [Agent(y=int(row[0]), x=int(row[1]), direction=Direction(int(row[2])))]
    return WorldState(grid=grid, agents=agents)


__all__ = [
    "K_WARMUP",
    "NO_ANT",
    "Compose",
    "D4",
    "OnTheFlyStepDataset",
    "OnTheFlyTrajectoryDataset",
    "PatternDataset",
    "PermuteStates",
    "QueryDataset",
    "Sample",
    "SplitData",
    "StepPairDataset",
    "TrajectoryDataset",
    "Translate",
    "ant_channels",
    "default_augment",
    "heldout_fingerprints",
    "load_split",
    "one_hot",
    "sample_initial_state",
    "split_rule",
]

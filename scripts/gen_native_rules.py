"""Write the Lab 11 native-kind rule set: forest fire, LifeLike/Generations and Langton specs.

Usage:
    .venv/bin/python scripts/gen_native_rules.py                    # -> data/rules/native
    .venv/bin/python scripts/gen_native_rules.py --out data/rules/native --seed 2026

Specs are stored in their **native** kind (not as CustomRuleSpec), so the
dataset exercises the canonicalisation path end to end. The manifest has the
same format as data/rules/custom/manifest.json and is read by
`cel_ai.dataset.load_rule_set` together with it.

Split policy:
- forest fire: grid p_growth x p_lightning x min_fire_neighbors x neighborhood;
  one (p_growth, p_lightning) combination per neighborhood (both
  min_fire_neighbors values) is held out as test_ood; the rest is a seeded
  70/15/15 train/val/test split.
- LifeLike/Generations: a native rule whose canonical clause form equals a
  custom-set rule (same fingerprint) inherits that rule's split, so the same R
  never sits in two splits. The others have a fixed split.
- Langton: turn strings over {R, L} of length 2..4 plus a few with N/U. Mirror
  pairs (R <-> L swapped) are the same dynamics under a reflection, which the
  step-3 D4 augmentation applies, so a pair always shares a split. Four mirror
  groups of length-4 strings are held out as test_ood; the rest is a seeded
  70/15/15 split by group.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cel_ai.canonical import to_clause_spec  # noqa: E402
from cel_ai.rule_sampler import rule_fingerprint, screen_rule  # noqa: E402
from cel_core import parse_spec  # noqa: E402
from cel_core.spec import BaseAutomatonSpec, ForestFireSpec, GenerationsSpec, LangtonSpec, LifeLikeSpec  # noqa: E402
from cel_core.types import BoundaryCondition, Neighborhood  # noqa: E402

FF_P_GROWTH = (0.005, 0.01, 0.02, 0.05)
FF_P_LIGHTNING = (0.0, 1e-4, 1e-3)
FF_MIN_FIRE = (1, 2)
FF_OOD = {Neighborhood.MOORE: (0.02, 1e-4), Neighborhood.VON_NEUMANN: (0.01, 1e-3)}
FF_DENSITIES = {0: 0.45, 1: 0.5, 2: 0.05}

T, F, R = BoundaryCondition.TOROIDAL, BoundaryCondition.FIXED, BoundaryCondition.REFLECTIVE
# (rule_id, birth, survival, boundary, neighborhood, split if not in the custom set)
LIFELIKE = [
    ("n_life", {3}, {2, 3}, T, Neighborhood.MOORE, "train"),  # app.py default
    ("n_life_fixed", {3}, {2, 3}, F, Neighborhood.MOORE, "train"),
    ("n_life_reflective", {3}, {2, 3}, R, Neighborhood.MOORE, "val"),
    ("n_life_von_neumann", {3}, {2, 3}, T, Neighborhood.VON_NEUMANN, "test"),
    ("n_highlife", {3, 6}, {2, 3}, T, Neighborhood.MOORE, "train"),
    ("n_seeds", {2}, set(), T, Neighborhood.MOORE, "train"),
    ("n_day_night", {3, 6, 7, 8}, {3, 4, 6, 7, 8}, T, Neighborhood.MOORE, "val"),
    ("n_life_without_death", {3}, set(range(9)), T, Neighborhood.MOORE, "train"),
    ("n_maze", {3}, {1, 2, 3, 4, 5}, T, Neighborhood.MOORE, "test"),
    ("n_2x2", {3, 6}, {1, 2, 5}, T, Neighborhood.MOORE, "train"),
    ("n_morley", {3, 6, 8}, {2, 4, 5}, F, Neighborhood.MOORE, "test"),
]
# (rule_id, birth, survival, num_states, boundary, split if not in the custom set)
GENERATIONS = [
    ("n_brians_brain", {2}, set(), 3, T, "train"),  # app.py default
    ("n_brians_brain_fixed", {2}, set(), 3, F, "train"),
    ("n_star_wars", {2}, {3, 4, 5}, 4, T, "val"),
    ("n_frogs", {3, 4}, {1, 2}, 3, T, "train"),
    ("n_spirals_like", {2, 3, 4}, {2}, 5, R, "test"),
]
LANGTON_EXTRA = ("RN", "LU", "RLN", "RLU", "NRL", "RRLN")
LANGTON_OOD_GROUPS = 4


def _densities(num_states: int, background: float) -> dict[int, float]:
    """State 0 gets `background`; the rest is split evenly, rounded, and 0 takes the exact remainder."""
    rest = round((1.0 - background) / (num_states - 1), 6)
    return {0: round(1.0 - rest * (num_states - 1), 9), **{s: rest for s in range(1, num_states)}}


def _split_70_15_15(rng: np.random.Generator, keys: list[Any]) -> dict[Any, str]:
    keys = list(keys)
    order = rng.permutation(len(keys))
    n_val = n_test = round(0.15 * len(keys))
    out = {}
    for rank, i in enumerate(order):
        out[keys[i]] = "val" if rank < n_val else "test" if rank < n_val + n_test else "train"
    return out


def _mirror(turns: str) -> str:
    return turns.translate(str.maketrans("RL", "LR"))


def _entry(rule_id: str, spec: BaseAutomatonSpec, group: str, dens: dict[int, float], split: str,
           bucket: str, notes: str = "", screen: list | None = None) -> dict[str, Any]:
    return {
        "rule_id": rule_id,
        "origin": "native",
        "kind": spec.kind,
        "family": group,
        "path": f"{spec.kind}/{rule_id}.json",
        "num_states": spec.num_states,
        "neighborhood": spec.neighborhood.value,
        "boundary": spec.boundary.value,
        "stochastic": spec.is_stochastic,
        "init_densities": {str(k): v for k, v in dens.items()},
        "split": split,
        "notes": notes,
        "bucket": bucket,
        "screen": screen or [],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("data/rules/native"))
    ap.add_argument("--custom", type=Path, default=Path("data/rules/custom"), help="custom set, for split inheritance")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    custom = json.loads((args.custom / "manifest.json").read_text(encoding="utf-8"))["rules"]
    custom_by_fp = {r["fingerprint"]: r for r in custom if "fingerprint" in r}
    rules: list[tuple[BaseAutomatonSpec, dict[str, Any]]] = []

    def screened(rule_id: str, spec: BaseAutomatonSpec, group: str, dens: dict[int, float], split: str,
                 notes: str = "") -> None:
        sc = screen_rule(to_clause_spec(spec), dens)
        rules.append((spec, _entry(rule_id, spec, group, dens, split, sc.bucket, notes, sc.per_seed)))

    # Forest fire grid.
    ff_keys = []
    for nh, p, q, k in itertools.product(Neighborhood, FF_P_GROWTH, FF_P_LIGHTNING, FF_MIN_FIRE):
        ff_keys.append((nh, p, q, k))
    in_dist = [key for key in ff_keys if FF_OOD[key[0]] != (key[1], key[2])]
    ff_split = _split_70_15_15(rng, in_dist)
    for nh, p, q, k in ff_keys:
        spec = ForestFireSpec(name=f"Forest fire p={p} q={q} k={k} {nh.value}", p_growth=p, p_lightning=q,
                              min_fire_neighbors=k, neighborhood=nh)
        rid = f"n_ff_{nh.value[:2]}_p{p:g}_q{q:g}_k{k}".replace(".", "")
        split = "test_ood" if FF_OOD[nh] == (p, q) else ff_split[(nh, p, q, k)]
        screened(rid, spec, "forest_fire", FF_DENSITIES, split)

    # Native LifeLike / Generations.
    def native_split(spec: BaseAutomatonSpec, default: str) -> tuple[str, str, dict[int, float] | None]:
        match = custom_by_fp.get(rule_fingerprint(to_clause_spec(spec)))
        if match is None:
            return default, "", None
        dens = {int(s): v for s, v in match["init_densities"].items()}
        return match["split"], f"canonical form equals custom rule {match['rule_id']}", dens

    for rid, b, s, bc, nh, default in LIFELIKE:
        spec = LifeLikeSpec(name=rid, birth=b, survival=s, boundary=bc, neighborhood=nh)
        split, notes, dens = native_split(spec, default)
        screened(rid, spec, "lifelike", dens or {0: 0.7, 1: 0.3}, split, notes)
    for rid, b, s, c, bc, default in GENERATIONS:
        spec = GenerationsSpec(name=rid, birth=b, survival=s, num_states=c,
                               state_names=[f"S{i}" for i in range(c)], boundary=bc)
        split, notes, dens = native_split(spec, default)
        screened(rid, spec, "generations", dens or _densities(c, 0.7), split, notes)

    # Langton turn strings, split by mirror group.
    strings = ["".join(t) for n in (2, 3, 4) for t in itertools.product("RL", repeat=n)] + list(LANGTON_EXTRA)
    groups = sorted({min(t, _mirror(t)) for t in strings})
    long_groups = [g for g in groups if len(g) == 4 and set(g) <= {"R", "L"}]
    ood = set(rng.choice(long_groups, size=LANGTON_OOD_GROUPS, replace=False).tolist())
    lt_split = _split_70_15_15(rng, [g for g in groups if g not in ood])
    for t in strings:
        g = min(t, _mirror(t))
        spec = LangtonSpec(name=f"Langton {t}", turn_rules=t)
        split = "test_ood" if g in ood else lt_split[g]
        rules.append((spec, _entry(f"n_lt_{t}", spec, "langton", _densities(len(t), 0.95), split, "agent",
                                   f"mirror group {g}")))

    # Write specs + manifest.
    for spec, e in rules:
        d = spec.model_dump(mode="json")
        assert parse_spec(d) == spec, e["rule_id"]
        path = args.out / e["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "version": 1,
        "description": "CelLab Lab 11 native-kind rule set (forest_fire, lifelike, generations, langton). "
        "Specs are stored in their native kind; see scripts/gen_native_rules.py for the split policy.",
        "seed": args.seed,
        "rules": [e for _, e in rules],
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    tally = Counter((e["kind"], e["split"]) for _, e in rules)
    print(f"Wrote {len(rules)} native rules to {args.out}")
    for kind in sorted({k for k, _ in tally}):
        print(f"  {kind:<12} " + "  ".join(f"{s}={tally[(kind, s)]}" for s in ("train", "val", "test", "test_ood")))
    print("  langton test_ood groups:", sorted(ood))
    inherited = [e["rule_id"] + " <- " + e["notes"].split()[-1] for _, e in rules if "equals custom" in e["notes"]]
    print("  split inherited from custom set:", inherited)


if __name__ == "__main__":
    main()

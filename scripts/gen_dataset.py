"""Generate the Lab 11 oracle-labeled dataset from the rule set(s).

Usage:
    .venv/bin/python scripts/gen_dataset.py                          # v2: custom + native rules -> lab11_v2
    .venv/bin/python scripts/gen_dataset.py --version v1             # v1: custom rules -> lab11_v1 (reproduces it)
    .venv/bin/python scripts/gen_dataset.py --limit-rules 10 --out /tmp/smoke   # quick smoke run

v2 adds late_crop Q3 patterns, native-kind rules (data/rules/native: forest
fire, LifeLike/Generations, Langton) and kind/family metadata.
Writes <out>/{train,val,test,test_ood}.npz (gitignored) and <out>/meta.json.
See cel_ai/dataset.py for the array layout.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cel_ai.dataset import DatasetConfig, build_dataset  # noqa: E402


def main() -> None:
    d = DatasetConfig()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--version", choices=("v1", "v2"), default="v2")
    ap.add_argument("--rules", type=Path, nargs="+", default=None,
                    help="rule roots (default: custom for v1, custom + native for v2)")
    ap.add_argument("--out", type=Path, default=None, help="default: data/datasets/lab11_<version>")
    ap.add_argument("--grid", type=int, default=d.grid)
    ap.add_argument("--traj", type=int, default=d.trajectories_per_rule, help="trajectories per rule")
    ap.add_argument("--traj-len", type=int, default=d.traj_len)
    ap.add_argument("--horizon", type=int, default=d.horizon)
    ap.add_argument("--agent-horizon", type=int, default=d.agent_horizon, help="Q2/Q5 horizon for Langton")
    ap.add_argument("--queries", type=int, default=d.queries_per_traj, help="Q1/Q4 queries per trajectory")
    ap.add_argument("--patterns", type=int, default=d.patterns_per_traj, help="Q3 queries per trajectory")
    ap.add_argument("--pattern-size", type=int, default=d.pattern_size)
    ap.add_argument("--far-fraction", type=float, default=d.far_fraction)
    ap.add_argument("--far-n-max", type=int, default=d.far_n_max)
    ap.add_argument("--density-conc", type=float, default=d.density_concentration)
    ap.add_argument("--verify", type=float, default=d.verify_fraction, help="fraction re-checked via oracle API")
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--limit-rules", type=int, default=None)
    args = ap.parse_args()
    version = int(args.version[1:])
    if args.rules is None:
        args.rules = [Path("data/rules/custom")] + ([Path("data/rules/native")] if version >= 2 else [])
    if args.out is None:
        args.out = Path(f"data/datasets/lab11_{args.version}")

    cfg = DatasetConfig(
        grid=args.grid,
        trajectories_per_rule=args.traj,
        traj_len=args.traj_len,
        horizon=args.horizon,
        queries_per_traj=args.queries,
        far_fraction=args.far_fraction,
        far_n_max=args.far_n_max,
        patterns_per_traj=args.patterns,
        pattern_size=args.pattern_size,
        density_concentration=args.density_conc,
        seed=args.seed,
        verify_fraction=args.verify,
        version=version,
        agent_horizon=args.agent_horizon,
    )
    t0 = time.perf_counter()
    print(f"Generating dataset {args.version} -> {args.out} ({args.workers} workers)")
    meta = build_dataset(args.rules if len(args.rules) > 1 else args.rules[0], args.out, cfg, workers=args.workers,
                         limit_rules=args.limit_rules, progress=True)
    print(f"Done in {time.perf_counter() - t0:.1f}s; {meta['verified_labels']} labels re-verified via oracle")
    print(json.dumps(meta["splits"], indent=2))
    for f in sorted(args.out.glob("*.npz")):
        print(f"  {f.name:<14} {f.stat().st_size / 2**20:7.1f} MiB")


if __name__ == "__main__":
    main()

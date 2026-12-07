"""Write the Lab 11 custom-rule set: curated + sampled CustomRuleSpec JSON files and a manifest.

Usage:
    .venv/bin/python scripts/gen_custom_rules.py                 # 400 sampled rules, seed 2026
    .venv/bin/python scripts/gen_custom_rules.py --n 1000 --seed 7 --out data/rules/custom

Each rule file is a bare spec dict, loadable with `cel_core.parse_spec(json.load(f))`.
Everything the dataset generator needs beyond the spec (initial densities,
split, family, screened regime) lives in `manifest.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cel_ai.rule_catalog import curated_rules  # noqa: E402
from cel_ai.rule_sampler import build_sampled_rules, rule_fingerprint, screen_rule  # noqa: E402
from cel_core import parse_spec  # noqa: E402


def _write_spec(path: Path, spec_dict: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec_dict, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=400, help="number of sampled rules")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=Path("data/rules/custom"))
    ap.add_argument("--max-steps", type=int, default=256, help="screening horizon")
    ap.add_argument("--grid", type=int, default=32, help="screening grid side")
    args = ap.parse_args()

    out: Path = args.out
    screen_kwargs = {"shape": (args.grid, args.grid), "max_steps": args.max_steps}
    t0 = time.perf_counter()
    entries: list[dict] = []

    print(f"Curated rules -> {out / 'curated'}")
    curated = curated_rules()
    curated_fps: set[str] = set()
    for rule in curated:
        rel = f"curated/{rule.rule_id}.json"
        spec_dict = rule.spec.model_dump(mode="json")
        assert parse_spec(spec_dict) == rule.spec, rule.rule_id  # round-trip through validation
        _write_spec(out / rel, spec_dict)
        screen = screen_rule(rule.spec, rule.init_densities, **screen_kwargs)
        entry = rule.manifest_entry(rel)
        entry.update(bucket=screen.bucket, screen=screen.per_seed, fingerprint=rule_fingerprint(rule.spec))
        curated_fps.add(entry["fingerprint"])
        entries.append(entry)
        print(f"  {rule.rule_id:<28} {screen.bucket}")

    print(f"Sampling {args.n} rules (seed {args.seed}) ...")
    sampled, report = build_sampled_rules(
        args.n,
        seed=args.seed,
        screen_kwargs=screen_kwargs,
        exclude_fingerprints=curated_fps,
        progress=True,
    )
    for rule in sampled:
        rel = f"sampled/{rule.rule_id}.json"
        spec_dict = rule.spec.model_dump(mode="json")
        assert parse_spec(spec_dict) == rule.spec, rule.rule_id
        _write_spec(out / rel, spec_dict)
        entries.append(rule.manifest_entry(rel))

    manifest = {
        "version": 1,
        "description": "CelLab Lab 11 custom-rule set. Specs are CustomRuleSpec JSON; "
        "splits are disjoint by rule. 'test_ood' marks curated rules held out entirely.",
        "screening": {"grid": [args.grid, args.grid], "max_steps": args.max_steps, "seeds": [0, 1]},
        "sampling_report": report,
        "rules": entries,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"\nWrote {len(curated)} curated + {len(sampled)} sampled rules to {out} "
          f"in {time.perf_counter() - t0:.1f}s")
    print(json.dumps({k: report[k] for k in ("attempts", "filled", "shortfall", "splits", "families",
                                              "candidate_stats")}, indent=2))


if __name__ == "__main__":
    main()

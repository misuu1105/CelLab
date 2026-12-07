"""Lab 6 demo: Q1-Q5 answers and save/reload/continue checks on four automata.

For each scenario the script prints the answers to the five analytical queries,
saves the state reached after `--split` steps to JSON and NPZ, reloads both
files, advances `--extra` more steps, and asserts that the result is identical
to an uninterrupted run of `split + extra` steps.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cel_core import (  # noqa: E402
    Agent,
    AutomataOracle,
    BaseAutomatonSpec,
    ForestFireSpec,
    GenerationsSpec,
    LangtonSpec,
    LifeLikeSpec,
    SimulationEngine,
    WorldState,
    make_rng_state,
    parse_spec,
)
from cel_core.init_world import place_preset, random_grid, stamp  # noqa: E402

GLYPHS = {
    "Life": ".#",
    "Brian's Brain": ".#o",
    "Langton's Ant": ".#",
    "Forest Fire": ".TF",
}


@dataclass
class Scenario:
    title: str
    spec: BaseAutomatonSpec
    initial: WorldState
    pattern: np.ndarray  # sub-grid searched by Q3
    pattern_label: str
    count_state: int  # state counted by Q4
    count_label: str
    glyphs: str


# ---------------------------------------------------------------- scenarios


def life_scenario() -> Scenario:
    # Offsets keep the glider's diagonal path (y - x = -28) clear of the pulsar.
    size = (64, 64)
    grid = place_preset("glider", size, offset=(2, 30)).grid
    grid = stamp(grid, place_preset("pulsar", (13, 13), offset=(0, 0)).grid, (40, 40))
    return Scenario(
        title="Life (glider + pulsar)",
        spec=LifeLikeSpec(),
        initial=WorldState(grid=grid),
        pattern=np.array([[0, 1, 0], [0, 0, 1], [1, 1, 1]]),
        pattern_label="glider (initial phase)",
        count_state=1,
        count_label="ALIVE",
        glyphs=GLYPHS["Life"],
    )


def brain_scenario() -> Scenario:
    grid = random_grid((32, 32), {1: 0.15, 2: 0.10}, seed=11)
    return Scenario(
        title="Brian's Brain (random, seed 11)",
        spec=GenerationsSpec(),
        initial=WorldState(grid=grid),
        pattern=np.array([[1, 1], [1, 1]]),
        pattern_label="2x2 FIRING block",
        count_state=1,
        count_label="FIRING",
        glyphs=GLYPHS["Brian's Brain"],
    )


def langton_scenario() -> Scenario:
    return Scenario(
        title="Langton's Ant",
        spec=LangtonSpec(),
        initial=place_preset("single_ant", (32, 32)),
        pattern=np.array([[1, 1]]),
        pattern_label="two adjacent BLACK cells",
        count_state=1,
        count_label="BLACK",
        glyphs=GLYPHS["Langton's Ant"],
    )


def forest_scenario() -> Scenario:
    seed = 42
    spec = ForestFireSpec(p_growth=0.02, p_lightning=0.001, seed=seed)
    grid = random_grid((32, 32), {1: 0.55, 2: 0.02}, seed=seed)
    return Scenario(
        title="Forest Fire (seed 42)",
        spec=spec,
        initial=WorldState(grid=grid, rng_state=make_rng_state(seed)),
        pattern=np.array([[2, 2]]),
        pattern_label="two adjacent FIRE cells",
        count_state=2,
        count_label="FIRE",
        glyphs=GLYPHS["Forest Fire"],
    )


# -------------------------------------------------------------- persistence


def save_json(path: Path, spec: BaseAutomatonSpec, state: WorldState) -> None:
    payload = {"spec": json.loads(spec.model_dump_json()), "state": state.to_dict()}
    path.write_text(json.dumps(payload))


def load_json(path: Path) -> tuple[BaseAutomatonSpec, WorldState]:
    payload = json.loads(path.read_text())
    return parse_spec(payload["spec"]), WorldState.from_dict(payload["state"])


def save_npz(path: Path, spec: BaseAutomatonSpec, state: WorldState) -> None:
    data = state.to_dict()
    agents = np.array(
        [[a["y"], a["x"], a["direction"]] for a in data["agents"]], dtype=np.int64
    ).reshape(-1, 3)
    np.savez_compressed(
        path,
        grid=state.grid,
        agents=agents,
        step=np.int64(state.step),
        halted=np.bool_(state.halted),
        rng_state=np.array(json.dumps(data["rng_state"])),
        spec=np.array(spec.model_dump_json()),
    )


def load_npz(path: Path) -> tuple[BaseAutomatonSpec, WorldState]:
    with np.load(path, allow_pickle=False) as z:
        agents = [Agent(int(y), int(x), int(d)) for y, x, d in z["agents"]]
        state = WorldState(
            grid=z["grid"],
            agents=agents,
            step=int(z["step"]),
            rng_state=json.loads(str(z["rng_state"])),
            halted=bool(z["halted"]),
        )
        return parse_spec(str(z["spec"])), state


# ------------------------------------------------------------------ helpers


def render(grid: np.ndarray, glyphs: str) -> str:
    return "\n".join("".join(glyphs[int(v)] for v in row) for row in grid)


def assert_same(a: WorldState, b: WorldState, label: str) -> None:
    assert a.to_dict() == b.to_dict(), f"{label}: resumed run differs from uninterrupted run"


def report_queries(sc: Scenario, engine: SimulationEngine, n: int, max_steps: int) -> None:
    oracle = AutomataOracle(engine)

    q1 = oracle.state_at(n)
    print(f"Q1 state at step {n}:")
    print(render(q1.grid, sc.glyphs))

    q2 = oracle.stability(max_steps)
    print(f"Q2 stability within {max_steps} steps: reached={q2.reached}, step={q2.step}")

    q3 = oracle.occurs(sc.pattern, n)
    shown = q3.positions[:5]
    print(
        f"Q3 pattern '{sc.pattern_label}' within {n} steps: found={q3.found}, "
        f"first_step={q3.first_step}, positions(first 5)={shown}"
    )

    q4 = oracle.count_at(sc.count_state, n)
    print(f"Q4 count of {sc.count_label} at step {n}: {q4.count}")

    q5 = oracle.cycle(max_steps)
    print(
        f"Q5 cycle within {max_steps} steps: has_cycle={q5.has_cycle}, "
        f"transient={q5.transient_t}, period={q5.period_l}, regime={q5.regime}"
    )


def run_scenario(sc: Scenario, out_dir: Path, split: int, extra: int, max_steps: int) -> None:
    print("=" * 72)
    print(sc.title)
    print("=" * 72)

    engine = SimulationEngine(sc.spec, sc.initial, store_history=False)
    report_queries(sc, engine, split + extra, max_steps)

    slug = "".join(c if c.isalnum() else "_" for c in sc.title.lower()).strip("_")
    uninterrupted = SimulationEngine(sc.spec, sc.initial, store_history=False).run(split + extra)

    first_leg = SimulationEngine(sc.spec, sc.initial, store_history=False)
    checkpoint = first_leg.run(split)

    json_path = out_dir / f"{slug}.json"
    npz_path = out_dir / f"{slug}.npz"
    save_json(json_path, sc.spec, checkpoint)
    save_npz(npz_path, sc.spec, checkpoint)
    print(f"Saved checkpoint at step {checkpoint.step}: {json_path.name}, {npz_path.name}")

    for fmt, loader, path in (("JSON", load_json, json_path), ("NPZ", load_npz, npz_path)):
        spec, state = loader(path)
        assert_same(state, checkpoint, f"{fmt} reload")
        resumed = SimulationEngine(spec, state, store_history=False).run(extra)
        assert_same(resumed, uninterrupted, f"{fmt} continuation")
        print(f"{fmt}: reloaded, continued {extra} steps -> identical to uninterrupted run (step {resumed.step})")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("demo_output/lab6"))
    parser.add_argument("--split", type=int, default=50, help="steps before the checkpoint")
    parser.add_argument("--extra", type=int, default=50, help="steps after reloading")
    parser.add_argument("--max-steps", type=int, default=1000, help="limit for Q2 and Q5 scans")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for build in (life_scenario, brain_scenario, langton_scenario, forest_scenario):
        run_scenario(build(), args.out_dir, args.split, args.extra, args.max_steps)
    print("All persistence checks passed.")


if __name__ == "__main__":
    main()

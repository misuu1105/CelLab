"""Benchmarks: step throughput, periodic fast-forward time, and history memory."""

from __future__ import annotations

import argparse
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cel_core import (  # noqa: E402
    BaseAutomatonSpec,
    ForestFireSpec,
    GenerationsSpec,
    LangtonSpec,
    LifeLikeSpec,
    SimulationEngine,
    WorldState,
    build_rule,
    make_rng_state,
)
from cel_core.init_world import place_preset, random_grid  # noqa: E402

SIZES = (64, 128, 256)


def make_case(name: str, n: int) -> tuple[BaseAutomatonSpec, WorldState]:
    shape = (n, n)
    if name == "Life":
        return LifeLikeSpec(), WorldState(random_grid(shape, {1: 0.3}, seed=1))
    if name == "Brian's Brain":
        return GenerationsSpec(), WorldState(random_grid(shape, {1: 0.15, 2: 0.1}, seed=1))
    if name == "Langton's Ant":
        return LangtonSpec(), place_preset("single_ant", shape)
    if name == "Forest Fire":
        spec = ForestFireSpec(p_growth=0.02, p_lightning=0.001, seed=1)
        grid = random_grid(shape, {1: 0.55, 2: 0.02}, seed=1)
        return spec, WorldState(grid, rng_state=make_rng_state(1))
    raise ValueError(name)


CASES = ("Life", "Brian's Brain", "Langton's Ant", "Forest Fire")


def steps_per_second(spec: BaseAutomatonSpec, state: WorldState, budget: float) -> float:
    """Step the rule directly (no cycle tracking) for about `budget` seconds."""
    rule = build_rule(spec)
    rule.step(state)  # warm-up
    steps = 0
    start = time.perf_counter()
    while True:
        state = rule.step(state)
        steps += 1
        elapsed = time.perf_counter() - start
        if elapsed >= budget:
            return steps / elapsed


def bench_throughput(budget: float) -> None:
    print("== Throughput (steps/sec, rule.step only) ==")
    print(f"{'automaton':<16}" + "".join(f"{f'{n}x{n}':>12}" for n in SIZES))
    for name in CASES:
        row = []
        for n in SIZES:
            spec, state = make_case(name, n)
            row.append(steps_per_second(spec, state, budget))
        print(f"{name:<16}" + "".join(f"{v:>12.1f}" for v in row))
    print()


def periodic_state(n: int) -> tuple[BaseAutomatonSpec, WorldState]:
    """Pulsar on a toroidal grid: period-3 oscillator, so cycle detection triggers."""
    return LifeLikeSpec(), place_preset("pulsar", (n, n))


def bench_fast_forward(target: int, size: int) -> None:
    print(f"== Fast-forward to N={target:,} on a periodic run (pulsar, {size}x{size}) ==")
    spec, initial = periodic_state(size)
    sps = steps_per_second(spec, initial, 0.5)
    print(f"naive stepping estimate: {target / sps:,.0f} s at {sps:,.0f} steps/sec")
    reference = None
    for store_history in (True, False):
        engine = SimulationEngine(spec, initial, store_history=store_history)
        start = time.perf_counter()
        result = engine.run(target)
        elapsed = time.perf_counter() - start
        assert result.step == target
        if reference is None:
            reference = result
        else:
            assert np.array_equal(reference.grid, result.grid)
        print(
            f"store_history={store_history!s:<5}: {elapsed * 1000:8.2f} ms "
            f"(transient={engine.transient}, period={engine.period})"
        )
    print()


def bench_memory(size: int, steps: int) -> None:
    print(f"== Memory after {steps} steps at {size}x{size} (tracemalloc) ==")
    print(f"{'automaton':<16}{'history':>9}{'stored':>8}{'current KiB':>14}{'peak KiB':>12}")
    for name in ("Life", "Forest Fire"):
        for store_history in (True, False):
            spec, initial = make_case(name, size)
            tracemalloc.start()
            engine = SimulationEngine(spec, initial, store_history=store_history)
            engine.run(steps)
            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            print(
                f"{name:<16}{('on' if store_history else 'off'):>9}{len(engine.history):>8}"
                f"{current / 1024:>14.1f}{peak / 1024:>12.1f}"
            )
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=float, default=1.0, help="seconds per throughput cell")
    parser.add_argument("--target", type=int, default=1_000_000, help="fast-forward step count")
    parser.add_argument("--ff-size", type=int, default=64, help="grid side for fast-forward")
    parser.add_argument("--mem-size", type=int, default=128, help="grid side for memory test")
    parser.add_argument("--mem-steps", type=int, default=500, help="steps for memory test")
    args = parser.parse_args()

    bench_throughput(args.budget)
    bench_fast_forward(args.target, args.ff_size)
    bench_memory(args.mem_size, args.mem_steps)


if __name__ == "__main__":
    main()


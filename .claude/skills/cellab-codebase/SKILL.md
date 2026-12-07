---
name: cellab-codebase
description: How the CelLab code is laid out and how to work in it, covering the cel_core engine, rules, oracle, hashing, storage.py, the Streamlit app.py, tests and scripts, plus the commands to run them. Use it before writing, debugging, reviewing or explaining CelLab code, running the tests, the demo or the GUI, or when a change touches spec validation, cycle detection, fast-forwarding, Q1–Q5 queries or save/load.
---

# Working in the CelLab codebase

`docs/ARHITECTURE.md` is the full module-by-module reference, with a suggested reading order. Read the section you need there instead of re-deriving it. This skill covers what that file leaves out: commands, conventions and the traps.

## Commands (always use the project venv)

```bash
.venv/bin/python -m pytest -q                 # full suite, ~5 s, all green is the baseline
.venv/bin/python -m pytest tests/test_oracle.py -q -k cycle
.venv/bin/streamlit run app.py                # GUI (Streamlit is installed in .venv but NOT listed in pyproject.toml)
.venv/bin/python scripts/demo_lab6.py         # Q1–Q5 demo + JSON/NPZ round-trip, writes demo_output/lab6/
.venv/bin/python scripts/benchmark.py         # throughput, 1M-step fast-forward, memory
```

Run the full suite after any change in `cel_core/` or `storage.py`, and report the pass count.

## Map

```text
cel_core/types.py        WorldState(grid uint8, agents, step, rng_state, halted), enums, QueryResultQ1..Q5
cel_core/spec.py         Pydantic v2 specs, discriminated on `kind`:
                         lifelike | generations | langton | forest_fire | custom
                         AutomatonSpec union, parse_spec(dict|json|model)
cel_core/grid.py         pad() per boundary, neighbor_count() via convolve2d
cel_core/hashing.py      state_key(): raw bytes up to 65,536 cells, else BLAKE2b-16
cel_core/init_world.py   PRESETS, stamp(), place_preset(), random_grid(seed)
cel_core/rules/          BaseRule.step() (pure), RULE_REGISTRY, build_rule()
  custom.py              CustomRule: ordered TransitionClause list, first match wins per cell
cel_core/engine.py       CycleTracker, SimulationEngine.run/state_at with modular jump
cel_core/oracle.py       AutomataOracle: state_at, stability, occurs, count_at, cycle
storage.py               save_simulation(state, spec, base) -> base.json + base.npz; load_simulation(base) -> (state, spec) | None
app.py                   Streamlit UI; SPEC_MAP lists which automata the GUI offers
```

The public API is re-exported from `cel_core/__init__.py`. Add anything new to both the import list and `__all__`.

## Invariants (do not break these)

- **Rules are pure.** `BaseRule.step()` returns a new `WorldState` with `step + 1` and never changes its input. Copy the grid and agents, and deep-copy `rng_state` when the rule is deterministic.
- **The hash ignores `step`.** That is what makes cycle detection work. Add any field that affects the dynamics (for example a new agent attribute or timer) to `hashing.state_payload`, or Q2 and Q5 will report false cycles.
- **Stochastic determinism.** Rebuild the generator from `state.rng_state` (or `make_rng_state(spec.seed)` when it is None). Draw the random numbers, then store the advanced `bit_generator.state` in the new `WorldState`. The same seed must give the same trajectory, and the tests check this.
- **Specs are strict.** They use `extra="forbid"`, `validate_assignment=True`, reject booleans in integer and float fields, and require `len(state_names) == num_states`. New spec fields follow the same pattern: a `field_validator` for types and a `model_validator` for cross-field checks.
- **Oracle scans never change the engine.** `_scan()` replays from `engine.initial_state` with its own `CycleTracker`.
- **Persistence round-trips exactly.** Save at step k, reload, run m steps: the result must equal an uninterrupted k+m run, including the RNG and agents. `scripts/demo_lab6.py` and `tests/test_custom_rule.py` check this.

## Conventions

- Python ≥3.11, `from __future__ import annotations`, type hints, NumPy-vectorized updates (no per-cell Python loops except over agents).
- New code, names and docstrings are in English. `app.py` and `storage.py` contain Romanian comments and UI text. Keep that style when editing those UI strings, unless the user asks for a translation.
- Tests go in `tests/test_<module>.py`, written as plain pytest functions with `subTest`-style parametrization where the existing files already use it.
- Do not commit generated files: `*.npz` is gitignored, but `salvare curenta.json`, `test_save.json` and `demo_output/` are not. Ask before adding them.

## Gotchas

- `WorldState.grid` is converted to `uint8`, so values above 255 wrap around without any error.
- `neighbor_count` counts one state at a time. Rules that need counts for several states call it once per state, as `CustomRule` does with `needed_states`.
- `CycleTracker` gives up after `max_tracked_states` (100,000 by default) and sets `exhausted`. On a large chaotic grid Q5 then returns `no_cycle_within_limit`, which does not mean "no cycle exists".
- Toroidal Q3 sub-pattern search pads the grid, so a pattern can be found across the wrap edge. Fixed and reflective boundaries do not pad.
- In `app.py`, `SPEC_MAP` holds spec instances built when the module loads. Streamlit reruns the script on every interaction, so keep engine state in `st.session_state`, not in module globals.

---
name: cellab-add-automaton
description: Step-by-step checklist for adding a new automaton to CelLab, either as a new `kind` (spec, rule class, registry, exports, GUI, tests, docs) or as a CustomRuleSpec recipe when the existing clause engine can already express it. Use it when the user wants to support a new cellular automaton (Rule 30, Cyclic CA, SIR, Voter, Sandpile, Schelling, etc.), add a preset, or extend spec.py and rules/.
---

# Adding an automaton to CelLab

## 0. Can `custom` already express it?

Try this first, because it avoids new code. `CustomRuleSpec` holds an ordered list of `TransitionClause(from_state, to_state, neighbor_state=None, min_neighbors=0, max_neighbors=None, probability=1.0)`. For each cell, the first clause that matches wins. Cells with no matching clause keep their state.

It fits rules that depend only on **the cell's own state, plus the count of neighbors in a single state, plus an optional probability**. That covers Cyclic CA, Voter, Crystal growth, threshold SIR and many Life variants. Example, cyclic CA with K=4 and threshold 2:

```python
CustomRuleSpec(
    name="Cyclic CA K=4", num_states=4, neighborhood="moore", boundary="toroidal",
    transitions=[TransitionClause(from_state=s, to_state=(s + 1) % 4,
                                  neighbor_state=(s + 1) % 4, min_neighbors=2)
                 for s in range(4)],
)
```

If this works, add a test or a demo scenario that uses it, and stop there.

It does **not** fit, so a new `kind` is needed, when the rule:
- depends on neighbor **positions** (Rule 30, Falling Sand)
- moves agents (Schelling, Traffic, Predator-Prey)
- needs non-`uint8` values (Heat; Sandpile with large piles)
- combines counts of several states in one condition.

## 1. Spec: `cel_core/spec.py`

1. Subclass `BaseAutomatonSpec` with `kind: Literal["<new_kind>"] = "<new_kind>"`, plus defaults so `NewSpec()` is valid without arguments (`app.py` builds specs that way).
2. Add field validators that reject booleans in integer and float fields (copy the pattern from `ForestFireSpec`), and a `model_validator(mode="after")` that calls `self._validate_common_invariants()`.
3. If the rule uses randomness, add `seed: int | None` and an `is_stochastic` property.
4. Add the class to the `AutomatonSpec` `Union[...]`, or `parse_spec` will not accept it.

## 2. Rule: `cel_core/rules/<new_kind>.py`

- Subclass `BaseRule`, set `spec_type = NewSpec`, and implement only `_transition(state) -> WorldState`. `BaseRule.step` already handles `halted`.
- Return a new `WorldState(grid=..., agents=[a.copy() ...], step=state.step + 1, rng_state=..., halted=...)`, and never change `state`.
- Vectorize the update with `neighbor_count` / `pad` from `cel_core.grid`.
- For randomness, use `generator_from_state(state.rng_state or make_rng_state(spec.seed))`, then store `gen.bit_generator.state` in the result.
- If the state holds anything new besides `grid`, `agents` and `halted`, extend `hashing.state_payload` so cycle detection sees it.

## 3. Wire it up

- `cel_core/rules/__init__.py`: import it, add `NewSpec: NewRule` to `RULE_REGISTRY`, and add it to `__all__`.
- `cel_core/__init__.py`: export `NewSpec` (and the rule class, if it is public) and add both to `__all__`.
- Optional: add a preset to `PRESETS` in `cel_core/init_world.py`.
- GUI: add an entry to `SPEC_MAP` in `app.py`. If the automaton needs a special initial state, add a branch to `create_initial_engine`. If it has more than 10 states, extend `PALETTE`.

## 4. Tests: `tests/`

Add tests to `test_spec.py`, `test_rules.py` and `test_oracle.py`, or to a new `test_<new_kind>.py`. Cover at least:
- spec validation: valid defaults, rejected bad values, booleans rejected, a `parse_spec` round-trip through JSON
- one hand-computed step on a tiny grid for each boundary condition you support
- purity: the input state is unchanged after `step()`
- determinism: the same seed gives the same N-step result (stochastic rules only)
- a known Q5 result (fixed point or period) on a small hand-built configuration
- a `storage.save_simulation` / `load_simulation` round-trip, then resuming to match an uninterrupted run.

Then run `.venv/bin/python -m pytest -q` and report the counts.

## 5. Docs

Update `docs/ARHITECTURE.md` (repository layout, spec list, and a Layer 3 entry). Then update the "Engine today" column in `.claude/skills/cellab-project/references/automata-catalog.md`.

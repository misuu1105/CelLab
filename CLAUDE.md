# CelLab

AI-course team project (UAIC, Learn&Earn award candidate). The user describes a 2D cellular automaton in natural language; the system validates it, simulates N generations, displays/stores them, and answers analytical questions about it. Team: Acasandrei Mihai (engine, math, ML) and Danila Emanuel (NL parser, Streamlit GUI, integration).

## Hard constraints (check every change against these)

1. **LLM/agent calls are allowed in the app** (the professor approved this, overriding the original course text). The NL parser (Lab 13) may use an LLM, local or API-based, alongside or instead of regex/Lark/spaCy. Whatever the parser uses, its output must still go through the Pydantic spec validation before anything runs. Read API keys from the environment, never hard-code or commit them.
2. **Answer all five questions** for every supported automaton (course minimum is 3; we target 5):
   - Q1 state after N steps · Q2 when it becomes stable · Q3 does a configuration ever occur · Q4 count of cells of type X after N steps · Q5 does it enter a cycle (transient T, period L).
   - **AI answers every question, by design.** Each of Q1–Q5 is answered by a trained model, even where the oracle (`cel_core/oracle.py`) is exact and cheaper (e.g. Q5 via hashing is exact in O(T+L)). This is a deliberate choice for an AI course, not an oversight. The oracle is the ground truth: it labels training data and, for every AI answer, the user (and the professor) must be able to run the automaton deterministically and see the oracle's exact answer next to the model's, with a correct/incorrect verdict. The model's answer is the primary one; the oracle's is the check. Report the gap honestly (accuracy, speed vs. N, failure cases). See `cellab-project` → `references/ai-plan.md`.
3. **GUI must let the user** enter the text description, set parameters (generations, initial state set or generated, store intermediates or not), and view intermediate/final states.
4. **All agent conversations are a graded deliverable.** Remind the user to export chats at the end of substantial sessions (`cellab-export-chat-logs` skill → `conversations-macasandrei/agentic/`).
5. Final submission needs: full source, chat logs, NN/RL training Q&A sets, and install/config/usage docs.

## Schedule

L6 D2 engine + storage, tested on 2–3 automata (current branch `lab6-deliverable`) · L11 D3 dataset of generations + NN/RL experiment · L13 D4 natural-language rule parser · L14 final presentation. Extra credit: covering all Q types, a significant dataset validated with NN/RL, harder automata (Rule 30, Langton's Ant, ecosystems). Details and team split: `cellab-project` skill.

## Commands (always use the project venv)

```bash
.venv/bin/python -m pytest -q            # full suite, all green is the baseline
.venv/bin/streamlit run app.py           # GUI (streamlit is in .venv but not in pyproject.toml)
.venv/bin/python scripts/demo_lab6.py    # Q1–Q5 demo + save/load round-trip
.venv/bin/python scripts/benchmark.py
```

Run the full suite after any change to `cel_core/` or `storage.py` and report the pass count.

## Layout

- `cel_core/`: `spec.py` (Pydantic specs, discriminated on `kind`), `rules/` (one pure rule per kind + `custom.py` clause engine), `engine.py` (simulation + cycle tracking/fast-forward), `oracle.py` (Q1–Q5), `hashing.py`, `grid.py`, `init_world.py`, `types.py`. Public API re-exported from `cel_core/__init__.py`.
- `storage.py`: JSON + NPZ save/load. `app.py`: Streamlit GUI (`SPEC_MAP` = automata offered).
- `docs/ARHITECTURE.md`: module-by-module reference; read the relevant section instead of re-deriving.
- `docs/LAB11_AI_PLAN.md`: numbered Lab 11 AI implementation plan. "Execute step N" refers to step N there; follow its scope and done criteria, then stop.

## Key invariants

- Rules are pure: `step()` returns a new `WorldState` and never mutates its input.
- State hash ignores `step`; anything that affects dynamics (agents, timers, RNG for stochastic specs) must be in `hashing.state_payload`, or Q2/Q5 break.
- Stochastic specs take a seed; same seed → same trajectory. Save at step k + resume m steps must equal an uninterrupted k+m run.
- Specs are strict (`extra="forbid"`, booleans rejected in numeric fields).
- `WorldState.grid` is `uint8`: numeric automata (Heat, large Sandpile) don't fit without a design change.

## Conventions

- Python ≥3.11, type hints, NumPy-vectorized updates (no per-cell Python loops).
- New code, identifiers and docs in English. Existing Romanian UI strings/comments in `app.py` and `storage.py` stay unless asked.
- Don't commit generated files (`demo_output/`, `salvare curenta.json`, `test_save.json`, `*.npz`) without asking.

## Skills

- `cellab-codebase`: working in the code, traps, gotchas.
- `cellab-add-automaton`: checklist for a new automaton (try `CustomRuleSpec` first).
- `cellab-project`: course rules, deliverables, AI-model plan, 15-automata reference catalog.
- `cellab-export-chat-logs`: export Claude Code sessions for submission.

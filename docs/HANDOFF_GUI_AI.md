# Hand-off: showing the AI answers (Q1–Q5) in the GUI

For Emanuel. The AI side is in `cel_ai/predict.py`. Nothing in `app.py` or `storage.py` was changed; this note is all the GUI needs.

## Install

The models need the optional `[ai]` extra (torch + matplotlib):

```bash
.venv/bin/pip install -e ".[ai]"
```

The checkpoints live in `models/` (`stepper_clause.pt`, `stepper_langton.pt`, `dynamics.pt`, `dynamics_langton.pt`, `counts.pt`, `counts_langton.pt`; each is under 5 MB). If torch or a checkpoint is missing, `answer()` still returns the oracle answer with a verdict saying why the AI is unavailable. It never raises for that.

## What to call

```python
from cel_ai.predict import AIAnswerer

ai = AIAnswerer.load("models")             # cache it, e.g. with @st.cache_resource
ans = ai.answer("Q1", chosen_spec, engine.initial_state, n=generations)
# ans.model_answer   -> QueryResultQ1 (same types as AutomataOracle)
# ans.oracle_answer  -> QueryResultQ1 from a fresh AutomataOracle
# ans.verdict        -> "correct" | "incorrect" | "not comparable cell-by-cell" | "AI not available ..."
# ans.details        -> dict (per-question extras, see below)
# ans.model_time_s, ans.oracle_time_s
```

Signature:

```python
AIAnswerer.answer(
    question: Literal["Q1", "Q2", "Q3", "Q4", "Q5"],
    spec, initial_state: WorldState, *,
    n: int | None = None,           # Q1, Q3, Q4: absolute step (>= initial_state.step)
    max_steps: int = 1024,          # Q2, Q5: search limit, as in AutomataOracle
    pattern: np.ndarray | None = None,  # Q3
    state_value: int | None = None,     # Q4
) -> AIAnswer
```

`AIAnswerer.load(models_dir="models", device=None, warmup_k=1)`. Keep `warmup_k=1`: the AI then sees only the initial state and does not simulate. `warmup_k` up to 4 lets the models see a few simulated steps, which improves Q2/Q5.

It works for every entry of `SPEC_MAP` (Game of Life, Brian's Brain, Langton's Ant with one ant, Forest Fire) and for any `custom` spec. A spec kind with no model, or a Langton state with more than one ant, gets the verdict `"AI not available for kind X"` and only the oracle answer.

## What to display

Show the model's answer as the main result and the oracle's answer next to it, always, with the verdict and the two timings.

| Q | `model_answer` | Useful `details` keys |
| --- | --- | --- |
| Q1 | `.state` (a `WorldState`: grid + ant) | `cell_accuracy`, `unsure` (rollout cap hit), `predicted_T`, `predicted_L`; stochastic rules: `probabilities` (`[num_states, H, W]` map, can be shown as an image), `nll_of_oracle_state`, `expected_counts`, `oracle_counts` |
| Q2 | `.reached`, `.step` | `p_stable`, `predicted_regime`, `model_regime`, `cycle_verified` |
| Q3 | `.found`, `.first_step`, `.positions` | `p_found`, `unsure` |
| Q4 | `.count` | `expected_count` (Q1-pipeline count, the primary answer), `source`, `gated_count` and `counts_net` (the CountsNet alternatives, shown for comparison), `gate`, `abs_error`, `rel_error` |
| Q5 | `.has_cycle`, `.transient_t`, `.period_l`, `.regime` | `regime_probs` (dict regime -> probability), `regime_correct`, `cycle_verified`, `model_T`, `model_L`, `model_regime` |

For stochastic rules (Forest Fire) Q1/Q3/Q4 come back as `"not comparable cell-by-cell"`. The oracle's run is one random realisation, so show the probabilistic details (expected counts, `p_found`) instead of a right/wrong mark.

## 10-line example

```python
import streamlit as st
from cel_ai.predict import AIAnswerer

@st.cache_resource
def get_ai():
    return AIAnswerer.load("models")

if st.button("Ask the AI"):
    ans = get_ai().answer("Q5", chosen_spec, engine.initial_state, max_steps=1024)
    col1, col2 = st.columns(2)
    col1.metric("AI", f"{ans.model_answer.regime} (T={ans.model_answer.transient_t}, L={ans.model_answer.period_l})" if ans.model_answer else "-")
    col2.metric("Oracle", f"{ans.oracle_answer.regime} (T={ans.oracle_answer.transient_t}, L={ans.oracle_answer.period_l})")
    st.caption(f"Verdict: {ans.verdict} · AI {ans.model_time_s*1000:.0f} ms · oracle {ans.oracle_time_s*1000:.0f} ms")
```

For Q1, `ans.model_answer.state.grid` and `ans.oracle_answer.state.grid` can be drawn with the same function the GUI already uses for grids.

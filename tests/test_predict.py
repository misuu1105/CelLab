"""Step-9 checks: AIAnswerer returns a well-formed AIAnswer for every GUI spec x Q1–Q5.

The specs mirror `SPEC_MAP` in app.py (not imported: it starts Streamlit).
Model-backed tests skip when the checkpoints are missing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

import cel_ai.predict as predict_mod  # noqa: E402
from cel_ai.predict import NOT_COMPARABLE, QUESTIONS, AIAnswer, AIAnswerer  # noqa: E402
from cel_core.init_world import place_preset, random_grid  # noqa: E402
from cel_core.spec import ForestFireSpec, GenerationsSpec, LangtonSpec, LifeLikeSpec  # noqa: E402
from cel_core.types import QueryResultQ1, QueryResultQ2, QueryResultQ3, QueryResultQ4, QueryResultQ5, WorldState  # noqa: E402

MODELS = Path(__file__).resolve().parents[1] / "models"
NEEDED = ["stepper_clause.pt", "dynamics.pt", "counts.pt", "stepper_langton.pt", "dynamics_langton.pt", "counts_langton.pt"]
HAVE_MODELS = all((MODELS / n).exists() for n in NEEDED)

GUI_SPECS = {
    "Game of Life": LifeLikeSpec(),
    "Brian's Brain": GenerationsSpec(),
    "Langton's Ant": LangtonSpec(),
    "Forest Fire": ForestFireSpec(p_growth=0.02, p_lightning=0.001),
}
RESULT_TYPES = {"Q1": QueryResultQ1, "Q2": QueryResultQ2, "Q3": QueryResultQ3, "Q4": QueryResultQ4, "Q5": QueryResultQ5}


def _initial(name: str, size: int = 20) -> WorldState:
    if name == "Langton's Ant":
        return place_preset("single_ant", (size, size))
    return WorldState(grid=random_grid((size, size), {1: 0.2}, seed=3))


def _params(q: str, state: WorldState) -> dict:
    if q in ("Q1", "Q4"):
        return {"n": 12, "state_value": 1} if q == "Q4" else {"n": 12}
    if q == "Q3":
        return {"n": 20, "pattern": state.grid[:2, :2].copy()}
    return {"max_steps": 256}


@pytest.fixture(scope="module")
def answerer() -> AIAnswerer:
    return AIAnswerer.load(MODELS, device="cpu")


@pytest.mark.skipif(not HAVE_MODELS, reason="trained checkpoints missing")
@pytest.mark.parametrize("name", list(GUI_SPECS))
@pytest.mark.parametrize("q", QUESTIONS)
def test_gui_specs_all_questions(answerer: AIAnswerer, name: str, q: str) -> None:
    spec = GUI_SPECS[name]
    state = _initial(name)
    ans = answerer.answer(q, spec, state, **_params(q, state))  # type: ignore[arg-type]
    assert isinstance(ans, AIAnswer)
    assert ans.question == q
    assert isinstance(ans.oracle_answer, RESULT_TYPES[q])
    assert isinstance(ans.model_answer, RESULT_TYPES[q]), ans.verdict
    assert ans.verdict in ("correct", "incorrect", NOT_COMPARABLE)
    if spec.is_stochastic and q in ("Q1", "Q3", "Q4"):
        assert ans.verdict == NOT_COMPARABLE
    assert ans.model_time_s >= 0 and ans.oracle_time_s >= 0
    if q == "Q1":
        assert ans.model_answer.state.grid.shape == state.grid.shape
        assert 0.0 <= ans.details["cell_accuracy"] <= 1.0


@pytest.mark.skipif(not HAVE_MODELS, reason="trained checkpoints missing")
def test_life_q1_one_step_is_correct(answerer: AIAnswerer) -> None:
    state = _initial("Game of Life")
    ans = answerer.answer("Q1", LifeLikeSpec(), state, n=1)
    assert ans.verdict == "correct"


def test_unsupported_kind_returns_oracle_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(predict_mod, "rule_family", lambda spec: None)
    ai = AIAnswerer.load(MODELS, device="cpu")
    state = _initial("Game of Life")
    for q in QUESTIONS:
        ans = ai.answer(q, LifeLikeSpec(), state, **_params(q, state))  # type: ignore[arg-type]
        assert ans.model_answer is None
        assert ans.verdict == "AI not available for kind lifelike"
        assert isinstance(ans.oracle_answer, RESULT_TYPES[q])


def test_missing_checkpoints_are_reported(tmp_path: Path) -> None:
    ai = AIAnswerer.load(tmp_path, device="cpu")
    ans = ai.answer("Q5", LifeLikeSpec(), _initial("Game of Life"))
    assert ans.model_answer is None and ans.verdict.startswith("AI not available: missing checkpoints")


def test_multi_ant_langton_is_unsupported() -> None:
    from cel_core.types import Agent, Direction

    grid = np.zeros((10, 10), np.uint8)
    state = WorldState(grid=grid, agents=[Agent(1, 1, Direction.N), Agent(5, 5, Direction.E)])
    ans = AIAnswerer.load(MODELS, device="cpu").answer("Q5", LangtonSpec(), state)
    assert ans.model_answer is None and "2 ants" in ans.verdict


def test_bad_arguments() -> None:
    ai = AIAnswerer.load(MODELS, device="cpu")
    with pytest.raises(ValueError):
        ai.answer("Q6", LifeLikeSpec(), _initial("Game of Life"))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ai.answer("Q1", LifeLikeSpec(), _initial("Game of Life"))


@pytest.mark.skipif(not HAVE_MODELS, reason="trained checkpoints missing")
@pytest.mark.parametrize(("cells", "regime"), [([(5, 4), (5, 5), (5, 6)], "periodic"), ([(4, 4), (4, 5), (5, 4), (5, 5)], "fixed_point")])
def test_life_q2_q5_simple_cycles_are_correct(answerer: AIAnswerer, cells: list, regime: str) -> None:
    import numpy as np

    grid = np.zeros((12, 12), np.uint8)
    for y, x in cells:
        grid[y, x] = 1
    state = WorldState(grid=grid)
    q5 = answerer.answer("Q5", LifeLikeSpec(), state, max_steps=64)
    assert q5.verdict == "correct", (q5.model_answer, q5.oracle_answer)
    assert q5.model_answer.regime == regime
    q2 = answerer.answer("Q2", LifeLikeSpec(), state, max_steps=64)
    assert q2.verdict == "correct", (q2.model_answer, q2.oracle_answer)

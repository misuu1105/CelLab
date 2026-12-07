"""Unit tests for TransitionClause, CustomRuleSpec, and CustomRule."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from cel_core import (
    AutomataOracle,
    CustomRuleSpec,
    GenerationsSpec,
    LifeLikeSpec,
    Neighborhood,
    SimulationEngine,
    TransitionClause,
    WorldState,
    parse_spec,
)
from cel_core.init_world import random_grid
from storage import load_simulation, save_simulation


def test_transition_clause_and_custom_spec_validation() -> None:
    # Reject out-of-range states
    with pytest.raises(ValidationError):
        CustomRuleSpec(
            num_states=2,
            transitions=[TransitionClause(from_state=2, to_state=0)],
        )
    with pytest.raises(ValidationError):
        CustomRuleSpec(
            num_states=2,
            transitions=[TransitionClause(from_state=0, to_state=-1)],
        )
    with pytest.raises(ValidationError):
        CustomRuleSpec(
            num_states=2,
            transitions=[TransitionClause(from_state=0, to_state=1, neighbor_state=2)],
        )

    # Reject neighbor bounds without neighbor_state
    with pytest.raises(ValidationError):
        TransitionClause(from_state=0, to_state=1, min_neighbors=2)
    with pytest.raises(ValidationError):
        TransitionClause(from_state=0, to_state=1, max_neighbors=4)

    # Reject min_neighbors > max_neighbors
    with pytest.raises(ValidationError):
        TransitionClause(
            from_state=0,
            to_state=1,
            neighbor_state=1,
            min_neighbors=5,
            max_neighbors=3,
        )

    # Reject max_neighbors > 4 on Von Neumann neighborhood
    with pytest.raises(ValidationError):
        CustomRuleSpec(
            neighborhood=Neighborhood.VON_NEUMANN,
            num_states=2,
            transitions=[
                TransitionClause(
                    from_state=0,
                    to_state=1,
                    neighbor_state=1,
                    min_neighbors=1,
                    max_neighbors=5,
                )
            ],
        )

    # Reject invalid probabilities and boolean integer fields
    with pytest.raises(ValidationError):
        TransitionClause(from_state=0, to_state=1, probability=1.5)
    with pytest.raises(ValidationError):
        TransitionClause(from_state=0, to_state=1, probability=-0.1)
    with pytest.raises(ValidationError):
        TransitionClause(from_state=True, to_state=1)  # type: ignore[arg-type]


def test_equivalence_with_game_of_life_and_brians_brain() -> None:
    initial_grid = random_grid((16, 16), {1: 0.3}, seed=123)

    # Conway's Game of Life (B3/S23) via CustomRuleSpec
    gol_custom = CustomRuleSpec(
        name="Custom GoL",
        num_states=2,
        state_names=["DEAD", "ALIVE"],
        transitions=[
            TransitionClause(
                from_state=0,
                to_state=1,
                neighbor_state=1,
                min_neighbors=3,
                max_neighbors=3,
            ),
            TransitionClause(
                from_state=1,
                to_state=0,
                neighbor_state=1,
                min_neighbors=0,
                max_neighbors=1,
            ),
            TransitionClause(
                from_state=1,
                to_state=0,
                neighbor_state=1,
                min_neighbors=4,
                max_neighbors=8,
            ),
        ],
    )
    eng_gol_ref = SimulationEngine(LifeLikeSpec(), WorldState(grid=initial_grid.copy()))
    eng_gol_cus = SimulationEngine(gol_custom, WorldState(grid=initial_grid.copy()))
    assert np.array_equal(eng_gol_ref.run(10).grid, eng_gol_cus.run(10).grid)

    # Brian's Brain via CustomRuleSpec
    bb_custom = CustomRuleSpec(
        name="Custom Brian's Brain",
        num_states=3,
        state_names=["OFF", "FIRING", "DYING"],
        transitions=[
            TransitionClause(
                from_state=0,
                to_state=1,
                neighbor_state=1,
                min_neighbors=2,
                max_neighbors=2,
            ),
            TransitionClause(from_state=1, to_state=2),
            TransitionClause(from_state=2, to_state=0),
        ],
    )
    eng_bb_ref = SimulationEngine(GenerationsSpec(), WorldState(grid=initial_grid.copy()))
    eng_bb_cus = SimulationEngine(bb_custom, WorldState(grid=initial_grid.copy()))
    assert np.array_equal(eng_bb_ref.run(10).grid, eng_bb_cus.run(10).grid)


def test_multistate_stochastic_oracle_and_storage_roundtrip(tmp_path) -> None:
    # 4-state Cyclic CA with stochastic rule parsed from JSON
    raw_spec = {
        "kind": "custom",
        "name": "4-State Cyclic CA",
        "boundary": "toroidal",
        "neighborhood": "moore",
        "num_states": 4,
        "state_names": ["S0", "S1", "S2", "S3"],
        "seed": 42,
        "transitions": [
            {
                "from_state": i,
                "to_state": (i + 1) % 4,
                "neighbor_state": (i + 1) % 4,
                "min_neighbors": 2,
                "max_neighbors": 8,
                "probability": 0.9,
            }
            for i in range(4)
        ],
    }
    spec = parse_spec(raw_spec)
    assert isinstance(spec, CustomRuleSpec)
    assert spec.is_stochastic

    grid = random_grid((12, 12), {1: 0.25, 2: 0.25, 3: 0.25}, seed=7)
    engine = SimulationEngine(spec=spec, initial_state=WorldState(grid=grid))
    oracle = AutomataOracle(engine)

    q1 = oracle.state_at(5)
    assert q1.step == 5
    q2 = oracle.stability(max_steps=10)
    assert isinstance(q2.reached, bool)
    q3 = oracle.occurs(q1.grid[:2, :2], n=5)
    assert q3.found
    q4 = oracle.count_at(state=2, n=5)
    assert q4.count == int(np.count_nonzero(q1.grid == 2))
    q5 = oracle.cycle(max_steps=10)
    assert isinstance(q5.has_cycle, bool)

    base_file = str(tmp_path / "custom_sim")
    save_simulation(engine.state, engine.spec, base_file)
    loaded = load_simulation(base_file)
    assert loaded is not None
    loaded_state, loaded_spec = loaded
    assert isinstance(loaded_spec, CustomRuleSpec)
    assert loaded_spec.name == "4-State Cyclic CA"
    assert np.array_equal(loaded_state.grid, engine.state.grid)

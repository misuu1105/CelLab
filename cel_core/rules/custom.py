"""Generic multi-state cellular automaton rule driven by CustomRuleSpec."""

from __future__ import annotations

import copy

import numpy as np

from cel_core.grid import neighbor_count
from cel_core.rules.base import BaseRule, generator_from_state, make_rng_state
from cel_core.spec import CustomRuleSpec
from cel_core.types import WorldState


class CustomRule(BaseRule):
    """Evaluates TransitionClause entries in order with first-match-wins semantics per cell."""

    spec_type = CustomRuleSpec

    def _transition(self, state: WorldState) -> WorldState:
        grid = state.grid
        self._validate_grid_values(grid)
        spec: CustomRuleSpec = self.spec  # type: ignore[assignment]

        needed_states = {
            t.neighbor_state for t in spec.transitions if t.neighbor_state is not None
        }
        counts: dict[int, np.ndarray] = {
            s: neighbor_count(
                grid,
                state=s,
                neighborhood=spec.neighborhood,
                boundary=spec.boundary,
                fixed_value=spec.fixed_boundary_state,
            )
            for s in needed_states
        }

        if spec.is_stochastic:
            rng_state = state.rng_state if state.rng_state is not None else make_rng_state(spec.seed)
            gen = generator_from_state(rng_state)
        else:
            gen = None
            new_rng_state = copy.deepcopy(state.rng_state)

        new_grid = grid.copy()
        transitioned = np.zeros(grid.shape, dtype=bool)
        max_n = spec.max_neighbors

        for clause in spec.transitions:
            if clause.probability == 0.0:
                continue
            mask = (grid == clause.from_state) & (~transitioned)
            if clause.neighbor_state is not None:
                n_cnt = counts[clause.neighbor_state]
                upper = clause.max_neighbors if clause.max_neighbors is not None else max_n
                mask &= (n_cnt >= clause.min_neighbors) & (n_cnt <= upper)
            if clause.probability < 1.0 and gen is not None:
                u = gen.random(grid.shape)
                mask &= u < clause.probability
            new_grid[mask] = clause.to_state
            transitioned |= mask

        if spec.is_stochastic and gen is not None:
            new_rng_state = gen.bit_generator.state

        return WorldState(
            grid=new_grid,
            agents=[a.copy() for a in state.agents],
            step=state.step + 1,
            rng_state=new_rng_state,
            halted=False,
        )

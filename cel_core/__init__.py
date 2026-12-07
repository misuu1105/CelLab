"""Core 2D cellular automata engine and analytical query modules."""

from cel_core.engine import CycleTracker, SimulationEngine
from cel_core.grid import MOORE_KERNEL, VON_NEUMANN_KERNEL, get_kernel, neighbor_count, pad
from cel_core.hashing import state_key
from cel_core.oracle import AutomataOracle
from cel_core.rules import BaseRule, CustomRule, build_rule, make_rng_state
from cel_core.spec import (
    SPEC_ADAPTER,
    AutomatonSpec,
    BaseAutomatonSpec,
    CustomRuleSpec,
    ForestFireSpec,
    GenerationsSpec,
    LangtonSpec,
    LifeLikeSpec,
    RuleSpec,
    TransitionClause,
    max_neighbors_for,
    parse_spec,
)
from cel_core.types import (
    Agent,
    BoundaryCondition,
    Direction,
    Neighborhood,
    QueryResultQ1,
    QueryResultQ2,
    QueryResultQ3,
    QueryResultQ4,
    QueryResultQ5,
    WorldState,
)

__all__ = [
    "MOORE_KERNEL",
    "SPEC_ADAPTER",
    "VON_NEUMANN_KERNEL",
    "Agent",
    "AutomataOracle",
    "AutomatonSpec",
    "BaseAutomatonSpec",
    "BaseRule",
    "BoundaryCondition",
    "CustomRule",
    "CustomRuleSpec",
    "CycleTracker",
    "Direction",
    "ForestFireSpec",
    "GenerationsSpec",
    "LangtonSpec",
    "LifeLikeSpec",
    "Neighborhood",
    "QueryResultQ1",
    "QueryResultQ2",
    "QueryResultQ3",
    "QueryResultQ4",
    "QueryResultQ5",
    "RuleSpec",
    "SimulationEngine",
    "TransitionClause",
    "WorldState",
    "build_rule",
    "get_kernel",
    "make_rng_state",
    "max_neighbors_for",
    "neighbor_count",
    "pad",
    "parse_spec",
    "state_key",
]

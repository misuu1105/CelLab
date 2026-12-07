"""Hand-picked CustomRuleSpec automata used as named rules in the Lab 11 dataset.

Every entry is a known automaton from the CA literature, written in the custom
clause language (first-match-wins, cells matching no clause keep their state).
They cover what the native kinds cannot: multi-state cyclic and excitable
media, WireWorld, non-contiguous B/S sets and stochastic epidemic models.
A few Life-like rules are included in clause form as a cross-check against
`LifeLikeSpec` and so the rule embedding sees the same dynamics written two ways.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Literal

from cel_core.spec import CustomRuleSpec, TransitionClause, max_neighbors_for
from cel_core.types import BoundaryCondition, Neighborhood

Split = Literal["train", "val", "test", "test_ood"]


@dataclass(frozen=True)
class CatalogRule:
    """A named custom automaton plus the metadata the dataset generator needs."""

    rule_id: str
    family: str
    spec: CustomRuleSpec
    init_densities: dict[int, float]
    split: Split = "train"
    source: str = ""
    notes: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)

    def manifest_entry(self, path: str) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "origin": "curated",
            "family": self.family,
            "path": path,
            "num_states": self.spec.num_states,
            "neighborhood": self.spec.neighborhood.value,
            "boundary": self.spec.boundary.value,
            "stochastic": self.spec.is_stochastic,
            "num_clauses": len(self.spec.transitions),
            "init_densities": {str(k): v for k, v in self.init_densities.items()},
            "split": self.split,
            "source": self.source,
            "notes": self.notes,
            "tags": list(self.tags),
        }


# ---------------------------------------------------------------- clause helpers


def count_ranges(counts: Iterable[int]) -> list[tuple[int, int]]:
    """Compress a set of neighbor counts into sorted contiguous [lo, hi] ranges."""
    ranges: list[tuple[int, int]] = []
    for c in sorted(set(counts)):
        if ranges and c == ranges[-1][1] + 1:
            ranges[-1] = (ranges[-1][0], c)
        else:
            ranges.append((c, c))
    return ranges


def range_clauses(
    from_state: int,
    to_state: int,
    neighbor_state: int,
    counts: Iterable[int],
    probability: float = 1.0,
) -> list[TransitionClause]:
    """One clause per contiguous run of `counts` of `neighbor_state` neighbors."""
    return [
        TransitionClause(
            from_state=from_state,
            to_state=to_state,
            neighbor_state=neighbor_state,
            min_neighbors=lo,
            max_neighbors=hi,
            probability=probability,
        )
        for lo, hi in count_ranges(counts)
    ]


def lifelike_clauses(birth: Iterable[int], survival: Iterable[int]) -> list[TransitionClause]:
    """Clauses equivalent to `LifeLikeSpec(birth, survival)` on states {0, 1}."""
    return [
        *range_clauses(1, 1, 1, survival),  # survivors are claimed first ...
        TransitionClause(from_state=1, to_state=0),  # ... every other live cell dies
        *range_clauses(0, 1, 1, birth),
    ]


def generations_clauses(
    birth: Iterable[int], survival: Iterable[int], num_states: int
) -> list[TransitionClause]:
    """Clauses equivalent to `GenerationsSpec(birth, survival, num_states)`."""
    clauses = [
        *range_clauses(1, 1, 1, survival),
        TransitionClause(from_state=1, to_state=2 % num_states),
    ]
    for s in range(2, num_states):
        clauses.append(TransitionClause(from_state=s, to_state=(s + 1) % num_states))
    clauses.extend(range_clauses(0, 1, 1, birth))
    return clauses


def cyclic_clauses(num_states: int, threshold: int) -> list[TransitionClause]:
    """Cyclic CA: state s advances to s+1 (mod k) if >= threshold neighbors are s+1."""
    return [
        TransitionClause(
            from_state=s,
            to_state=(s + 1) % num_states,
            neighbor_state=(s + 1) % num_states,
            min_neighbors=threshold,
        )
        for s in range(num_states)
    ]


def excitable_clauses(num_states: int, threshold: int) -> list[TransitionClause]:
    """Greenberg–Hastings: rest 0 fires if >= threshold excited (1) neighbors; 1..k-1 cycle back to 0."""
    clauses = [
        TransitionClause(from_state=0, to_state=1, neighbor_state=1, min_neighbors=threshold)
    ]
    for s in range(1, num_states):
        clauses.append(TransitionClause(from_state=s, to_state=(s + 1) % num_states))
    return clauses


def per_neighbor_infection(
    from_state: int,
    to_state: int,
    neighbor_state: int,
    beta: float,
    neighborhood: Neighborhood,
) -> list[TransitionClause]:
    """Independent per-neighbor transmission: P(k infected neighbors) = 1 - (1 - beta)^k."""
    return [
        TransitionClause(
            from_state=from_state,
            to_state=to_state,
            neighbor_state=neighbor_state,
            min_neighbors=k,
            max_neighbors=k,
            probability=round(1.0 - (1.0 - beta) ** k, 6),
        )
        for k in range(1, max_neighbors_for(neighborhood) + 1)
    ]


# ---------------------------------------------------------------------- catalog


def _spec(
    name: str,
    num_states: int,
    transitions: list[TransitionClause],
    state_names: list[str] | None = None,
    neighborhood: Neighborhood = Neighborhood.MOORE,
    boundary: BoundaryCondition = BoundaryCondition.TOROIDAL,
    seed: int | None = None,
) -> CustomRuleSpec:
    kwargs: dict[str, Any] = {
        "name": name,
        "num_states": num_states,
        "transitions": transitions,
        "neighborhood": neighborhood,
        "boundary": boundary,
        "seed": seed,
    }
    if state_names is not None:
        kwargs["state_names"] = state_names
    return CustomRuleSpec(**kwargs)


def _life(rule_id: str, name: str, b: set[int], s: set[int], density: float, **kw: Any) -> CatalogRule:
    nh = kw.pop("neighborhood", Neighborhood.MOORE)
    return CatalogRule(
        rule_id=rule_id,
        family="lifelike",
        spec=_spec(name, 2, lifelike_clauses(b, s), ["DEAD", "ALIVE"], neighborhood=nh),
        init_densities={1: density},
        **kw,
    )


def curated_rules() -> list[CatalogRule]:
    """The curated custom-rule catalog, in a stable order."""
    vn = Neighborhood.VON_NEUMANN
    rules: list[CatalogRule] = [
        # ---- 2-state outer-totalistic, clause form
        _life("c_game_of_life", "Game of Life (B3/S23, clause form)", {3}, {2, 3}, 0.35,
              source="Conway 1970", notes="Cross-check against LifeLikeSpec.", tags=("class_iv",)),
        _life("c_highlife", "HighLife (B36/S23)", {3, 6}, {2, 3}, 0.35,
              source="Bell 1994", notes="Has a replicator.", tags=("class_iv", "non_contiguous")),
        _life("c_day_and_night", "Day & Night (B3678/S34678)", {3, 6, 7, 8}, {3, 4, 6, 7, 8}, 0.5,
              split="test_ood", source="Thompson 1997",
              notes="Symmetric under on/off swap. Held out to test rule generalisation.",
              tags=("class_iv", "non_contiguous")),
        _life("c_seeds", "Seeds (B2/S)", {2}, set(), 0.05,
              source="Silverman", notes="Every live cell dies; explosive.", tags=("class_iii",)),
        _life("c_replicator", "Replicator (B1357/S1357)", {1, 3, 5, 7}, {1, 3, 5, 7}, 0.05,
              source="Fredkin", notes="Every pattern replicates; parity rule.",
              tags=("class_iii", "non_contiguous")),
        _life("c_fredkin_vn", "Fredkin parity, von Neumann (B13/S13)", {1, 3}, {1, 3}, 0.1,
              neighborhood=vn, source="Fredkin",
              notes="XOR of the 4 orthogonal neighbours; linear over GF(2).",
              tags=("class_iii", "linear")),
        _life("c_maze", "Maze (B3/S12345)", {3}, {1, 2, 3, 4, 5}, 0.1,
              source="LifeWiki", notes="Grows into static maze-like walls.", tags=("class_ii",)),
        _life("c_anneal", "Anneal / twisted majority (B4678/S35678)", {4, 6, 7, 8}, {3, 5, 6, 7, 8}, 0.5,
              source="Vichniac 1986", notes="Domain coarsening; long transients.",
              tags=("class_ii", "non_contiguous")),
        _life("c_majority_vote", "Majority vote (B5678/S45678)", {5, 6, 7, 8}, {4, 5, 6, 7, 8}, 0.5,
              source="Vichniac 1986", notes="Freezes quickly into domains.", tags=("class_ii",)),
        _life("c_diamoeba", "Diamoeba (B35678/S5678)", {3, 5, 6, 7, 8}, {5, 6, 7, 8}, 0.45,
              source="Wright 1993", notes="Large diamond-shaped amoebas.",
              tags=("class_ii", "non_contiguous")),
        _life("c_morley", "Morley / Move (B368/S245)", {3, 6, 8}, {2, 4, 5}, 0.35,
              split="test_ood", source="Morley", notes="Many small spaceships.",
              tags=("class_iv", "non_contiguous")),
        _life("c_life_without_death", "Life without Death (B3/S012345678)", {3}, set(range(9)), 0.1,
              source="Griffeath & Moore 1996", notes="Monotone growth, so always reaches a fixed point.",
              tags=("class_ii", "monotone")),
        # ---- multi-state
        CatalogRule(
            rule_id="c_brians_brain", family="generations",
            spec=_spec("Brian's Brain (B2/S/3, clause form)", 3, generations_clauses({2}, set(), 3),
                       ["OFF", "FIRING", "DYING"]),
            init_densities={1: 0.3}, source="Silverman",
            notes="Cross-check against GenerationsSpec.", tags=("class_iii",),
        ),
        CatalogRule(
            rule_id="c_star_wars", family="generations",
            spec=_spec("Star Wars (S345/B2/C4)", 4, generations_clauses({2}, {3, 4, 5}, 4),
                       ["OFF", "FIRING", "DYING_1", "DYING_2"]),
            init_densities={1: 0.3}, split="test_ood", source="Mirek Wojtowicz (MCell)",
            tags=("class_iv",),
        ),
        CatalogRule(
            rule_id="c_wireworld", family="wireworld",
            spec=_spec(
                "WireWorld", 4,
                [
                    TransitionClause(from_state=1, to_state=2),
                    TransitionClause(from_state=2, to_state=3),
                    TransitionClause(from_state=3, to_state=1, neighbor_state=1,
                                     min_neighbors=1, max_neighbors=2),
                ],
                ["EMPTY", "HEAD", "TAIL", "CONDUCTOR"],
            ),
            init_densities={0: 0.40, 1: 0.03, 2: 0.03, 3: 0.54}, source="Silverman 1987",
            notes="Electrons travel along conductor; random wiring gives short periodic orbits.",
            tags=("signal",),
        ),
        CatalogRule(
            rule_id="c_cyclic_14_vn", family="cyclic",
            spec=_spec("Cyclic CA (14 states, vN, threshold 1)", 14, cyclic_clauses(14, 1),
                       neighborhood=vn),
            init_densities={s: 1 / 14 for s in range(14)}, source="Fisch, Gravner & Griffeath 1991",
            notes="Debris, then droplets, then spiral defects that take over the grid.",
            tags=("spirals", "long_transient"),
        ),
        CatalogRule(
            rule_id="c_cyclic_313", family="cyclic",
            spec=_spec("Cyclic CA 313 (3 states, Moore, threshold 3)", 3, cyclic_clauses(3, 3)),
            init_densities={s: 1 / 3 for s in range(3)}, source="Fisch, Gravner & Griffeath 1991",
            notes="Rock-paper-scissors spirals.", tags=("spirals",),
        ),
        CatalogRule(
            rule_id="c_cyclic_8_moore_t2", family="cyclic",
            spec=_spec("Cyclic CA (8 states, Moore, threshold 2)", 8, cyclic_clauses(8, 2)),
            init_densities={s: 1 / 8 for s in range(8)}, split="test_ood",
            source="Fisch, Gravner & Griffeath 1991", tags=("spirals",),
        ),
        CatalogRule(
            rule_id="c_greenberg_hastings_3", family="excitable",
            spec=_spec("Greenberg-Hastings (3 states, vN, threshold 1)", 3, excitable_clauses(3, 1),
                       ["REST", "EXCITED", "REFRACTORY"], neighborhood=vn),
            init_densities={0: 0.8, 1: 0.1, 2: 0.1}, source="Greenberg & Hastings 1978",
            tags=("excitable", "waves"),
        ),
        CatalogRule(
            rule_id="c_excitable_8_moore_t2", family="excitable",
            spec=_spec("Excitable medium (8 states, Moore, threshold 2)", 8, excitable_clauses(8, 2)),
            init_densities={0: 0.7, 1: 0.15, **{s: 0.15 / 6 for s in range(2, 8)}},
            source="Greenberg-Hastings family", notes="Long refractory period, target waves.",
            tags=("excitable", "waves"),
        ),
        # ---- stochastic (seeded, so trajectories are reproducible)
        CatalogRule(
            rule_id="c_sirs_epidemic", family="epidemic",
            spec=_spec(
                "SIRS epidemic (beta=0.25, gamma=0.2, xi=0.05)", 3,
                [
                    *per_neighbor_infection(0, 1, 1, 0.25, Neighborhood.MOORE),
                    TransitionClause(from_state=1, to_state=2, probability=0.2),
                    TransitionClause(from_state=2, to_state=0, probability=0.05),
                ],
                ["SUSCEPTIBLE", "INFECTED", "RECOVERED"], seed=1101,
            ),
            init_densities={0: 0.95, 1: 0.05}, source="Kermack-McKendrick on a lattice",
            notes="Per-neighbour transmission 1-(1-beta)^k, one clause per k.",
            tags=("stochastic", "epidemic"),
        ),
        CatalogRule(
            rule_id="c_sir_epidemic", family="epidemic",
            spec=_spec(
                "SIR epidemic (beta=0.3, gamma=0.15)", 3,
                [
                    *per_neighbor_infection(0, 1, 1, 0.3, Neighborhood.VON_NEUMANN),
                    TransitionClause(from_state=1, to_state=2, probability=0.15),
                ],
                ["SUSCEPTIBLE", "INFECTED", "RECOVERED"], neighborhood=vn, seed=1102,
            ),
            init_densities={0: 0.98, 1: 0.02}, source="Kermack-McKendrick on a lattice",
            notes="No reinfection, so it always ends in an absorbing state (no infected cells).",
            tags=("stochastic", "epidemic", "absorbing"),
        ),
        CatalogRule(
            rule_id="c_contact_process", family="contact",
            spec=_spec(
                "Contact process (lambda=0.3, delta=0.15)", 2,
                [
                    TransitionClause(from_state=1, to_state=0, probability=0.15),
                    *per_neighbor_infection(0, 1, 1, 0.3, Neighborhood.VON_NEUMANN),
                ],
                ["VACANT", "OCCUPIED"], neighborhood=vn, seed=1103,
            ),
            init_densities={1: 0.1}, split="test_ood", source="Harris 1974",
            notes="Discrete-time contact process; the all-vacant state is absorbing.",
            tags=("stochastic", "absorbing"),
        ),
        CatalogRule(
            rule_id="c_noisy_life", family="lifelike_noisy",
            spec=_spec(
                "Noisy Life (B3/S23, spontaneous birth p=0.002)", 2,
                [
                    *lifelike_clauses({3}, {2, 3}),
                    TransitionClause(from_state=0, to_state=1, probability=0.002),
                ],
                ["DEAD", "ALIVE"], seed=1104,
            ),
            init_densities={1: 0.35}, source="GoL with thermal noise",
            notes="Never settles: noise keeps reseeding the grid.", tags=("stochastic", "class_iv"),
        ),
        CatalogRule(
            rule_id="c_noisy_majority", family="voter",
            spec=_spec(
                "Noisy majority vote (p=0.9)", 2,
                [
                    TransitionClause(from_state=0, to_state=1, neighbor_state=1,
                                     min_neighbors=5, probability=0.9),
                    TransitionClause(from_state=1, to_state=0, neighbor_state=0,
                                     min_neighbors=5, probability=0.9),
                ],
                ["BLUE", "RED"], seed=1105,
            ),
            init_densities={1: 0.5}, source="Probabilistic majority / Ising-like voter model",
            tags=("stochastic", "coarsening"),
        ),
        CatalogRule(
            rule_id="c_stochastic_cyclic_4", family="cyclic",
            spec=_spec("Stochastic cyclic CA (4 states, Moore, threshold 1, p=0.5)", 4,
                       [c.model_copy(update={"probability": 0.5}) for c in cyclic_clauses(4, 1)],
                       seed=1106),
            init_densities={s: 0.25 for s in range(4)}, source="Cyclic CA with asynchronous noise",
            tags=("stochastic", "spirals"),
        ),
    ]
    ids = [r.rule_id for r in rules]
    assert len(ids) == len(set(ids)), "duplicate rule_id in curated catalog"
    return rules


__all__ = [
    "CatalogRule",
    "count_ranges",
    "curated_rules",
    "cyclic_clauses",
    "excitable_clauses",
    "generations_clauses",
    "lifelike_clauses",
    "per_neighbor_infection",
    "range_clauses",
]

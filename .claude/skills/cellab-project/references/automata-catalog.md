# The 15 official reference automata

The rule DSL and the NL parser should be able to express these. "Engine today" says how the current `cel_core` would run each one: `lifelike`, `generations`, `langton`, `forest_fire`, or `custom` (ordered first-match clauses on neighbor counts, optionally probabilistic).

## (a) Synchronous cell-state transitions

| # | Automaton | Rule | Engine today |
| --- | --- | --- | --- |
| 1 | Elementary CA (Rule 30) | 1D binary, neighborhood (L,C,R); 100,011,010,001 → 1, else 0 | Not supported. Needs 1D or position-aware neighborhoods (counts are not enough) |
| 2 | Brian's Brain | OFF, FIRING, DYING. FIRING→DYING, DYING→OFF, OFF→FIRING if exactly 2 FIRING neighbors | `generations` (default spec) |
| 3 | Cyclic CA | States 0..K−1; x → (x+1) mod K if ≥ T neighbors are (x+1) mod K | `custom` (one clause per state) |
| 5 | Forest Fire | EMPTY, TREE, FIRE. FIRE→EMPTY; TREE→FIRE if ≥1 FIRE neighbor or with prob q; EMPTY→TREE with prob p | `forest_fire` |
| 9 | Epidemic (SIR) | S→I if ≥2 I neighbors (or prob p per neighbor); I→R after N turns | `custom` for the threshold version; "after N turns" needs extra timer states |
| 11 | Voter model | A/B; adopt the strict neighbor majority, ties unchanged | `custom` (A→B if B count ≥5 in Moore) |
| 12 | Crystal growth | EMPTY→CRYSTAL if count(CRYSTAL) == 1 | `custom` or `lifelike` B1/S012345678 |

## (b) Numeric / toppling grids

| # | Automaton | Rule | Engine today |
| --- | --- | --- | --- |
| 6 | Sandpile | cell ≥ 4 topples: −4, +1 to each of N,S,E,W, until stable | Not supported (needs integer grids, not uint8 with small values) |
| 13 | Heat diffusion | new = mean(cell, N, S, E, W) | Not supported (needs float grids) |

## (c) Agent / movement grids

| # | Automaton | Rule | Engine today |
| --- | --- | --- | --- |
| 4 | Langton's Ant | WHITE: turn right, flip, move; BLACK: turn left, flip, move | `langton` (also multi-color turmites, e.g. "RLR") |
| 7 | Traffic (Nagel–Schreckenberg) | 1D ring, velocity 0..5: accelerate, slow for car ahead, random brake p, move | Not supported |
| 8 | Predator–prey | EMPTY, RABBIT, FOX with movement, energy, reproduction | Not supported |
| 10 | Schelling segregation | An agent is unhappy if < X% of its neighbors match its group; unhappy agents move to EMPTY | Not supported |
| 14 | Falling sand | SAND falls down, then down-left, then down-right; WATER flows sideways | Not supported (needs ordered or directional updates) |
| 15 | Artificial ecosystem | GRASS, RABBIT, FOX with growth, energy and seeking | Not supported |

The best next additions, by coverage gained per effort: **Rule 30** (1D, appears in the plan and the GUI), then **Sandpile** (needs a numeric grid type), then one movement model (**Schelling** is the simplest).

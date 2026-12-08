# CelLab Architecture & Codebase Reference

## 1. System Overview

**CelLab** is a 2D Cellular Automata simulation engine and analytical query suite implemented in Python 3.11+ using NumPy, SciPy, and Pydantic v2.

The core library (`cel_core`) models discrete 2D dynamical systems across three execution paradigms:
1. **Outer-Totalistic Synchronous Grids**: Life-like (`lifelike`, 2 states) and Generations (`generations`, $C \ge 3$ states with refractory decay).
2. **Agent-Overlay Grids**: Langton's Ant (`langton`, multi-color turmites with position and orientation overlays).
3. **Stochastic Cellular Grids**: Drossel–Schwabl Forest Fire (`forest_fire`, probabilistic tree growth $p$ and lightning ignition $q$ with serialized PRNG state).

On top of the transition rules, the engine provides hash-based cycle detection, modular arithmetic fast-forwarding, state persistence (JSON and compressed NPZ), and an analytical oracle (`AutomataOracle`) that computes exact answers to five formal trajectory queries (Q1–Q5).

> **Role of the oracle.** In the full system, Q1–Q5 are answered by trained models (the `cel_ai` package, Lab 11). That is a deliberate choice for an AI course, even where the exact oracle is better. `AutomataOracle` is the ground truth: it labels the training dataset and, for any AI answer, deterministically computes the exact answer shown next to it as a correct/incorrect check.

---

## 2. Repository Layout

```text
CelLab/
├── pyproject.toml             # Package metadata, dependencies, and pytest configuration
├── cel_core/                  # Core simulation and query package
│   ├── __init__.py            # Public package exports
│   ├── types.py               # Layer 1: Domain data structures, enums, and query result types
│   ├── spec.py                # Layer 1: Pydantic v2 rule specifications and validation
│   ├── grid.py                # Layer 2: 2D boundary padding and convolution neighbor counting
│   ├── hashing.py             # Layer 2: Canonical byte serialization and BLAKE2b state keys
│   ├── init_world.py          # Layer 2: Pattern presets, grid stamping, and seeded random grids
│   ├── rules/                 # Layer 3: Pure state transition functions S_t -> S_{t+1}
│   │   ├── __init__.py        #   Rule registry and build_rule() factory
│   │   ├── base.py            #   Abstract BaseRule and PCG64 RNG state serialization helpers
│   │   ├── totalistic.py      #   LifeLikeRule and GenerationsRule implementations
│   │   ├── langton.py         #   LangtonRule implementation
│   │   └── forest_fire.py     #   ForestFireRule implementation
│   ├── engine.py              # Layer 4: CycleTracker and SimulationEngine
│   └── oracle.py              # Layer 4: AutomataOracle (analytical queries Q1–Q5)
├── scripts/                   # Layer 5: Executable CLI workflows
│   ├── demo_lab6.py           # Q1–Q5 demonstration and JSON/NPZ persistence verification
│   └── benchmark.py           # Step throughput, periodic fast-forward, and memory benchmarks
└── tests/                     # Unit and integration tests
    ├── test_spec.py           # Rule specification validation tests
    ├── test_grid.py           # Boundary padding and neighbor counting tests
    ├── test_init_world.py     # Preset placement and random density tests
    ├── test_rules.py          # Transition logic and RNG determinism tests
    ├── test_engine.py         # Cycle detection, history storage, and fast-forward tests
    ├── test_oracle.py         # Q1–Q5 analytical query tests
    └── test_smoke.py          # End-to-end smoke tests
```

---

## 3. End-to-End Execution & Data Flow

```mermaid
flowchart TD
    A["Rule Input (JSON / dict / Spec Model)"] -->|"parse_spec() (spec.py)"| B["Validated Spec (BaseAutomatonSpec)"]
    C["World Setup (init_world.py)"] -->|"place_preset() / random_grid()"| D["Initial WorldState S_0 (types.py)"]
    B -->|"build_rule() (rules/__init__.py)"| E["Transition Rule (BaseRule)"]
    B & D & E --> F["SimulationEngine (engine.py)"]

    subgraph SteppingAndTracking ["Simulation Loop & Cycle Tracking"]
        F -->|"rule.step(S_t)"| G["Successor WorldState S_{t+1}"]
        G -->|"state_key(S_{t+1}, stochastic) (hashing.py)"| H["CycleTracker.observe(key, step)"]
        H -->|"First repeat at step t"| I["Record Transient T = t_first, Period L = t - T"]
        I -->|"Target step N >= T"| J["Modular Jump: T + ((N - T) mod L)"]
    end

    F --> K["AutomataOracle (oracle.py)"]
    K --> Q1["Q1: state_at(N) -> WorldState"]
    K --> Q2["Q2: stability(max_steps) -> QueryResultQ2"]
    K --> Q3["Q3: occurs(pattern, N, full_grid) -> QueryResultQ3"]
    K --> Q4["Q4: count_at(state, N) -> QueryResultQ4"]
    K --> Q5["Q5: cycle(max_steps) -> QueryResultQ5"]
```

### Step-by-Step Lifecycle

1. **Specification Validation (`spec.py`)**: A user or script supplies a rule definition (as a Python `dict`, JSON string, or Pydantic model). `parse_spec()` validates the parameters against the discriminated union `AutomatonSpec` (`kind` $\in$ `{"lifelike", "generations", "langton", "forest_fire"}`).
2. **Initial State Construction (`init_world.py`, `types.py`)**: An initial `WorldState` $S_0$ is constructed via `place_preset()`, `stamp()`, or `random_grid()`. If the rule is stochastic, `make_rng_state(seed)` initializes a serializable `PCG64` state dictionary attached to `WorldState.rng_state`.
3. **Rule Instantiation (`rules/__init__.py`)**: `build_rule(spec)` looks up the concrete `BaseRule` subclass in `RULE_REGISTRY`.
4. **Engine Execution (`engine.py`)**: `SimulationEngine` advances the state via `rule.step(state)`. At each step, `state_key()` computes a canonical byte key passed to `CycleTracker.observe()`. Once a state repeats, the engine locks in the transient $T$ and period $L$, enabling $O(1)$ modular jumps for any target step $N \ge T$.
5. **Analytical Queries (`oracle.py`)**: `AutomataOracle` wraps a `SimulationEngine` to evaluate Q1–Q5 without mutating the engine's state when scanning trajectories.
6. **Persistence (`types.py`, `scripts/demo_lab6.py`)**: Any `(spec, WorldState)` pair can be serialized to JSON or compressed `.npz` and reloaded to resume execution from that exact step—preserving grid values, agent coordinates/orientations, step counter, halted status, and PRNG state.

---

## 4. Recommended Reading Order & Module Specifications

To understand the project without encountering forward references, read the files in the following bottom-up order (1 through 13).

---

### Layer 1: Data Contracts & Rule Validation

#### 1. `cel_core/types.py`
Defines the core data structures and type contracts used across all modules.
* **Enums**:
  * `BoundaryCondition`: `"toroidal"`, `"fixed"`, `"reflective"`.
  * `Neighborhood`: `"moore"` (8 neighbors), `"von_neumann"` (4 orthogonal neighbors).
  * `Direction`: `IntEnum` (`N = 0`, `E = 1`, `S = 2`, `W = 3`) with modulo-4 arithmetic.
* **`Agent`**: Dataclass holding `(y: int, x: int, direction: Direction)` for agent-based rules, with `copy()`, `to_dict()`, and `from_dict()`.
* **`WorldState`**: Complete snapshot of a simulation at a discrete time step:
  * `grid`: 2D `np.ndarray` coerced to `uint8`.
  * `agents`: `list[Agent]` (empty for purely cellular rules).
  * `step`: Absolute discrete time step index (`int`).
  * `rng_state`: Optional dictionary holding NumPy's `PCG64` bit-generator state.
  * `halted`: Boolean flag indicating whether an agent hit a halting boundary.
* **`QueryResultQ1` – `QueryResultQ5`**: Dataclasses encapsulating the outputs of the five analytical queries, plus `RegimeType` (`"fixed_point"`, `"periodic"`, `"no_cycle_within_limit"`, `"stochastic_no_exact_cycle"`).

#### 2. `cel_core/spec.py`
Defines Pydantic v2 schemas for automaton rules with strict domain validation (`extra="forbid"`, `validate_assignment=True`, boolean rejection on integer/float fields).
* **`BaseAutomatonSpec`**: Common fields (`name`, `boundary`, `neighborhood`, `num_states`, `state_names`, `fixed_boundary_state`) and invariant checks (`len(state_names) == num_states`, `0 <= fixed_boundary_state < num_states`).
* **`LifeLikeSpec` (`kind="lifelike"`)**: 2-state rule parameterized by `birth: set[int]` and `survival: set[int]`. Validates that all neighbor counts lie in `[0, max_neighbors]`.
* **`GenerationsSpec` (`kind="generations"`)**: Multi-state rule ($C \ge 3$) parameterized by `birth`, `survival`, and `num_states`. Auto-generates default state names `["OFF", "FIRING", "DYING_1", ...]` when `num_states > 3`.
* **`LangtonSpec` (`kind="langton"`)**: Parameterized by `turn_rules: str` (characters in `{"R", "L", "N", "U"}`), `default_direction: Direction`, and `border_policy` (`"wrap"`, `"halt"`, `"bounce"`). Synchronizes `num_states` with `len(turn_rules)`.
* **`ForestFireSpec` (`kind="forest_fire"`)**: 3-state rule (`EMPTY=0`, `TREE=1`, `FIRE=2`) parameterized by `p_growth` ($p \in [0, 1]$), `p_lightning` ($q \in [0, 1]$), `min_fire_neighbors` ($\in [1, \text{max\_neighbors}]$), and `seed`. Exposes `is_stochastic -> bool` (`True` when $p > 0$ or $q > 0$).
* **`parse_spec(data)`**: Validates a `dict`, JSON `str`, or `BaseAutomatonSpec` instance using `SPEC_ADAPTER: TypeAdapter[AutomatonSpec]`.

---

### Layer 2: Low-Level Primitives

#### 3. `cel_core/grid.py`
Provides 2D boundary padding and convolution-based neighbor counting.
* **Kernels**: `MOORE_KERNEL` ($3 \times 3$ ones with zero center) and `VON_NEUMANN_KERNEL` ($3 \times 3$ orthogonal cross with zero center).
* **`pad(grid, boundary, width=1, fixed_value=0)`**: Maps `BoundaryCondition` to `np.pad` modes:
  * `TOROIDAL` $\to$ `mode="wrap"`
  * `FIXED` $\to$ `mode="constant", constant_values=fixed_value`
  * `REFLECTIVE` $\to$ `mode="symmetric"`
* **`neighbor_count(grid, state, neighborhood, boundary, fixed_value)`**: Pads `grid` by 1 cell, computes the binary mask `(padded == state).astype(np.int32)`, and applies `scipy.signal.convolve2d(mask, kernel, mode="valid")` to return an `(H, W)` array of neighbor counts in `state`.

#### 4. `cel_core/hashing.py`
Computes canonical byte keys for `WorldState` instances to support hash-table cycle detection.
* **`state_payload(state, stochastic)`**: Serializes the dynamics-relevant fields of `state` into a `bytes` buffer:
  1. Struct header `<IIBBI`: `(H, W, grid_encoding, halted, len(agents))`.
  2. Grid buffer: bit-packed via `np.packbits` if all cell values are in `{0, 1}`, otherwise raw `uint8` bytes.
  3. Agent buffer: packed `<qqB` tuples `(y, x, direction)` for each agent.
  4. RNG buffer (included only when `stochastic=True`): canonicalized representation of `state.rng_state`.
  * *Note*: `state.step` is intentionally omitted so identical configurations at different time steps produce identical keys.
* **`state_key(state, stochastic)`**: Returns the raw `state_payload` when $H \times W \le 65,536$ (`RAW_KEY_MAX_CELLS`, guaranteeing zero hash collisions on grids up to $256 \times 256$), or a 16-byte `hashlib.blake2b` digest for larger grids.

#### 5. `cel_core/init_world.py`
Constructs initial grids and `WorldState` snapshots from presets or probability distributions.
* **`PRESETS`**: Registry of named `Preset` objects (`block`, `blinker`, `glider`, `r_pentomino`, `pulsar`, `pentadecathlon`, `single_ant`, `brian_seed`).
* **`stamp(grid, pattern, offset, wrap=False)`**: Returns a copy of `grid` with `pattern` written at top-left `offset = (y, x)`, with optional toroidal wrapping.
* **`place_preset(name, shape, offset=None, wrap=False, background=0, direction=None)`**: Creates a `WorldState` of `shape = (H, W)` with preset `name` placed at `offset` (centered when `offset=None`) and translates preset agent coordinates accordingly.
* **`random_grid(shape, state_densities, seed=None)`**: Samples an i.i.d. `(H, W)` `uint8` grid from `state_densities` (mapping `{state: prob}` or sequence of probabilities). Any unassigned probability mass $1 - \sum p_i$ is automatically assigned to state `0`.

---

### Layer 3: Rule Transition Engine

#### 6. `cel_core/rules/base.py`
Defines the abstract rule interface and deterministic PRNG state management.
* **`make_rng_state(seed)` & `generator_from_state(rng_state)`**: Creates and reconstructs a `np.random.Generator(np.random.PCG64(seed))` from its state dictionary without mutating the input dictionary.
* **`BaseRule`**: Abstract base class parameterized by a validated `BaseAutomatonSpec`.
  * `step(state) -> WorldState`: Pure transition function $S_t \to S_{t+1}$. Never modifies `state` in place. If `state.halted` is `True`, returns a copy of `state` with `step = state.step + 1`; otherwise delegates to `_transition(state)`.

#### 7. `cel_core/rules/totalistic.py`
Implements outer-totalistic 2D cellular automata using boolean lookup tables (`_count_lut`).
* **`LifeLikeRule`**: Counts neighbors in state `1` (`ALIVE`). Transition:
  $$\text{new\_grid} = (\neg \text{alive} \land \text{birth\_lut}[\text{counts}]) \lor (\text{alive} \land \text{survive\_lut}[\text{counts}])$$
* **`GenerationsRule`**: Counts only neighbors in state `1` (`FIRING`). Transition for $C$ states:
  * State `0` (`OFF`) $\to$ `1` (`FIRING`) if `counts` $\in B$.
  * State `1` (`FIRING`) $\to$ `1` if `counts` $\in S$, else $\to$ `2`.
  * Refractory states $k \in \{2, \dots, C-1\} \to (k + 1) \bmod C$.

#### 8. `cel_core/rules/langton.py`
Implements `LangtonRule` for multi-color turmites / Langton's Ant.
* For each `Agent` in `state.agents` (processed sequentially):
  1. Reads current cell color $c = \text{grid}[y, x]$.
  2. Updates agent orientation by $\Delta d \in \{\text{R}: +1, \text{L}: +3, \text{N}: 0, \text{U}: +2\} \pmod 4$ using `spec.turn_rules[c]`.
  3. Increments cell state: $\text{grid}[y, x] \leftarrow (c + 1) \bmod \text{num\_states}$.
  4. Advances agent coordinates by $(\Delta y, \Delta x)$ for the new orientation.
  5. Applies `spec.border_policy` if the new coordinates exit `[0, H) x [0, W)`:
     * `"wrap"`: Coordinates wrap modulo `(H, W)`.
     * `"halt"`: Agent remains on `(y, x)` and `WorldState.halted` is set to `True`.
     * `"bounce"`: Agent remains on `(y, x)` and orientation reverses by $+2 \pmod 4$.

#### 9. `cel_core/rules/forest_fire.py`
Implements `ForestFireRule` (states `EMPTY = 0`, `TREE = 1`, `FIRE = 2`).
* Counts `FIRE` neighbors for every cell via `neighbor_count()`.
* When `spec.is_stochastic` is `True`, restores the `PCG64` generator from `state.rng_state` (or initializes from `spec.seed` if `None`), draws a single `(H, W)` uniform random matrix $U \sim \text{Uniform}(0, 1)$, and captures the updated generator state dictionary.
* Simultaneous cell transitions:
  * `FIRE` $\to$ `EMPTY`.
  * `TREE` $\to$ `FIRE` if `fire_neighbors >= min_fire_neighbors` or ($U < p_{\text{lightning}}$).
  * `EMPTY` $\to$ `TREE` if $U < p_{\text{growth}}$.

#### 10. `cel_core/rules/__init__.py`
Maps specification classes to rule classes in `RULE_REGISTRY` and exposes `build_rule(spec)`.

---

### Layer 4: Simulation Engine & Analytical Oracle

#### 11. `cel_core/engine.py`
Manages trajectory stepping, cycle detection, history retention, and modular fast-forwarding.
* **`CycleTracker`**:
  * Stores `dict[bytes, int]` mapping each observed `state_key` to its first occurrence step.
  * When a key repeats at `step`, sets `transient = first_step` ($T$) and `period = step - first_step` ($L$), clears the dictionary, and marks `has_cycle = True`.
  * If `len(_seen)` reaches `max_tracked_states` (default `100_000`) before a repeat, sets `exhausted = True` and clears the dictionary to bound memory usage.
* **`SimulationEngine`**:
  * Configurable with `store_history: bool = True` and `max_tracked_states: int | None = 100_000`.
  * `step() -> WorldState`: Advances one step and records the state in `CycleTracker` (and `_history` while active if `store_history=True`).
  * `run(n) -> WorldState`: Advances $n$ steps. Steps sequentially until a cycle is detected, then jumps directly to `target = current_step + n` via `_cycle_state(target)`.
  * `state_at(n) -> WorldState`: Returns the state at absolute step $n$ using:
    1. Direct $O(1)$ lookup in `_history` if $n$ is already stored.
    2. Modular cycle jump via `_cycle_state(n)` if `has_cycle` is `True` and $n \ge T$:
       $$\text{phase\_step} = T + ((n - T) \bmod L)$$
       With `store_history=True`, fetches `_history[phase_step - origin]` in $O(1)$. With `store_history=False`, advances $(n - c) \bmod L < L$ steps from the current state $S_c$.
    3. Forward execution via `run(n - current_step)` if $n > \text{current\_step}$.
    4. Clean replay from `_initial` if $n < \text{current\_step}$ and `store_history=False`.

#### 12. `cel_core/oracle.py`
Implements `AutomataOracle`, answering the five project analytical queries over a `SimulationEngine`.
* **`_scan(until_step)`**: Internal generator that replays transitions from `engine.initial_state` with an independent `CycleTracker` up to `until_step`, halting early as soon as a cycle closes (since all subsequent states are guaranteed to repeat previously visited states).
* **Query Implementations**:
  * **Q1 — `state_at(n) -> WorldState`**: Returns the exact `WorldState` at step $n$ via `engine.state_at(n)`.
  * **Q2 — `stability(max_steps) -> QueryResultQ2`**: Scans up to `origin + max_steps` (or cycle closure) for the first step $t$ where `_same_dynamics(S_{t-1}, S_t)` holds (matching `grid`, `agents`, and `halted`). Returns `QueryResultQ2(reached, step)`.
  * **Q3 — `occurs(pattern, n, full_grid=False) -> QueryResultQ3`**: Scans $[ \text{origin}, n ]$ (or until cycle closure) for `pattern` (supporting wildcard entries `-1`).
    * When `full_grid=True`, checks whole-grid equality.
    * When `full_grid=False`, pads the grid if `boundary == TOROIDAL` and uses `numpy.lib.stride_tricks.sliding_window_view` to evaluate all $(H, W)$ sub-grid placements simultaneously in vectorized form. Returns `QueryResultQ3(found, first_step, positions)`.
  * **Q4 — `count_at(state, n) -> QueryResultQ4`**: Retrieves $S_n$ via `engine.state_at(n)` and counts matching cells with `np.count_nonzero(grid == state)`.
  * **Q5 — `cycle(max_steps) -> QueryResultQ5`**: Scans up to `origin + max_steps` and returns `QueryResultQ5(has_cycle, transient_t, period_l, regime)`.

---

### Layer 5: CLI Entry Points & Verification

#### 13. `scripts/demo_lab6.py` & `scripts/benchmark.py`
* **`scripts/demo_lab6.py`**:
  * Runs four scenarios: Conway's Game of Life (`glider + pulsar`), Brian's Brain (`random, seed=11`), Langton's Ant (`single_ant`), and Forest Fire (`seed=42`).
  * Prints Q1–Q5 outputs for each scenario.
  * Executes a split-run persistence check: runs `--split` steps (default `50`), saves the checkpoint to both `.json` and `.npz` in `demo_output/lab6/`, reloads each file into a new `SimulationEngine`, runs `--extra` steps (default `50`), and asserts that the resulting state at step `100` equals an uninterrupted `100`-step run.
  * Run with:
    ```bash
    python scripts/demo_lab6.py
    ```
* **`scripts/benchmark.py`**:
  * Measures raw `rule.step` throughput (steps/sec) across $64 \times 64$, $128 \times 128$, and $256 \times 256$ grids for all four automaton types.
  * Benchmarks modular fast-forwarding to $N = 1,000,000$ on a periodic Pulsar configuration with `store_history=True` and `store_history=False`.
  * Profiles memory consumption via `tracemalloc` over 500 steps at $128 \times 128$ with history enabled vs. disabled.
  * Run with:
    ```bash
    python scripts/benchmark.py
    ```
* **Test Suite (`tests/`)**:
  * Run all unit and smoke tests with:
    ```bash
    pytest
    ```


---

### Layer 6: AI Answers (`cel_ai`, Lab 11)

`cel_ai` holds the trained models that answer Q1–Q5. The package root imports without torch (rule sets, dataset generation); everything model-related needs the optional `[ai]` extra (`pip install -e ".[ai]"`). The plan and the decisions behind it are in `docs/LAB11_AI_PLAN.md`; the results are in `docs/LAB11_REPORT.md`.

#### 14. Rules and data
* **`cel_ai/canonical.py`**: `rule_family(spec)` (`"clause"` for lifelike, generations, forest_fire, custom; `"agent"` for langton; `None` otherwise), `to_clause_spec` (every clause-family kind becomes an equivalent `CustomRuleSpec`), `permute_states`, and `clause_transition_probs` (exact per-cell next-state distribution).
* **`cel_ai/rule_embedding.py`**: the rule vector R. Clause family: a global block plus 16 ordered clause slots (`EMBED_DIM` = 999). Langton: per-colour turn one-hot, border policy and colour count (`LANGTON_DIM` = 68).
* **`cel_ai/rule_catalog.py`, `rule_sampler.py`**: curated rules and a regime-balanced random rule sampler (used for the rule sets and for unlimited on-the-fly training data).
* **`cel_ai/dataset.py`**: oracle-labelled dataset generator (`lab11_v2`: trajectories, Q1–Q5 labels, both families). Generated by `scripts/gen_dataset.py --version v2`.
* **`cel_ai/torch_data.py`**: tensor datasets (`StepPairDataset`, `TrajectoryDataset`, `QueryDataset`, `PatternDataset`, `OnTheFlyStepDataset`, `OnTheFlyTrajectoryDataset`) and the augmentations (D4, toroidal translation, state permutation), each of which commutes with the true dynamics.

#### 15. Models (`cel_ai/models/`)
* **`rule_encoder.py`**: `ClauseRuleEncoder` (MLP over the global block + transformer over clause slots with learned positions) and `LangtonRuleEncoder`.
* **`stepper.py`**: Q1 one-step models. `ClauseStepper` has a fixed count convolution that equals `cel_core.grid.neighbor_count` for every boundary and neighbourhood, then per-cell FiLM blocks with cross-attention to the clause tokens. `LangtonStepper` is a 3×3 CNN with a per-cell 5-way ant head.
* **`dynamics.py`**: `DynamicsNet` for Q2 + Q5 (regime, period class, log T, p_stable, log t_stable) from the warmup S_0:k, with boundary-aware padding; `predict` enforces stable ⇔ fixed point ⇔ L = 1 and t_stable = T + 1.
* **`jump.py`**: `JumpNet`, the direct `(S_0:k, R, N) -> S_N` U-Net (an ablation that shows computational irreducibility).
* **`counts.py`**: `CountsNet` (Q4 proportions from population features + the dynamics embedding) and `CountGate`, combined in `CountsModel`.

#### 16. Inference and API
* **`cel_ai/q1.py`**: `Q1Pipeline`. The dynamics model predicts (T̂, L̂). For deterministic rules the stepper checks the cycle first (`check_cycles`: roll the stepper from S_0 and find the first t with S_t = S_{t−L̂}, same ant for Langton, within min(4096, 4(T̂+L̂)+64) steps; a match sets T = t − L̂, no match rejects the cycle; no hashing, no oracle); only a confirmed cycle reduces N to T + (N − T) mod L̂. Then the stepper is rolled out (argmax; Monte Carlo for stochastic rules), capped at 4096 steps, in chunks of 256 grids per call.
* **`cel_ai/q3.py`**: `rollout_occurs_batch`, which scans the predicted trajectory with `AutomataOracle._match`.
* **`cel_ai/q4.py`**: `predict_counts` returns the Q1-pipeline counts, CountsNet counts and their gated mix. `AIAnswerer` answers with the pipeline counts, which beat the gated mix on every eval split.
* **`cel_ai/q5.py`**: `refine_dynamics` answers Q2/Q5 for `AIAnswerer`. `DynamicsNet` proposes candidate lags (1, top-5 period classes, lcm of the top two); the stepper rollout from S_0 is tested for S_t == S_{t-c}; the first hit gives T exactly and L is reduced to the smallest repeating divisor. Stochastic rules keep the pure `DynamicsNet` answer. Evaluated by `scripts/eval_q25.py`.
* **`cel_ai/predict.py`**: `AIAnswerer.answer(question, spec, initial_state, ...) -> AIAnswer` with the model answer, a fresh oracle answer, a verdict and timings. This is the only entry point the GUI needs (`docs/HANDOFF_GUI_AI.md`).
* **`cel_ai/evaluation.py`**: metric helpers and the Q1/Q2/Q3/Q4/Q5 evaluations shared by the training scripts and `scripts/eval_ai.py`.
* **`cel_ai/utils.py`**: device choice (mps → cuda → cpu), seeding, checkpoints (fp16 storage, git hash, metrics) and `Timer`.

#### 17. Scripts
`scripts/train_stepper.py`, `train_dynamics.py`, `train_jump.py`, `train_counts.py` each write `models/<name>.pt` plus `models/<name>.metrics.json`; `scripts/eval_ai.py` writes `reports/lab11/` (metrics.json, tables.md, plots). The exact commands are in the README.

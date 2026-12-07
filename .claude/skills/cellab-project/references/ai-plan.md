# Planned AI suite for Q1–Q5 (Lab 11)

The deterministic engine (Lab 6) is the **ground-truth oracle and dataset generator**. The PyTorch models are the main inference path, and the oracle checks them live. The goal is to show where a neural shortcut beats step-by-step simulation, which relates to Wolfram's idea of computational irreducibility.

## Conditioned input

Users can define any rule, so a model that sees only `S_0` cannot know the dynamics. Every model therefore takes:

    Input = (S_0:k, R, N)

- `S_0:k`: a short warmup trajectory, k ∈ {1..4}.
- `R ∈ ℝ^d`: the **rule embedding**, built deterministically from the validated Pydantic spec. It encodes the neighborhood, birth/survival bitmasks, state count, boundary type and, for `custom`, the transition clauses.
- `N`: the target step horizon.

## Oracle labeling math (shared by every question)

Run `S_{t+1} = f(S_t)` and record `seen[state_key] = t`. When a key repeats at step `t`, the transient is `T = seen[key]` and the period is `L = t - T`. For any `N ≥ T`, the state at N is the state at step

    T + ((N - T) mod L)

The code uses canonical byte keys, or a BLAKE2b digest for grids larger than 256×256, not SHA-256. See `cel_core/hashing.py`.

## Per question

| Q | Model | Outputs / loss | Oracle label |
| --- | --- | --- | --- |
| Q1: state at N | Conditioned U-Net or FNO surrogate `f_θ(S_0:k, R, Δt)` | Per-cell logits `[C×H×W]`. Trained with jumps Δt ∈ {1,2,4,8,16}, so reaching N takes O(log N) passes | `oracle.state_at(N)` |
| Q2: stability | Two-head ResNet-18 | BCE on `p_stable` (fixed point, L=1); Huber on `log(1+t_stable)`, inverted as `⌊exp(ŷ)−1⌋` | `oracle.stability(max_steps)` |
| Q3: occurrence | Siamese CNN with cross-attention (branch A: `(S_0:k,R)`, branch B: pattern P) | `p_occur`, `t̂_hit` | `oracle.occurs(P, N, full_grid)` |
| Q4: count of X at N | Population MLP/DeepSets (densities, entropy, cluster sizes, R, log N), ensembled with Q1 argmax counts | Poisson or MSE | `oracle.count_at(X, N)` |
| Q5: cycle (T, L) | Multi-task CNN | Regime class (fixed point / periodic / aperiodic, Wolfram I–IV), `log(1+T)`, `log(1+L)` | `oracle.cycle(max_steps)` |

## Dataset shape

Each sample is `(S_0:k, R, N) -> (S_N, stable?, t_stable, found?, t_hit, counts[C], has_cycle, T, L, regime)`. Generate the samples with seeded `random_grid` across many rule specs. Use the `custom` kind to sample rule space broadly. Store the dataset as NPZ, which `.gitignore` already excludes from git.

## What to report at the defense

Per-question accuracy, MAE or F1 against the oracle; inference time against oracle time as N grows; and failure cases (chaotic rules, long transients).

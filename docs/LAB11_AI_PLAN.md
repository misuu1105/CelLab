# Lab 11 AI plan: step-by-step implementation

This is the working plan for the Lab 11 AI part (models for Q1–Q5). When Mihai says **"execute step N"**, do exactly the step with that number below: its scope, files and done criteria, and nothing from later steps. At the end of each step, stop and report back.

Read first: `CLAUDE.md`, `CLAUDE.local.md`, `.claude/skills/cellab-project/references/ai-plan.md` (background; where it disagrees with this file, **this file wins**), `cel_ai/dataset.py`, `cel_ai/rule_embedding.py`.

## Status

| Step | Title | Status |
| --- | --- | --- |
| 0 | Torch setup and shared utilities | done: torch 2.15 (MPS) via `pip install -e ".[ai]"`, `cel_ai/utils.py`, 170 tests green |
| 1 | Universal rule representation (all spec kinds) | done: `cel_ai/canonical.py`, family-aware `rule_embedding` + `langton_embedding` (LANGTON_DIM=68), v1 `rule_embed` bit-identical, 233 tests green |
| 2 | Dataset v2 | done: `lab11_v2` = 524 rules (426 custom + 98 native: 48 forest fire, 11 lifelike, 5 generations, 34 Langton), 34 MiB, 191 s on 12 cores; `late_crop` + `lt_` Langton arrays; v1 untouched and reproducible with `--version v1`; 243 tests green |
| 3 | Torch data layer and augmentations | done: `cel_ai/torch_data.py` (5 datasets, D4/translate/state-perm augs, exact `clause_transition_probs` in `canonical.py`), `scripts/inspect_torch_data.py`; 0/400 mismatches on augmented real v2 pairs, 11–16k items/s stored, 1.3k/s on-the-fly; 270 tests green |
| 4 | Rule encoder + Q1 neural stepper | done: `cel_ai/models/{rule_encoder,stepper}.py`, `scripts/train_stepper.py`; clause stepper (cross-attn, 1.5M params, 13 epochs/52 min MPS) deterministic one-step cell acc on unseen rules val 99.997% / test 99.981% / test_ood 100%, stochastic NLL gap 0.0034/0.0015/0.0007 nats/cell, mean abs prob err 0.0046/0.0019/0.0039; Langton stepper 100% cell/ant/exact on val/test/test_ood; 286 tests green |
| 5 | Q2 + Q5 dynamics model | done: `cel_ai/models/dynamics.py`, `scripts/train_dynamics.py` (on-the-fly oracle-labelled trajectories fixed the epoch-1 overfit); clause test k=4 regime macro-F1 0.921 (deterministic only 0.894; baselines majority 0.377, warmup hash 0.430), period top-1 0.512, log-T MAE 0.576, stable F1 0.937, k=1 F1 0.848; test_ood F1 0.613. Langton: only 19 train rules, stays at the majority baseline (val F1 0.333) |
| 6 | Q1 inference pipeline + direct-jump ablation | done: `cel_ai/q1.py` (N reduction, stepper cycle check before reducing, Monte Carlo for stochastic rules), `cel_ai/models/jump.py`, `scripts/train_jump.py`; numbers vs JumpNet / copy-last in `reports/lab11/` (step 10). The stepper cycle check (lag scan S_t = S_{t−L̂}) lifts clause Q1 exact grid from 0.844 to 0.959 on test (0.778 to 0.891 on test_ood) |
| 7 | Q4 counts model | done: `cel_ai/models/counts.py`, `cel_ai/q4.py`, `scripts/train_counts.py`; clause test MAE cells/state: gated 19.81, CountsNet 89.49, Q1-pipeline counts 18.07, last frame 83.20; Langton test: pipeline 0.00, gated 0.04, CountsNet 34.47. The gate never beat the pipeline counts, so `AIAnswerer` answers Q4 with the pipeline counts |
| 8 | Q3 occurrence model (stretch) + rollout matcher | done (matcher only): `cel_ai/q3.py` reuses `AutomataOracle._match` on the stepper rollout; `OccurrenceNet` stretch skipped (the matcher is exact whenever the rollout is); numbers in `reports/lab11/` |
| 9 | `AIAnswerer` API + GUI hand-off note | done: `cel_ai/predict.py` (`AIAnswerer.answer` -> `AIAnswer` with model answer, oracle answer, verdict, timings), `docs/HANDOFF_GUI_AI.md` for Emanuel; 25 tests in `tests/test_predict.py` |
| 10 | Evaluation report | done: `scripts/eval_ai.py` -> `reports/lab11/` (metrics.json, tables.md, 7 plots, 108.6 min), `docs/LAB11_REPORT.md`; clause test Q1 exact grid 0.959 (JumpNet 0.301, copy-last 0.263), Q3 acc 0.957, Q4 MAE 15.48 cells/state; Langton test Q1/Q3 1.000 |
| 11 | Final docs and cleanup | done: README Lab 11 section, `cel_ai` layer in `docs/ARHITECTURE.md`; `.claude/` edits blocked in this session, so the `ai-plan.md` update is a proposed text for Mihai to apply; full suite green |
| 12 | Q2/Q5 exact-answer refinement (follow-up) | done: `cel_ai/q5.py` (`refine_dynamics`: model-proposed lags 1 + top-5 periods + lcm, checked S_t == S_{t-c} on the stepper rollout, T exact, L reduced to the smallest repeating divisor), used by `AIAnswerer` Q2/Q5; `scripts/eval_q25.py` -> `reports/lab11/q25.{json,md}`; exact-match clause test Q5 0.515 -> 0.950 (k=1), deterministic 0.347 -> 0.933; Q2 0.689 -> 0.946; test_ood Q5 0.455 -> 0.920; Langton val Q5 0.484 -> 0.969; `tests/test_q5.py` + 2 `AIAnswerer` tests; 339 tests green |

Update this table (`todo` → `done`, plus a one-line result) when a step is finished.

## Decisions already made (don't re-open them)

1. **AI answers every question.** The oracle is the ground truth and the check. Every model answer can be compared with the oracle's exact answer.
2. **Q1 = learned one-step stepper, rolled out.** For large N, N is reduced to `T̂ + (N − T̂) mod L̂` using the **Q5 model's** prediction (no hashing on the AI path). A direct-jump model `f(S_0:k, R, N) → S_N` is trained as an **ablation** to show computational irreducibility.
3. **Warmup length k = 4.** Train with random k ∈ {1..4} so a single initial state works in the GUI. Every Q2/Q3/Q5 metric is stratified by "cycle closed inside the warmup (T + L < k)" vs not.
4. **All spec kinds are supported, not only `custom`.**
   - *Clause family*: `lifelike`, `generations`, `forest_fire`, `custom`. These are canonicalised to a `CustomRuleSpec` and share one embedding and one set of models. A Game of Life given as `LifeLikeSpec` gets the same R as the equivalent custom spec.
   - *Agent family*: `langton`. It can't be expressed as count clauses (it moves an agent). It gets its own encoding (colour one-hot + 4 ant-direction channels) and its own R (per-colour turn one-hot + border policy). It also has its own small models trained on its own data.
   - Any future kind must either convert to clauses or be added as a family. Until then, `AIAnswerer` returns "AI not available for kind X" and shows only the oracle answer. It never crashes.
5. **Stochastic specs.** Exact cell-by-cell answers don't make sense without the RNG. For these specs:
   - Q1 is a per-cell probability map. Its metric is a calibration/NLL-style score, plus a comparison of expected and actual counts.
   - The meaningful AI answer is Q4 (expected counts).
   - Q2/Q5 regime is `stochastic_no_exact_cycle`.
   - The verdict says "not comparable cell-by-cell" instead of "incorrect".
6. **Dataset v2** replaces v1 for training. v1 stays on disk. v2 adds Q3 "late" positives, native-kind rules (forest fire, Langton) and the kind/family metadata.
7. **Scope**: three core models (stepper, dynamics, counts) plus the Q1 jump ablation. The Q3 cross-attention model is a **stretch goal**. The Q3 rollout matcher (the stepper's rollout scanned for P) is always built, so Q3 always has an AI answer.
8. **Torch** is an optional extra `[ai]` in `pyproject.toml`. Device order: `mps` → `cuda` → `cpu`.
9. **Checkpoints** go in `models/<name>.pt` (small, <5 MB each). Each stores the state_dict, model config, dataset version, train/val metrics and the git commit hash. **Ask Mihai before committing checkpoints or datasets.**

## Rules for every step

- Use the project venv: `.venv/bin/python`, `.venv/bin/python -m pytest -q`.
- Code goes in `cel_ai/`, `scripts/`, `tests/`, `models/` and `docs/`. **Don't edit `app.py` or `storage.py`.** If GUI support is needed, write it into the hand-off note (step 9).
- Don't change public `cel_core` APIs. If a step truly needs a `cel_core` change, say so explicitly, because Emanuel's code calls it.
- Python ≥3.11 with type hints. NumPy/torch vectorised code, no per-cell Python loops. English for all identifiers and docs.
- Everything is seeded and deterministic: same seed, same data, same split, same metrics (up to GPU nondeterminism, which you must document if it shows up).
- Training scripts follow this shape: `scripts/train_<model>.py --data data/datasets/lab11_v2 --out models/<model>.pt --epochs ... --seed ...`. They print one summary line per epoch and write the final metrics JSON next to the checkpoint (`models/<model>.metrics.json`).
- Each step ends with these four things:
  1. The full test suite passes; report the pass count.
  2. The status table above is updated.
  3. A short report covering what changed, the key numbers, and open issues.
  4. **Stop.** Don't start the next step.
- Don't commit unless Mihai asks.

---

## Step 0: Torch setup and shared utilities

**Goal:** torch is available, and shared helpers exist.

- `pyproject.toml`: add `[project.optional-dependencies] ai = ["torch>=2.3", "matplotlib>=3.8"]`. Install it into `.venv` (`.venv/bin/pip install -e ".[ai]"`).
- `cel_ai/utils.py`:
  - `get_device()`
  - `seed_everything(seed)`
  - `save_checkpoint(path, model, config, metrics, dataset_version)` and `load_checkpoint(path, model_cls)`. The checkpoint includes the git hash from `git rev-parse HEAD`, or `"unknown"`.
  - `Timer` (a context manager for the speed numbers).
- Keep `cel_ai/__init__.py` importable **without** torch (lazy imports), so the core suite still runs on a machine without the extra.
- Tests: `tests/test_ai_utils.py` covers the checkpoint round-trip and seeding. Use `pytest.importorskip("torch")`.

**Done when:** `import torch` works in `.venv`, the device prints, and the suite is green.

## Step 1: Universal rule representation (all spec kinds)

**Goal:** every supported spec maps to a model input R. Clause-family kinds share one canonical form.

- `cel_ai/canonical.py`:
  - `rule_family(spec) -> Literal["clause", "agent"] | None` (`None` = unsupported kind).
  - `to_clause_spec(spec) -> CustomRuleSpec`. It handles lifelike, generations, forest_fire and custom; raises otherwise. Reuse `lifelike_clauses` and `generations_clauses` from `cel_ai/rule_catalog.py`. Forest fire becomes these clauses, in order:
    1. TREE → FIRE if #FIRE ≥ `min_fire_neighbors`
    2. TREE → FIRE with p = `p_lightning`
    3. FIRE → EMPTY
    4. EMPTY → TREE with p = `p_growth`

    Keep boundary, neighborhood, fixed_boundary_state, seed and state names.
  - `permute_states(spec, perm) -> CustomRuleSpec`: relabels states in clauses and `fixed_boundary_state`. It's used for augmentation in step 3.
- `cel_ai/rule_embedding.py`:
  - `rule_embedding(spec)` and `rule_embedding_parts(spec)` accept any clause-family spec and canonicalise internally. The output for an already-custom spec must be unchanged, so the v1 dataset stays valid.
  - Add `langton_embedding(spec) -> np.ndarray` with this layout: per-colour turn one-hot `[C_MAX × 4]` (R, L, N, U), border policy one-hot [3], num_states / C_MAX. Export `LANGTON_DIM`.
- Tests (`tests/test_canonical.py`):
  - Lifelike and generations (Life, HighLife, Seeds, Brian's Brain, and each boundary type): trajectories from `to_clause_spec` are **exactly** equal to the native rule for 50 steps on random grids.
  - Forest fire: the converted rule matches the native one **in distribution**. Mean densities per state over steps 100–300, averaged over 20 seeds, agree within a tolerance you justify in the test docstring.
  - `rule_embedding(LifeLikeSpec())` equals the embedding of the equivalent custom spec.
  - `permute_states`: for a deterministic rule, `step(perm(grid)) == perm(step(grid))` under the permuted spec.
  - Langton embedding shape, and that different turn strings give different vectors.

**Done when:** all of the above pass, and an unsupported kind (a dummy) gives `rule_family(...) is None`.

## Step 2: Dataset v2

**Goal:** regenerate the dataset with the fixes and the new kinds, to `data/datasets/lab11_v2`.

- `cel_ai/dataset.py`, clause family:
  - Add a fourth pattern kind, `late_crop`. Crop a pattern from `history[t_src]` with `t_src ∈ [4, min(n, last)]`, and keep it only if its oracle first hit is ≥ 4, so the warmup doesn't already contain it. Retry up to 10 times; if every retry fails, fall back to `crop` and record it. Mix: crop 0.3, late_crop 0.3, perturbed 0.2, noise 0.2. Update `PATTERN_KINDS`.
  - Store the per-rule `rule_kind` (the original kind string) and `rule_family`.
  - Use `rule_embedding` through canonicalisation (identical for custom rules).
- Native-kind rule set (`scripts/gen_custom_rules.py` or a new `scripts/gen_native_rules.py` writing into the same manifest format):
  - Forest fire: a grid of p_growth ∈ {0.005, 0.01, 0.02, 0.05}, p_lightning ∈ {0, 1e-4, 1e-3}, min_fire_neighbors ∈ {1, 2}, both neighborhoods. Hold out one (p, q) combination per neighborhood for `test_ood`.
  - A handful of native `LifeLikeSpec` / `GenerationsSpec` entries (including the `app.py` defaults), stored as their **native** kind, so the canonical path is exercised end to end.
- Agent family, a new `generate_langton(...)` in `cel_ai/dataset.py`, with its own NPZ keys prefixed `lt_`:
  - Turn strings: all strings over {R, L} of length 2–4, plus a few with N and U. Split by turn string; hold out the longest ones for `test_ood`.
  - Grid 32, toroidal (`border_policy="wrap"`), 1 ant, a random start cell and direction, and an initial colour grid that is mostly 0 with sparse random cells.
  - Store the colour trajectory, the ant trajectory `[m, traj_len, 3]` (y, x, dir) and Q1/Q4 queries (colour grid and ant at N, counts). Q2/Q5 come from the oracle with horizon 4096; expect mostly `no_cycle_within_limit`, which is fine and gets reported. Q3 patterns are colour-only crops/perturbed/noise.
- `scripts/gen_dataset.py`: add `--version v2` and output to `lab11_v2`. Keep `lab11_v1` untouched.
- `meta.json`: per-split stats per family and per kind, plus the found rate for each pattern kind.
- Tests: update `tests/test_dataset.py` (small config, a few rules). Cover:
  - `late_crop` first hits are ≥ 4
  - Langton records are deterministic
  - the stored `rule_embed` for native specs equals the canonical one

**Done when:** v2 is generated (report its size, wall time and the meta summary), v1 is unchanged, and the tests are green. Don't commit the NPZ files.

## Step 3: Torch data layer and augmentations

**Goal:** one module turns the v2 NPZ files into model-ready tensors.

- `cel_ai/torch_data.py`:
  - `one_hot(grid, C_MAX)`. For Langton, `ant_channels(ant, H, W)` gives 4 channels with the direction at the ant cell.
  - Datasets:
    - `StepPairDataset`: `(S_t, R, S_{t+1})` from stored trajectories.
    - `OnTheFlyStepDataset`: samples rules with `cel_ai/rule_sampler.py` plus `random_grid`, steps once with `cel_core`, so data is unlimited. Seeded per worker.
    - `TrajectoryDataset`: `(S_0:k, R) → Q2/Q5 labels`.
    - `QueryDataset`: `(S_0:k, R, N) → S_N, counts`.
    - `PatternDataset`: `(S_0:k, R, N, P) → found, t_hit`.
  - Random k ∈ {1..4}, with missing frames zero-padded plus a frame mask.
  - Augmentations, as composable transforms, applied consistently to grids, patterns, ant (position and direction) and labels:
    - D4 rotations/flips, valid for all clause rules and for Langton if the ant direction is rotated too.
    - Random translation, toroidal boundary only.
    - State permutation, clause family only. It permutes grid values, R (rebuilt from `permute_states`), counts and patterns. It's disabled for stochastic specs only if a test shows a problem.
- Tests (`tests/test_torch_data.py`): every augmentation **commutes with the true dynamics**. Augment S_t, step it with cel_core under the augmented spec, and check it equals the augmented S_{t+1}. Also check shapes, masks and determinism with a fixed seed.

**Done when:** the tests are green and a quick script prints one batch's shapes for each dataset class.

## Step 4: Rule encoder + Q1 neural stepper

**Goal:** a model that predicts `S_{t+1}` from `(S_t, R)` and generalises to **unseen rules**.

- `cel_ai/models/rule_encoder.py`:
  - `ClauseRuleEncoder`: global MLP plus a small transformer over the 16 clause slots (learned position embedding, so first-match order is kept, and the key-padding mask comes from `rule_embedding_parts`). It outputs a rule vector `r` and per-clause tokens.
  - `LangtonRuleEncoder`: an MLP over `langton_embedding`.
- `cel_ai/models/stepper.py`:
  - `ClauseStepper`. A **fixed, non-learned** count conv computes per-state neighbour counts with the spec's neighborhood and boundary. Match `cel_core.grid.neighbor_count` exactly: toroidal → circular pad, fixed → constant pad with `fixed_boundary_state`, reflective → check `cel_core/grid.py` and replicate it. The per-cell features `[one-hot state, counts/max_n]` pass through FiLM-conditioned 1×1 conv layers (conditioned on `r`). An optional cross-attention from cells to the clause tokens is an ablation flag. Output: next-state logits masked to `num_states`.
  - `LangtonStepper`: a small 3×3 CNN over colour + ant channels, FiLM on the Langton R. It outputs next colour logits and next ant-direction-and-position logits as a per-cell 5-way head (no ant, or ant with direction N/E/S/W).
- `scripts/train_stepper.py`:
  - Train mixes stored pairs from v2 train with on-the-fly samples (train rules only; never val/test rules).
  - Cross-entropy loss. Stochastic rules use the sampled next state as the target, which learns the transition probabilities.
  - Early-stop on val one-step accuracy.
- Metrics, on val/test/test_ood, split by family/kind/bucket and deterministic vs stochastic:
  - one-step cell accuracy
  - one-step exact-grid accuracy
  - for stochastic rules, NLL and |predicted − true| transition probability against the clause probabilities
- Tests: the count conv equals `neighbor_count` for every boundary and neighborhood. A tiny model overfits one batch.

**Done when:** checkpoints `models/stepper_clause.pt` and `models/stepper_langton.pt` exist, the metrics JSON is written, and the report gives deterministic-rule one-step accuracy on unseen rules. The aim is ≥ 99.9% cell accuracy; report honestly if it's lower and why.

## Step 5: Q2 + Q5 dynamics model

**Goal:** one model predicts stability (Q2) and the cycle structure (Q5).

- `cel_ai/models/dynamics.py`, `DynamicsNet`:
  - Input: the S_0:k one-hot frames, the frame-difference channels and the frame mask, with padding that matches the boundary.
  - 4–6 residual blocks with FiLM from the shared rule encoder (initialised from step 4's encoder, then fine-tuned), followed by global avg+max pooling.
  - A Langton variant uses the agent-family encoder.
- Heads and losses:
  - `regime` (4 classes, CE)
  - `period` as classes {1, 2, 3, 4, 5, 6, 8, 10, 12, 24, 32, other} (CE, masked when there's no cycle)
  - `log1p(T)` (Huber when the cycle is known; hinge `max(0, log1p(horizon) − ŷ)` for `no_cycle_within_limit`)
  - `p_stable` (BCE)
  - `log1p(t_stable)` (Huber, stable samples only)

  Consistency is enforced at inference: stable ⇔ regime fixed_point ⇔ L = 1, and t_stable = T.
- `scripts/train_dynamics.py`, with class weights or balanced sampling over regimes.
- Metrics:
  - regime macro-F1
  - period top-1
  - T MAE (log and raw), t_stable MAE
  - stable F1

  All are stratified by "cycle inside warmup", family/kind and split. Baselines: majority class, a constant median T, and "hash the k warmup frames" (which only works when the cycle is inside the warmup).

**Done when:** `models/dynamics.pt` exists and the metrics against the baselines are reported.

## Step 6: Q1 inference pipeline + direct-jump ablation

**Goal:** answer Q1 for any N, and measure what one-shot prediction can do.

- `cel_ai/q1.py`, `predict_state(spec, S_0:k, N) -> grid | prob_map`:
  1. Run the dynamics model to get (regime, T̂, L̂).
  2. If the predicted regime has a cycle and N > T̂, set N' = T̂ + (N − T̂) mod L̂.
  3. Roll the stepper N' steps from the last warmup frame. Deterministic rules take the argmax each step; stochastic rules propagate per-cell probabilities under a mean-field/independence approximation (document it).
  4. Cap the rollout at `max_rollout` (default 4096). Beyond the cap, report "unsure" and return the cap state.
- `cel_ai/models/jump.py`, `JumpNet` (the ablation): a U-Net over S_0:k with FiLM(R, log N) predicting S_N directly. Train it with `scripts/train_jump.py` on the v2 `q_state` queries.
- Evaluation (in step 10's script, with a quick version printed here):
  - per-cell and exact-grid accuracy vs N buckets (1, 2–8, 9–64, 65–1024, far), for the pipeline, JumpNet and the copy-last baseline
  - the same split by bucket/regime
  - inference time vs oracle time as N grows

**Done when:** both work on the test split and an accuracy-vs-N table is printed.

## Step 7: Q4 counts model

**Goal:** predict the number of cells of each state at step N.

- `cel_ai/models/counts.py`, `CountsNet`. Input is a DeepSets/MLP over:
  - the per-frame density curve of the warmup
  - per-state entropy and cluster-size statistics (from `scipy.ndimage.label`, computed in the data layer)
  - r from the rule encoder
  - log N
  - the dynamics-model embedding (frozen)

  Output is a softmax over states (masked) × H·W. The loss is KL to the true proportions, plus the MAE in cells reported.
- `predict_counts` returns a learned gate (a small MLP on the same features plus the stepper's predicted regime) mixing the CountsNet answer with the bincount of the step 6 Q1 pipeline output. Stochastic rules should lean on CountsNet.
- Metrics: MAE in cells and relative error, per state and per N bucket. Baselines: counts at the last warmup frame, and the Q1-pipeline counts alone.

**Done when:** `models/counts.pt` exists and the metrics against both baselines are reported.

## Step 8: Q3 occurrence model (stretch) + rollout matcher

**Goal:** answer "does pattern P appear by step N, and when first".

- **Always build** `cel_ai/q3.py`'s `rollout_occurs(spec, S_0:k, P, N)`. It scans the step 6 pipeline's predicted states (warmup frames included) with the same matching semantics as `AutomataOracle._match` (reuse it, don't copy it). It returns found and t_hit, capped like step 6.
- **Stretch**: `cel_ai/models/occurrence.py`, `OccurrenceNet`.
  - The trajectory branch reuses the `DynamicsNet` trunk's spatial feature map.
  - The pattern branch is a 4×4 one-hot conv → token, plus a log N embedding.
  - The pattern token cross-attends over spatial features (multi-head).
  - Heads: `p_found` (BCE) and `log1p(t_hit)` (Huber, found only).
- Metrics: balanced accuracy, AUROC and t_hit MAE **per pattern kind** (crop / late_crop / perturbed / noise), stratified by deterministic vs stochastic, for both approaches.

**Done when:** the rollout matcher is evaluated. If the stretch model was built, it's compared with the matcher; if it was skipped, the report says so.

## Step 9: `AIAnswerer` API + GUI hand-off note

**Goal:** one entry point the GUI calls for any question.

- `cel_ai/predict.py`:
  - `AIAnswerer.load(models_dir="models")` loads the checkpoints lazily.
  - `answer(question: Literal["Q1", "Q2", "Q3", "Q4", "Q5"], spec, initial_state: WorldState, **params) -> AIAnswer`.
  - `AIAnswer` is a dataclass with: `question`, `model_answer`, `oracle_answer` (from `AutomataOracle`, run fresh), `verdict` ("correct" | "incorrect" | "not comparable cell-by-cell" | "AI not available for kind X"), `details` (per-cell accuracy for Q1, count errors, and so on), `model_time_s`, `oracle_time_s`.
- It works for every kind in `app.py`'s `SPEC_MAP` (Life, Brian's Brain, Langton, Forest Fire) and for custom specs. An unsupported kind returns the oracle answer with that verdict.
- `docs/HANDOFF_GUI_AI.md`, for Emanuel: what to call, the signatures, a 10-line example, the fields to display, and how to install `[ai]`. **Don't touch `app.py`.**
- Tests: `tests/test_predict.py` checks every `SPEC_MAP` spec × Q1–Q5 returns a well-formed `AIAnswer` (skipped if the checkpoints are missing) and that the unsupported-kind path works.

**Done when:** the tests are green and the hand-off note exists.

## Step 10: Evaluation report

**Goal:** the numbers and plots for the Lab 11 delivery and the defense.

- `scripts/eval_ai.py` writes `reports/lab11/metrics.json` and the plots in `reports/lab11/*.png`:
  - a per-question metrics table vs baselines, for val/test/test_ood
  - Q1 accuracy vs N (pipeline vs JumpNet vs copy-last)
  - model time vs oracle time vs N
  - a confusion matrix for regime
  - T predicted vs true (scatter, log axes)
  - Q3 per pattern kind
  - breakdowns per family/kind/bucket
  - a failure-case gallery: the 10 worst Q1 rollouts, shown as image strips
- `docs/LAB11_REPORT.md`: method, dataset, models, results, and an honest limits section covering chaotic rules, long transients, Langton, stochastic rules and the computational-irreducibility discussion.

**Done when:** the report and the plots exist and every number in the report comes from `metrics.json`.

## Step 11: Final docs and cleanup

- Update `.claude/skills/cellab-project/references/ai-plan.md` to match what was built, and add a `cel_ai` section to `docs/ARHITECTURE.md`.
- README section: installing `[ai]`, regenerating the dataset, training each model (exact commands), running the eval, and using `AIAnswerer`.
- Full suite green; report the pass count.
- List the files that need Mihai's decision before committing (checkpoints, datasets, reports).
- Remind Mihai to export the chat logs (`cellab-export-chat-logs`).

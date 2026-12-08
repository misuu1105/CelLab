# Lab 11 Report: Trained Models for Q1–Q5

Every result number in this report comes from `reports/lab11/metrics.json` (training times, parameter counts and the fp16 check come from `models/*.metrics.json` and the step logs), which `scripts/eval_ai.py` wrote in 108.6 min at commit `b2e5961` (the `cel_ai` code is still uncommitted). The run used the `lab11_v2` dataset and the eight checkpoints in `models/`. `reports/lab11/tables.md` has the full tables and `reports/lab11/*.png` has the plots. The plan and the design decisions are in `docs/LAB11_AI_PLAN.md`.

## 1. Task and principle

A trained model answers each of the five questions. The exact oracle (`cel_core.AutomataOracle`) labels the training data and checks every model answer:

| Q | Question | Model answer |
| --- | --- | --- |
| Q1 | state after N steps | neural stepper, rolled out after N is reduced with the predicted (T, L) |
| Q2 | when it becomes stable | `DynamicsNet`, refined on the stepper rollout (`cel_ai/q5.py`) |
| Q3 | does a configuration occur | the stepper rollout, scanned with the oracle's pattern matcher |
| Q4 | count of cells of type X after N | counts of the Q1 pipeline's predicted state |
| Q5 | cycle, transient T, period L | `DynamicsNet` (regime, period candidates), refined on the stepper rollout (`cel_ai/q5.py`) |

All models are conditioned on a rule vector R (`cel_ai/rule_embedding.py`) and on a warmup window S_0:k with k = 4. Because of this, the same weights serve every rule of a family, including rules never seen in training.

## 2. Dataset (`lab11_v2`)

- **Rules:** 524 in total. There are 426 custom clause rules (26 curated, 400 sampled with a regime-balanced sampler, seed 2026) and 98 native ones (48 forest fire, 11 lifelike, 5 generations, 34 Langton's ant).
- **Two families.** In the clause family, every lifelike, generations, forest fire and custom rule is converted to an equivalent `CustomRuleSpec`. The agent family is Langton.
- **Splits are by rule**, so no test rule is seen in training. `test_ood` holds rule kinds and regimes that are held out from training.
  - Clause: 341 / 68 / 70 / 11 rules (train / val / test / test_ood), with 5456 / 1088 / 1120 / 176 trajectories and 43648 / 8704 / 8960 / 1408 queries.
  - Langton: 19 / 4 / 3 / 8 rules.
- **Trajectories:** 32×32 grids, a horizon of 1024 steps, and query N from 1 up to 10⁶ ("far" N lies beyond the stored horizon). The oracle labels every trajectory with all of Q1–Q5.
- **Q3 patterns:** crops of the true trajectory, perturbed crops, noise, and `late_crop`. A `late_crop` comes from after the warmup, so it can't be found by looking at the warmup only.
- **On-the-fly data:** the steppers and `DynamicsNet` also train on unlimited trajectories that the rule sampler and the oracle generate during training. This is what fixed the dynamics model's epoch-1 overfit. Augmentations (D4 symmetries, toroidal translation, state permutation) commute with the true dynamics.

## 3. Models

| Checkpoint | Model | Params / notes | Train time (MPS) |
| --- | --- | --- | --- |
| `stepper_clause.pt` | `ClauseStepper`: fixed neighbour-count convolution plus FiLM blocks with cross-attention to the clause tokens | 1.53M | 52 min |
| `stepper_langton.pt` | `LangtonStepper`: 3×3 CNN plus a 5-way ant head | 0.32M | 18 min |
| `dynamics.pt`, `dynamics_langton.pt` | `DynamicsNet`: regime, period class, log T, p_stable, log t_stable | encoders initialised from the steppers | 50 min, 9 min |
| `jump.pt`, `jump_langton.pt` | `JumpNet`: direct `(S_0:k, R, N) → S_N` U-Net, an ablation | | 36 min, 10 min |
| `counts.pt`, `counts_langton.pt` | `CountsNet` + `CountGate` (Q4) | | 42 min, 18 min |

Checkpoints are stored in fp16, each under 5 MB. fp16 storage changed 4 of 3.07M predicted cells relative to fp32.

### Q1 pipeline (`cel_ai/q1.py`)

1. `DynamicsNet` predicts the regime, T̂ and L̂ from the warmup.
2. **Stepper cycle check (deterministic rules).** The stepper is rolled from S_0, and the check looks for the first t with S_t = S_{t−L̂} (plus the same ant position for Langton). The scan budget is min(cap, 4(T̂+L̂)+64) steps. A match confirms the cycle and sets T = t − L̂. If no match is found, the cycle is rejected. The check only compares the model's own predicted states: it doesn't hash them and doesn't call the oracle.
3. If the cycle is confirmed, N is reduced to T + (N − T) mod L̂. The stepper is then rolled out to N (argmax for deterministic rules, Monte Carlo for stochastic ones), capped at 4096 steps and run in chunks of 256 grids per call.

## 4. Results

### Q1: one step, on unseen rules

| split | det cell acc | det exact grid | stoch NLL gap (nats/cell) | stoch mean abs prob err |
| --- | --- | --- | --- | --- |
| val | 0.99997 | 0.9860 | 0.0034 | 0.0046 |
| test | 0.99981 | 0.9780 | 0.0015 | 0.0019 |
| test_ood | 1.00000 | 1.0000 | 0.0007 | 0.0039 |

The Langton stepper is 1.0 on cell, ant and exact grid for all three splits.

### Q1: any N (clause test, 512 queries)

| method | det cell acc | det exact grid | exact grid, N far | stoch NLL | s/query |
| --- | --- | --- | --- | --- | --- |
| **pipeline** | **0.9960** | **0.9589** | **0.8507** | **0.4163** | 1.03 |
| pipeline_no_check | 0.9783 | 0.8438 | 0.6866 | 0.4163 | 0.84 |
| JumpNet | 0.7714 | 0.3014 | 0.2687 | 0.5593 | 0.0008 |
| copy last frame | 0.7002 | 0.2630 | 0.3433 | 2.2496 | 0.0000 |

- **Exact grid by split:** the pipeline gets val 0.9781, test 0.9589 and test_ood 0.8910. Without the cycle check it gets 0.8603, 0.8438 and 0.7782, so the check adds 11–12 points on every split.
- **Where errors are:** on clause test, every N bucket up to 1024 is at least 0.9765 exact, and the losses come from far N. The same holds on test_ood: N ≤ 1024 is 1.0 exact, but far N is 0.5397.
- **By regime (test):**

  | regime | exact grid |
  | --- | --- |
  | fixed point | 0.9826 |
  | periodic | 0.9051 |
  | no cycle within limit | 1.0 |

- **JumpNet** is accurate at N = 1 (0.9643 exact) but drops to 0.14–0.27 exact beyond N = 8. This is the irreducibility ablation: a direct regressor can't skip the steps (see §5).
- **Langton (full grid + ant exact):**

  | split | pipeline | JumpNet | copy last |
  | --- | --- | --- | --- |
  | test | 1.0 | 0.0742 | 0.0547 |
  | test_ood | 1.0 | | |
  | val | 0.8516 | | |

  On val, every far-N query (38) is wrong (§6).

### Q2 + Q5: dynamics (clause, k = 4)

| split | regime macro-F1 | period top-1 | log-T MAE | stable F1 | t_stable MAE |
| --- | --- | --- | --- | --- | --- |
| val | 0.8945 | 0.4957 | 0.5553 | 0.8859 | 19.49 |
| test | 0.9208 | 0.5119 | 0.5763 | 0.9373 | 15.24 |
| test_ood | 0.6133 | 0.0984 | 1.1276 | 0.6980 | 64.44 |

- **Baselines on test:** majority class gets F1 0.3772 and log-T MAE 1.1722. Warmup hashing (the oracle's cycle check limited to S_0:k) gets 0.4302 and 0.7584.
- **Cycle already in the warmup:** for the 192 test trajectories whose cycle closes inside the warmup, F1 is 1.0. For the 928 others it is 0.8971. With a single initial state (k = 1), F1 is 0.8477.
- **Langton dynamics** stays at the majority baseline: val F1 0.3333 and a meaningless T (log MAE 11.96). Test and test_ood contain only no-cycle trajectories, so their 0.99–1.0 F1 says nothing (§6).

#### Q2 + Q5 as answered by `AIAnswerer` (exact match, refined)

The table above scores the `DynamicsNet` heads. The `AIAnswerer` verdict is stricter: Q5 is correct only if regime, T and L all equal the oracle's, and Q2 only if `reached` and the step are equal. With the heads alone that exact accuracy was 0.35–0.46 on deterministic clause test rules (0.0 on test_ood). Q5's L is a period-class guess and T a regression, so both are rarely exact.

`cel_ai/q5.py` (`refine_dynamics`, used by `AIAnswerer` for Q2 and Q5) keeps the model in charge but makes its guess exact when the stepper simulates correctly:

1. The model proposes candidate lags: 1, its 5 most likely period classes, and the lcm of the top two.
2. The stepper is rolled from S_0 up to `max_steps`, and each lag c is tested: S_t == S_{t-c}. The first hit gives T = t − c exactly.
3. L is the smallest divisor of the hitting lag that still repeats, so a guess of 2L or 4L gives L.
4. Q2 for deterministic rules follows from it: stable iff L = 1, at step T + 1.

Only lags the model proposes are compared. A period whose multiples it never suggests is missed, and the answer is then "no cycle". This is the same model-proposed-lag check as Q1's `check_cycles` (no hashing, no oracle). Stochastic rules keep the pure `DynamicsNet` answer.

Exact-match accuracy from `scripts/eval_q25.py` (`reports/lab11/q25.md`), all trajectories / deterministic only:

| family | split | k | Q5 model | Q5 refined | Q2 model | Q2 refined |
| --- | --- | --- | --- | --- | --- | --- |
| clause | test | 1 | 0.515 / 0.347 | **0.950 / 0.933** | 0.689 / 0.644 | **0.946 / 0.989** |
| clause | test | 4 | 0.596 / 0.456 | **0.965 / 0.953** | 0.797 / 0.763 | **0.971 / 0.996** |
| clause | test_ood | 1 | 0.455 / 0.000 | **0.920 / 0.854** | 0.653 / 0.656 | **0.841 / 1.000** |
| clause | test_ood | 4 | 0.455 / 0.000 | **0.778 / 0.594** | 0.653 / 0.656 | **0.841 / 1.000** |
| langton | val | 1 | 0.484 | **0.969** | 1.000 | 1.000 |
| langton | test | 1 | 0.667 | **1.000** | 1.000 | 1.000 |

- On "all", stochastic Q5 is correct whenever the regime is right, and the stochastic regime comes from the rule flag. So the deterministic column is the honest number.
- Remaining Q2 misses on clause are stochastic rules: whether a one-step repeat is seen comes from the stable head.
- test_ood k = 4 is lower than k = 1. Its long periods (16, 32, 96) are out of distribution, and with 4 frames the model ranks other period classes first.
- Cost: about 0.3 s per trajectory (clause) and 1.2–2.3 s (Langton, horizon 4096) in batches of 128, because a trajectory with no cycle is rolled to `max_steps`. A single GUI query with `max_steps=1024` takes a few seconds in the worst case.

### Q3: occurrence (rollout matcher)

| test group | rollout matcher acc | warmup-only acc |
| --- | --- | --- |
| clause, all (512) | 0.957 (AUROC 0.976) | 0.736 |
| clause, deterministic (365) | 1.000 | 0.751 |
| clause, stochastic (147) | 0.850 | 0.701 |
| clause, `late_crop` (80) | 0.838 | 0.000 |
| Langton, all (256) | 1.000 | 0.879 |

The matcher is exact whenever the rollout is. For this reason the `OccurrenceNet` stretch model was skipped: it could only be worse.

### Q4: counts (MAE in cells per state / relative error)

| split | Q1 pipeline (answer) | gated mix | CountsNet | last frame |
| --- | --- | --- | --- | --- |
| clause val | 12.57 / 2.022 | 15.93 / 2.918 | 68.18 / 8.579 | 73.16 / 10.281 |
| clause test | 15.48 / 3.710 | 17.72 / 3.853 | 89.49 / 8.573 | 83.20 / 10.650 |
| clause test_ood | 15.59 / 0.246 | 22.74 / 0.821 | 104.93 / 8.909 | 168.39 / 17.484 |
| Langton test | 0.00 / 0.000 | 0.04 / 0.001 | 37.43 / 0.845 | 32.79 / 0.255 |

The planned gate between the pipeline and `CountsNet` never beat the pipeline counts on any split, so `AIAnswerer` answers Q4 with the pipeline counts. The gated value and the `CountsNet` value remain in the answer details. The clause MAE comes almost entirely from stochastic rules (forest fire), where a single Monte Carlo sample is compared against a single oracle sample.

### Speed: AI vs oracle (median seconds per Q1 answer)

| N | 1 | 10³ | 10⁶ |
| --- | --- | --- | --- |
| clause AI | 0.0090 | 0.0112 | 0.0113 |
| clause oracle | 0.0004 | 0.0004 | 0.0004 |
| Langton AI | 0.0087 | 2.63 | 9.71 (cap) |
| Langton oracle | 0.00005 | 0.0045 | 2.63 |

On clause rules, both the AI and the oracle are flat in N, because both use the cycle reduction. The AI is about 28× slower. On Langton the AI is linear in N until the 4096-step cap, which makes it about 600× slower at N = 10³. Beyond the cap the AI answer is flagged `unsure`.

## 5. Computational irreducibility

The models that respect the step structure of the automaton are the ones that work. The stepper is a learned local rule, and the cycle reduction is the same arithmetic the oracle uses. The model that tries to skip the steps (JumpNet) collapses to near copy-last accuracy for N > 8 (exact grid 0.14–0.27).

The AI therefore can't be faster than the oracle. At best it matches the oracle's complexity class (O(T+L) for the rollout, O(1) for the reduction) with a larger constant. Where no short cycle exists (Langton highways, chaotic clause rules), both must simulate, and the AI pays for a neural network per step. This is the expected outcome for a system that is computationally irreducible, not a failure of training.

## 6. Limits and failure cases

- **Far N without a detected cycle.** When the dynamics model misses the regime, the cycle check has nothing to verify. The rollout then stops at 4096 steps, and any N beyond that is wrong (flagged `unsure`). This is the cause of clause test_ood far-N 0.5397 and of Langton val far-N 0.0: the period-16 Langton cycles in val never appear in the 19 Langton training rules, so the dynamics model predicts "no cycle". A period-agnostic scan of the stepper's own rollout would close this gap; it was not built.
- **Langton dynamics** is at the majority baseline. With only 19 training rules, and periodic Langton trajectories always having T = 0 (the rule is reversible), there is too little signal. Langton Q2/Q5 numbers on test and test_ood are trivially high because those splits have no cycles.
- **Regime macro-F1 is inflated.** The stochastic class is decided by the rule, not learned. The deterministic-only test F1 is 0.894 (step 5), lower than the 0.921 over all classes.
- **test_ood dynamics is weak:** F1 0.613 and period top-1 0.098. Unseen regimes and long periods are out of distribution for the period classifier.
- **Stochastic rules:** Q1 and Q4 use a single Monte Carlo sample. The model reproduces the per-cell distribution almost exactly (NLL gap 0.0015 nats/cell), but a single sample can't match the oracle's single sample cell for cell. The distribution-level metrics (NLL, TV) are the meaningful ones here. The plan's mean-field idea was replaced by Monte Carlo sampling.
- **Long transients and chaotic rules** beyond the 4096 cap are flagged `unsure`, not guessed.
- **Worst Q1 cases** (`reports/lab11/q1_failures.png`):
  - `s_0270_free` at N = 19482 (cell acc 0.32, periodic)
  - `n_spirals_like` at N = 455081 (0.42, complex)
  - `s_0016_lifelike` at N = 48 (0.85)

  The rest of the ten worst are at least 0.99 cell accuracy.
- **Pipeline cost:** the cycle check adds about 0.19 s per query on clause test (1.03 vs 0.84 s/query in batch evaluation).

## 7. Reproduce

The exact commands for generating the dataset, training every model and running the evaluation are in the README section "The Lab 11 AI pipeline".

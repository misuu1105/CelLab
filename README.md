# CelLab

Describe a 2D cellular automaton, simulate it, and ask five questions about it:

- **Q1** the state after N steps
- **Q2** when (if ever) it becomes stable
- **Q3** whether (and when) a pattern appears
- **Q4** how many cells are in state X after N steps
- **Q5** whether it enters a cycle (transient T, period L)

Trained models (`cel_ai`) answer every question. The exact oracle (`cel_core.AutomataOracle`) labels the training data and checks every AI answer, shown next to it with a correct/incorrect verdict.

Team: Acasandrei Mihai (engine, math, ML) and Danila Emanuel (NL parser, Streamlit GUI, integration). UAIC AI course project.

## Install

Python ≥ 3.11.

```bash
python -m venv .venv
.venv/bin/pip install -e .           # engine + oracle + GUI dependencies
.venv/bin/pip install -e ".[ai]"     # + torch and matplotlib for the Lab 11 models
.venv/bin/pip install streamlit       # the GUI (not listed in pyproject.toml)
```

The models run on Apple MPS, CUDA or CPU (chosen in that order; set `CELLAB_DEVICE=cpu` to force one).

## Use

```bash
.venv/bin/streamlit run app.py               # GUI
.venv/bin/python scripts/demo_lab6.py        # Q1–Q5 oracle demo + save/load round-trip
.venv/bin/python -m pytest -q                # tests
```

From Python:

```python
from cel_core.spec import LifeLikeSpec
from cel_core.init_world import random_grid
from cel_core.types import WorldState
from cel_ai.predict import AIAnswerer

ai = AIAnswerer.load("models")
state = WorldState(grid=random_grid((32, 32), {1: 0.3}, seed=1))
ans = ai.answer("Q5", LifeLikeSpec(), state, max_steps=1024)
print(ans.model_answer, ans.oracle_answer, ans.verdict, ans.model_time_s, ans.oracle_time_s)
```

See `docs/HANDOFF_GUI_AI.md` for every question's parameters and the fields to display.

## The Lab 11 AI pipeline

The design and step-by-step plan are in `docs/LAB11_AI_PLAN.md`; the results are in `docs/LAB11_REPORT.md`; the code map is in `docs/ARHITECTURE.md` (Layer 6).

### 1. Rule sets and dataset

```bash
.venv/bin/python scripts/gen_custom_rules.py         # data/rules/custom (426 rules, seed 2026)
.venv/bin/python scripts/gen_native_rules.py         # data/rules/native (forest fire, lifelike, generations, Langton)
.venv/bin/python scripts/gen_dataset.py --version v2 # data/datasets/lab11_v2 (~3 min on 12 cores)
```

### 2. Train the models (Apple M-series, MPS; times are what this Mac took)

```bash
# Q1 one-step steppers (~52 min and ~18 min)
.venv/bin/python scripts/train_stepper.py --family clause --cross-attn --out models/stepper_clause.pt --epochs 13 --patience 4 --time-budget 60 --seed 0
.venv/bin/python scripts/train_stepper.py --family agent --out models/stepper_langton.pt --epochs 60 --batch-size 64 --patience 15 --time-budget 45 --seed 0

# Q2 + Q5 dynamics (~50 min and ~15 min); encoders start from the steppers
.venv/bin/python scripts/train_dynamics.py --family clause --epochs 40 --patience 15 --time-budget 50 --seed 0
.venv/bin/python scripts/train_dynamics.py --family agent --epochs 60 --patience 15 --time-budget 15 --seed 0

# Q1 direct-jump ablation
.venv/bin/python scripts/train_jump.py --family clause --epochs 30 --patience 8 --time-budget 35 --seed 0
.venv/bin/python scripts/train_jump.py --family agent --epochs 40 --patience 10 --time-budget 10 --seed 0

# Q4 counts (needs the steppers and dynamics models)
.venv/bin/python scripts/train_counts.py --family clause --epochs 25 --patience 6 --time-budget 25 --seed 0
.venv/bin/python scripts/train_counts.py --family agent --epochs 40 --patience 10 --time-budget 10 --seed 0
```

Each script writes `models/<name>.pt` (fp16, under 5 MB) and `models/<name>.metrics.json`, and prints one line per epoch.

### 3. Evaluate

```bash
.venv/bin/python scripts/eval_ai.py --data data/datasets/lab11_v2 --models models --out reports/lab11
```

This writes `reports/lab11/metrics.json`, `reports/lab11/tables.md` and the plots (accuracy vs N, AI vs oracle time, regime confusion, T scatter, Q3 by pattern kind, stepper breakdown, failure gallery).

## Layout

- `cel_core/`: specs, rules, engine (cycle detection + fast-forward), oracle (Q1–Q5).
- `cel_ai/`: rule embeddings, dataset, torch data, models, inference (`q1.py`, `q3.py`, `q4.py`, `q5.py`, `predict.py`), evaluation.
- `app.py`: Streamlit GUI. `storage.py`: JSON/NPZ save and load.
- `scripts/`: demos, dataset generation, training and evaluation.
- `tests/`: the test suite (`.venv/bin/python -m pytest -q`).
- `docs/`: architecture reference, Lab 11 plan and report, GUI hand-off note.

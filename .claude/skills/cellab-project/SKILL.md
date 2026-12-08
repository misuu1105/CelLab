---
name: cellab-project
description: Course requirements, hard constraints, deliverable schedule (L3, L6, L11, L13, L14), team split and the planned Q1–Q5 AI models for CelLab, the AI-course cellular automata project. Use it when planning or scoping work, deciding what a lab deliverable needs, checking whether a design meets the course rules (all 5 queries, saved agent chats, validated specs even when an LLM parses the text), picking automata to support, or designing the Lab 11 dataset/NN experiments and the Lab 13 natural-language rule parser.
---

# CelLab project guide

CelLab turns natural-language descriptions of cellular automata into executable rules, simulates them, and answers five analytical questions (Q1–Q5). PyTorch models answer all five questions (from Lab 11 on). This is deliberate for an AI course, even where exact computation is better. A deterministic NumPy engine is the ground-truth oracle: it produces the training data and, for any AI answer, deterministically computes the exact answer shown alongside it as a correct/incorrect check, so the professor can verify the model. See `references/ai-plan.md` → "Design stance".

- **Team:** Acasandrei Mihai (engine, math, AI/ML models) and Danila Emanuel (NLP parser, Streamlit GUI, integration).
- **Stack:** Python 3.11+, NumPy and SciPy, Pydantic v2, Streamlit, and later PyTorch, scikit-learn, Lark or spaCy, and optionally an LLM for NL parsing.

For how the code works today, use the `cellab-codebase` skill. To add a new automaton type, use `cellab-add-automaton`.

## Hard constraints (check every design against these)

1. **LLM/agent calls are allowed at runtime.** The professor approved this, overriding the original course text ("The final system must not include any calls to online or offline agents"). The NL parser may use an LLM (local or API-based), regex, a Lark grammar, spaCy, or a local classifier. Its output must always be validated as a Pydantic spec before simulation. API keys come from the environment and are never committed.
2. **All five questions must work** for every supported automaton:
   - Q1: state after N steps.
   - Q2: when the system becomes stable.
   - Q3: whether a configuration (sub-pattern or full grid) ever occurs.
   - Q4: how many cells are in state X after N steps.
   - Q5: whether there is a cycle, with transient T and period L.
3. **Saved agent chats are a graded deliverable.** At the end of a work session, remind the user to export the chats. The `cellab-export-chat-logs` skill does this for Claude Code sessions.
4. **Code, identifiers and docs are in English.** Some existing UI strings and comments in `app.py` are in Romanian. Leave them unless the user asks you to translate them, and write new code in English.
5. **Aim for top marks.** Cover complex automata (Rule 30, Langton's Ant, an ecosystem), make the NN experiment strong, and benchmark AI against the oracle. The best project can win the Amazon Iasi Learn&Earn award.

## Deliverables

| Lab | Deliverable | Must contain |
| --- | --- | --- |
| L3 | D1: proposal | Team, stack, architecture, Q1–Q5 formulation, work split |
| L6 | D2: engine | World state, rules, parameters and storage/recovery, tested on 2–3+ automata. Streamlit GUI, O(1) cycle fast-forward oracle |
| L11 | D3: dataset + NN/RL | Labeled dataset `(S_0:k, R, N) -> Q1..Q5 labels`, trained models, AI vs. oracle accuracy and speed in the GUI |
| L13 | D4: NL parser | Free-form or semi-structured text → validated Pydantic spec → runnable simulation and rule embedding R |
| L14 | Final defense | Presentation, source, saved agent chats, training Q&A sets, install and usage docs |

### Work split

| Lab | Mihai | Emanuel |
| --- | --- | --- |
| L6 | Grid transitions, hashing, cycle detection, modular N-step lookup, Q1–Q5 labeler | Streamlit viewer, playback, parameter toggles, JSON/NPZ save and restore |
| L11 | Dataset generator; PyTorch models for Q1–Q5 | Inference in the UI; AI vs. oracle comparison, error heatmaps, telemetry |
| L13 | Spec → NumPy kernel and rule-embedding vector R | NL parser (LLM and/or grammar), validation errors, NL entry UI |
| L14 | Benchmarks, computational-irreducibility analysis | Live demo, chat logs, Q&A |

## Reference material (read only when needed)

- `references/ai-plan.md`: the planned rule-conditioned model for each question (U-Net, ResNet-18, Siamese CNN, MLP/DeepSets, attractor classifier), the input tuple `(S_0:k, R, N)` and the oracle labeling math. Read it for any Lab 11 work.
- `references/automata-catalog.md`: the 15 official reference automata with their rules, grouped by engine paradigm. Read it when choosing automata, designing the rule DSL or NL grammar, or writing test cases.

## Gotchas

- **Stochastic rules rarely cycle exactly.** Forest Fire, probabilistic SIR and random movement only repeat when the PRNG state is part of the hash. The engine hashes the PCG64 state for stochastic specs, so Q2 and Q5 usually report `stochastic_no_exact_cycle`. Always take a seed so runs can be reproduced.
- **Not every automaton is a synchronous lookup table.** Some are numeric or toppling (Sandpile, Heat), and some are agent or movement based (Ant, Traffic, Schelling, Falling Sand, Predator-Prey). Check which paradigm an automaton needs before promising support for it.
- **`uint8` grids.** `WorldState.grid` is converted to `uint8`. Numeric automata such as Heat Diffusion, or Sandpile with large piles, need a design change. They do not fit the current state type.

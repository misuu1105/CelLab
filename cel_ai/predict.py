"""One entry point for the AI answers to Q1–Q5, with the oracle's exact answer next to them.

    from cel_ai.predict import AIAnswerer
    ai = AIAnswerer.load("models")
    ans = ai.answer("Q5", spec, initial_state, max_steps=1024)
    ans.model_answer, ans.oracle_answer, ans.verdict, ans.details

Every call runs the trained model (primary answer) and a fresh
`AutomataOracle` on the same spec and initial state (the check), and returns
both with a verdict:

- ``"correct"`` / ``"incorrect"``: deterministic comparison with the oracle
- ``"not comparable cell-by-cell"``: stochastic rules, where the oracle's
  answer is one random realisation; `details` has the probabilistic scores
- ``"AI not available for kind X"`` (or a reason): no model covers this spec;
  `model_answer` is None and only the oracle answers. It never raises for an
  unsupported spec.

Warmup: the models take S_0:k. By default ``warmup_k=1``, i.e. only the
given initial state, so the AI path never simulates. ``warmup_k`` up to 4
builds S_1..S_{k-1} with the rule (more context, better Q2/Q5); the steps
reported are absolute, counted from ``initial_state.step``.

Model answers use the same result types as the oracle (`QueryResultQ1`..`Q5`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from cel_ai.canonical import rule_family, to_clause_spec
from cel_core.engine import SimulationEngine
from cel_core.oracle import AutomataOracle
from cel_core.rules import build_rule
from cel_core.spec import BaseAutomatonSpec, LangtonSpec
from cel_core.types import (
    Agent,
    Direction,
    QueryResultQ1,
    QueryResultQ2,
    QueryResultQ3,
    QueryResultQ4,
    QueryResultQ5,
    WorldState,
)

Question = Literal["Q1", "Q2", "Q3", "Q4", "Q5"]
QUESTIONS: tuple[str, ...] = ("Q1", "Q2", "Q3", "Q4", "Q5")
DEFAULT_MAX_STEPS = 1024
NOT_COMPARABLE = "not comparable cell-by-cell"


@dataclass
class AIAnswer:
    question: str
    model_answer: Any
    oracle_answer: Any
    verdict: str
    details: dict[str, Any] = field(default_factory=dict)
    model_time_s: float = 0.0
    oracle_time_s: float = 0.0


class AIAnswerer:
    """Loads the Lab 11 checkpoints lazily and answers Q1–Q5; see the module docstring."""

    def __init__(self, models_dir: str | Path = "models", device: str | None = None, warmup_k: int = 1) -> None:
        if not 1 <= warmup_k <= 4:
            raise ValueError("warmup_k must be in 1..4")
        self.models_dir = Path(models_dir)
        self.device_name = device
        self.warmup_k = warmup_k
        self._pipes: dict[str, Any] = {}
        self._counts: dict[str, Any] = {}

    @classmethod
    def load(cls, models_dir: str | Path = "models", device: str | None = None, warmup_k: int = 1) -> AIAnswerer:
        return cls(models_dir, device, warmup_k)

    # ------------------------------------------------------------------ lazy models

    def _device(self) -> Any:
        from cel_ai.utils import get_device

        return get_device(self.device_name)

    def pipeline(self, family: str) -> Any:
        if family not in self._pipes:
            from cel_ai.q1 import Q1Pipeline

            self._pipes[family] = Q1Pipeline.load(self.models_dir, family=family, device=self._device())
        return self._pipes[family]

    def counts_model(self, family: str) -> Any:
        if family not in self._counts:
            from cel_ai.models.counts import CountsModel
            from cel_ai.utils import load_checkpoint

            name = "counts.pt" if family == "clause" else "counts_langton.pt"
            self._counts[family], _ = load_checkpoint(self.models_dir / name, CountsModel, device=self._device())
        return self._counts[family]

    # ------------------------------------------------------------------ availability

    def unavailable_reason(self, spec: BaseAutomatonSpec, state: WorldState, question: str) -> str | None:
        """None if the AI can answer, else the verdict text explaining why not."""
        fam = rule_family(spec)
        kind = getattr(spec, "kind", type(spec).__name__)
        if fam is None:
            return f"AI not available for kind {kind}"
        try:
            from cel_ai.rule_embedding import langton_embedding, rule_embedding

            if fam == "clause":
                rule_embedding(spec)
            else:
                langton_embedding(spec)  # type: ignore[arg-type]
        except (ValueError, TypeError) as e:
            return f"AI not available for kind {kind}: {e}"
        except ImportError:
            return "AI not available: torch is not installed (pip install -e '.[ai]')"
        if fam == "agent" and len(state.agents) != 1:
            return f"AI not available for kind {kind} with {len(state.agents)} ants (models cover exactly one ant)"
        needed = ["stepper_clause.pt", "dynamics.pt"] if fam == "clause" else ["stepper_langton.pt", "dynamics_langton.pt"]
        if question == "Q4":
            needed.append("counts.pt" if fam == "clause" else "counts_langton.pt")
        missing = [n for n in needed if not (self.models_dir / n).exists()]
        if missing:
            return f"AI not available: missing checkpoints {', '.join(missing)} in {self.models_dir}"
        return None

    # ------------------------------------------------------------------ batch building

    def _warmup(self, spec: BaseAutomatonSpec, state: WorldState) -> list[WorldState]:
        frames = [state]
        if self.warmup_k > 1:
            rule = build_rule(spec)
            for _ in range(self.warmup_k - 1):
                frames.append(rule.step(frames[-1]))
        return frames

    def make_batch(self, spec: BaseAutomatonSpec, frames: list[WorldState], n: int = 1, pattern: np.ndarray | None = None) -> dict[str, Any]:
        """A one-item model batch (same keys as the torch datasets)."""
        import torch

        from cel_ai.rule_embedding import _BOUNDARIES, _NEIGHBORHOODS, langton_embedding, rule_embedding
        from cel_ai.torch_data import K_WARMUP, NO_ANT

        fam = rule_family(spec)
        k = len(frames)
        h, w = frames[0].grid.shape
        fr = np.zeros((1, K_WARMUP, h, w), np.uint8)
        for i, f in enumerate(frames):
            fr[0, i] = f.grid
        b: dict[str, Any] = {
            "frames": torch.from_numpy(fr),
            "frame_mask": (torch.arange(K_WARMUP) < k)[None],
            "k": torch.tensor([k]),
            "n": torch.tensor([int(n)]),
            "num_states": torch.tensor([spec.num_states]),
            "stochastic": torch.tensor([bool(spec.is_stochastic)]),
            "rule_idx": torch.tensor([-1]),
        }
        if fam == "clause":
            c = to_clause_spec(spec)
            b |= {
                "rule": torch.from_numpy(rule_embedding(spec))[None],
                "boundary": torch.tensor([_BOUNDARIES.index(c.boundary)]),
                "neighborhood": torch.tensor([_NEIGHBORHOODS.index(c.neighborhood)]),
                "fixed_state": torch.tensor([c.fixed_boundary_state]),
            }
        else:
            ants = np.zeros((1, K_WARMUP, 3), np.int64)
            ants[0, :, 2] = NO_ANT
            for i, f in enumerate(frames):
                a = f.agents[0]
                ants[0, i] = (a.y, a.x, int(a.direction))
            b |= {"rule": torch.from_numpy(langton_embedding(spec))[None], "ants": torch.from_numpy(ants)}
        if pattern is not None:
            b["pattern"] = torch.from_numpy(np.asarray(pattern).astype(np.uint8))[None]
        return b

    # ------------------------------------------------------------------ answer

    def answer(
        self,
        question: Question,
        spec: BaseAutomatonSpec,
        initial_state: WorldState,
        *,
        n: int | None = None,
        max_steps: int = DEFAULT_MAX_STEPS,
        pattern: np.ndarray | None = None,
        state_value: int | None = None,
    ) -> AIAnswer:
        """Answer one question. Q1/Q3/Q4 need `n`; Q3 needs `pattern`; Q4 needs `state_value`.

        `n` is absolute (as in `AutomataOracle`); `max_steps` bounds Q2/Q5.
        """
        if question not in QUESTIONS:
            raise ValueError(f"question must be one of {QUESTIONS}, got {question!r}")
        origin = initial_state.step
        if question in ("Q1", "Q3", "Q4"):
            if n is None or n < origin:
                raise ValueError(f"{question} needs an absolute step n >= {origin}")
        if question == "Q3" and pattern is None:
            raise ValueError("Q3 needs a pattern")
        if question == "Q4" and state_value is None:
            raise ValueError("Q4 needs state_value")

        t0 = time.perf_counter()
        oracle = AutomataOracle(SimulationEngine(spec, initial_state, store_history=False))
        if question == "Q1":
            oracle_answer: Any = QueryResultQ1(int(n), oracle.state_at(int(n)))  # type: ignore[arg-type]
        elif question == "Q2":
            oracle_answer = oracle.stability(max_steps)
        elif question == "Q3":
            oracle_answer = oracle.occurs(np.asarray(pattern), int(n))  # type: ignore[arg-type]
        elif question == "Q4":
            oracle_answer = oracle.count_at(int(state_value), int(n))  # type: ignore[arg-type]
        else:
            oracle_answer = oracle.cycle(max_steps)
        oracle_s = time.perf_counter() - t0

        reason = self.unavailable_reason(spec, initial_state, question)
        if reason is not None:
            return AIAnswer(question, None, oracle_answer, reason, {}, 0.0, oracle_s)

        t0 = time.perf_counter()
        frames = self._warmup(spec, initial_state)
        rel_n = (int(n) - origin) if n is not None else 1
        model_answer, details = getattr(self, f"_{question.lower()}")(spec, frames, rel_n, origin, max_steps, pattern, state_value)
        model_s = time.perf_counter() - t0
        verdict, vdetails = self._verdict(question, spec, model_answer, oracle_answer, details)
        details |= vdetails
        details["warmup_k"] = len(frames)
        return AIAnswer(question, model_answer, oracle_answer, verdict, details, model_s, oracle_s)

    # ------------------------------------------------------------------ per question

    def _q1(self, spec, frames, rel_n, origin, max_steps, pattern, state_value):  # noqa: ANN001, ANN202
        fam = rule_family(spec)
        pipe = self.pipeline(fam)  # type: ignore[arg-type]
        res = pipe.predict_batch(self.make_batch(spec, frames, rel_n))
        grid = res.state[0].cpu().numpy().astype(np.uint8)
        agents = []
        if res.ant is not None:
            y, x, d = (int(v) for v in res.ant[0].cpu().tolist())
            agents = [Agent(y=y, x=x, direction=Direction(d))]
        st = WorldState(grid=grid, agents=agents, step=origin + rel_n)
        probs = res.probs[0, : spec.num_states].cpu().numpy()
        details = {
            "probabilities": probs if spec.is_stochastic else None,
            "reduced_n": origin + int(res.n_eff[0]),
            "rollout_steps": int(res.steps[0]),
            "unsure": bool(res.unsure[0]),
            "predicted_T": int(res.T[0]),
            "predicted_L": int(res.L[0]),
        }
        return QueryResultQ1(origin + rel_n, st), details

    def _dyn(self, spec, frames, max_steps):  # noqa: ANN001, ANN202
        """DynamicsNet answer, refined on the stepper rollout (`cel_ai.q5.refine_dynamics`)."""
        from cel_ai.q5 import refine_dynamics

        pipe = self.pipeline(rule_family(spec))  # type: ignore[arg-type]
        return refine_dynamics(pipe, self.make_batch(spec, frames), int(max_steps))

    def _q2(self, spec, frames, rel_n, origin, max_steps, pattern, state_value):  # noqa: ANN001, ANN202
        from cel_ai.dataset import REGIMES

        a = self._dyn(spec, frames, max_steps)
        reached = bool(a.stable[0]) and 0 <= int(a.t_stable[0]) <= max_steps
        step = origin + int(a.t_stable[0]) if reached else None
        return QueryResultQ2(reached, step), {
            "p_stable": float(a.p_stable[0]),
            "predicted_regime": REGIMES[int(a.regime[0])],
            "model_regime": REGIMES[int(a.model_regime[0])],
            "cycle_verified": bool(a.verified[0]),
        }

    def _q5(self, spec, frames, rel_n, origin, max_steps, pattern, state_value):  # noqa: ANN001, ANN202
        from cel_ai.dataset import REGIMES

        a = self._dyn(spec, frames, max_steps)
        regime = REGIMES[int(a.regime[0])]
        T, L = int(a.T[0]), int(a.L[0])
        has = bool(a.has_cycle[0])
        if has and T + L > max_steps:  # the cycle would close after the search limit
            has, regime = False, "no_cycle_within_limit"
        probs = {r: float(v) for r, v in zip(REGIMES, a.regime_probs[0].tolist())}
        details = {
            "regime_probs": probs,
            "cycle_verified": bool(a.verified[0]),
            "model_T": int(a.model_T[0]),
            "model_L": int(a.model_L[0]),
            "model_regime": REGIMES[int(a.model_regime[0])],
        }
        if has:
            return QueryResultQ5(True, origin + T, L, regime), details  # type: ignore[arg-type]
        return QueryResultQ5(False, None, None, regime), details  # type: ignore[arg-type]

    def _q3(self, spec, frames, rel_n, origin, max_steps, pattern, state_value):  # noqa: ANN001, ANN202
        from cel_ai.q3 import rollout_occurs_batch

        fam = rule_family(spec)
        pipe = self.pipeline(fam)  # type: ignore[arg-type]
        res = rollout_occurs_batch(pipe, self.make_batch(spec, frames, rel_n, pattern=pattern))
        found, t = bool(res["found"][0]), int(res["t_hit"][0])
        positions: list[tuple[int, int]] = []
        if found:
            q1 = pipe.predict_batch(self.make_batch(spec, frames, t))
            wrap = spec.boundary.value == "toroidal" if hasattr(spec.boundary, "value") else spec.boundary == "toroidal"
            positions = AutomataOracle._match(q1.state[0].cpu().numpy(), np.asarray(pattern).astype(np.int16), False, bool(wrap))
        return QueryResultQ3(found, origin + t if found else None, positions), {
            "p_found": float(res["p_found"][0]),
            "unsure": bool(res["unsure"][0]),
        }

    def _q4(self, spec, frames, rel_n, origin, max_steps, pattern, state_value):  # noqa: ANN001, ANN202
        from cel_ai.q4 import predict_counts

        fam = rule_family(spec)
        pipe = self.pipeline(fam)  # type: ignore[arg-type]
        res = predict_counts(self.counts_model(fam), pipe, self.make_batch(spec, frames, rel_n))
        sv = int(state_value)
        ok = 0 <= sv < res.counts.shape[1]
        # Primary answer: the Q1 pipeline's expected count. On every split of the
        # Lab 11 eval it beat the gated CountsNet mix (docs/LAB11_REPORT.md, Q4),
        # so the gated and CountsNet values are reported alongside, not used.
        expected = float(res.counts_pipeline[0, sv]) if ok else 0.0
        return QueryResultQ4(origin + rel_n, sv, int(round(expected))), {
            "expected_count": expected,
            "source": "q1_pipeline",
            "gated_count": float(res.counts[0, sv]) if ok else 0.0,
            "counts_net": float(res.counts_net[0, sv]) if ok else 0.0,
            "gate": float(res.gate[0]),
        }

    # ------------------------------------------------------------------ verdicts

    @staticmethod
    def _verdict(question: str, spec: BaseAutomatonSpec, model: Any, oracle: Any, details: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        stoch = bool(spec.is_stochastic)
        if question == "Q1":
            mg, og = model.state.grid, oracle.state.grid
            cell_acc = float((mg == og).mean())
            ant_ok = model.state.agents == oracle.state.agents
            out = {"cell_accuracy": cell_acc, "ant_correct": ant_ok if isinstance(spec, LangtonSpec) else None}
            if stoch:
                p = details.get("probabilities")
                if p is not None:
                    ps = np.clip(p, 1e-3, 1.0)
                    ys, xs = np.indices(og.shape)
                    out["nll_of_oracle_state"] = float(-np.log(ps[og.astype(np.intp), ys, xs]).mean())
                    out["expected_counts"] = p.sum((1, 2)).round(2).tolist()
                    out["oracle_counts"] = np.bincount(og.ravel(), minlength=spec.num_states)[: spec.num_states].tolist()
                return NOT_COMPARABLE, out
            return ("correct" if cell_acc == 1.0 and ant_ok else "incorrect"), out
        if question == "Q2":
            ok = model.reached == oracle.reached and (not oracle.reached or model.step == oracle.step)
            if stoch:
                return ("correct" if model.reached == oracle.reached else "incorrect"), {"compared": "reached only (stochastic)"}
            return ("correct" if ok else "incorrect"), {}
        if question == "Q3":
            if stoch:
                return NOT_COMPARABLE, {}
            ok = model.found == oracle.found and (not oracle.found or model.first_step == oracle.first_step)
            return ("correct" if ok else "incorrect"), {}
        if question == "Q4":
            err = abs(details["expected_count"] - oracle.count)
            out = {"abs_error": err, "rel_error": err / max(oracle.count, 1)}
            if stoch:
                return NOT_COMPARABLE, out
            return ("correct" if model.count == oracle.count else "incorrect"), out
        ok = (
            model.regime == oracle.regime
            and model.has_cycle == oracle.has_cycle
            and model.transient_t == oracle.transient_t
            and model.period_l == oracle.period_l
        )
        return ("correct" if ok else "incorrect"), {"regime_correct": model.regime == oracle.regime}


__all__ = ["AIAnswer", "AIAnswerer", "NOT_COMPARABLE", "QUESTIONS"]

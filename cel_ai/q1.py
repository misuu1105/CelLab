"""Q1 inference pipeline: the AI answer to "what is the state after N steps?".

`Q1Pipeline` combines the step-5 dynamics model and the step-4 stepper:

1. The dynamics model predicts (regime, T̂, L̂) from the warmup S_0:k.
2. If the predicted regime has a cycle and N > T̂, N is reduced to
   ``N' = T̂ + (N - T̂) mod L̂`` (raised by multiples of L̂ if that falls before
   the last warmup frame). No hashing happens on the AI path.
3. The stepper is rolled from the last warmup frame S_{k-1} for N' - (k - 1)
   steps. Deterministic rules take the argmax at every step. N' < k returns the
   given warmup frame.
   Before reducing, a predicted cycle of a deterministic rule is checked with
   the stepper itself (`check_cycles`): keep L̂, roll the stepper and find the
   first t with S_t == S_{t-L̂}; that t - L̂ replaces T̂. If no such t appears
   within a small budget the reduction is dropped and the item is rolled out
   in full. This is still the AI path (stepper + dynamics model, no oracle or
   hashing).
4. Rollouts are capped at `max_rollout` steps (default 4096). Beyond the cap the
   answer is the state at the cap, flagged ``unsure``.

Stochastic rules: the answer is a per-cell probability map. We estimate it by
**Monte Carlo**: `mc_samples` independent rollouts, each sampling the next
state from the stepper's softmax, averaged as one-hots. This is the choice in
place of the plan's mean-field propagation: the stepper's count features need
integer neighbour counts, and sampling keeps the spatial correlations that a
mean-field (independent cells) approximation would throw away. The cost is
`mc_samples` times a deterministic rollout. The probability map is the
distribution over trajectories of the learned stepper; the realised oracle
trajectory is one draw from the true process, so the metrics for stochastic
rules are NLL / Brier / expected-count errors, not cell-by-cell equality.

Langton (agent family): the same pipeline with the Langton stepper; the ant is
decoded every step with `decode_ant`. All Langton rules here are
deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from cel_ai.models.dynamics import DynamicsNet
from cel_ai.models.stepper import ClauseStepper, LangtonStepper, decode_ant
from cel_ai.rule_embedding import C_MAX
from cel_ai.utils import get_device, load_checkpoint

DEFAULT_MAX_ROLLOUT = 4096
DEFAULT_MC_SAMPLES = 16
DEFAULT_STEP_CHUNK = 256  # grids per stepper call
MAX_CHECK_PERIOD = 1024  # longest predicted period the stepper check scans for

_CLAUSE_KEYS = ("rule", "num_states", "boundary", "neighborhood", "fixed_state")


@dataclass
class Q1Result:
    """Batched pipeline output.

    state: uint8 [B, H, W] (argmax / most likely state for stochastic rules)
    probs: float [B, C_MAX, H, W] per-cell probabilities (one-hot for deterministic rules)
    ant: long [B, 3] (agent family) or None
    n_eff: the reduced target step N' per item; steps: rollout steps actually run
    unsure: rollout hit `max_rollout`
    regime / T / L: the dynamics prediction that was used
    """

    state: torch.Tensor
    probs: torch.Tensor
    ant: torch.Tensor | None
    n_eff: torch.Tensor
    steps: torch.Tensor
    unsure: torch.Tensor
    regime: torch.Tensor
    T: torch.Tensor
    L: torch.Tensor
    cycle_verified: torch.Tensor | None = None


def reduce_n(n: torch.Tensor, k: torch.Tensor, has_cycle: torch.Tensor, T: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
    """N' = T + (N - T) mod L for predicted cycles with N > T, kept >= k - 1 (in steps of L)."""
    n = n.long()
    cyc = has_cycle & (L > 0) & (n > T)
    Ls = torch.where(L > 0, L, torch.ones_like(L))
    red = T + torch.remainder(n - T, Ls)
    # The rollout starts at k-1: move the reduced step up by whole periods if needed.
    lift = torch.clamp(torch.div(k - 1 - red + Ls - 1, Ls, rounding_mode="floor"), min=0)
    red = red + lift * Ls
    return torch.where(cyc, torch.minimum(red, n), n)


class Q1Pipeline:
    """Dynamics-reduced stepper rollout; see the module docstring."""

    def __init__(
        self,
        stepper: torch.nn.Module,
        dynamics: DynamicsNet | None,
        family: str = "clause",
        device: torch.device | str | None = None,
        max_rollout: int = DEFAULT_MAX_ROLLOUT,
        mc_samples: int = DEFAULT_MC_SAMPLES,
        use_dynamics: bool = True,
        verify_cycles: bool = True,
    ) -> None:
        self.device = torch.device(device) if device is not None else get_device()
        self.stepper = stepper.to(self.device).eval()
        self.dynamics = dynamics.to(self.device).eval() if dynamics is not None else None
        self.family = family
        self.max_rollout = max_rollout
        self.mc_samples = mc_samples
        self.use_dynamics = use_dynamics and dynamics is not None
        self.verify_cycles = verify_cycles
        self.step_chunk = DEFAULT_STEP_CHUNK

    @classmethod
    def load(cls, models_dir: str | Path = "models", family: str = "clause", **kw: Any) -> Q1Pipeline:
        d = Path(models_dir)
        device = kw.pop("device", None) or get_device()
        if family == "clause":
            stepper, _ = load_checkpoint(d / "stepper_clause.pt", ClauseStepper, device=device)
            dyn_path = d / "dynamics.pt"
        else:
            stepper, _ = load_checkpoint(d / "stepper_langton.pt", LangtonStepper, device=device)
            dyn_path = d / "dynamics_langton.pt"
        dyn = load_checkpoint(dyn_path, DynamicsNet, device=device)[0] if dyn_path.exists() else None
        return cls(stepper, dyn, family=family, device=device, **kw)

    # ------------------------------------------------------------------ one step

    def _step_logits(self, state: torch.Tensor, ant: torch.Tensor | None, ctx: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor | None]:
        # Bound peak memory: Monte Carlo rollouts multiply the batch by mc_samples.
        cb = self.step_chunk
        if len(state) > cb:
            parts = [
                self._step_logits(state[i : i + cb], ant[i : i + cb] if ant is not None else None, {k: v[i : i + cb] for k, v in ctx.items()})
                for i in range(0, len(state), cb)
            ]
            col = torch.cat([p[0] for p in parts])
            return col, (torch.cat([p[1] for p in parts]) if parts[0][1] is not None else None)
        if self.family == "clause":
            return self.stepper(state, *(ctx[k] for k in _CLAUSE_KEYS)), None
        col, al = self.stepper(state, ant, ctx["rule"], ctx["num_states"])
        return col, decode_ant(al)

    @torch.inference_mode()
    def rollout(
        self,
        state: torch.Tensor,
        ant: torch.Tensor | None,
        ctx: dict[str, torch.Tensor],
        steps: torch.Tensor,
        stochastic: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Roll each item `steps[i]` steps; returns (state, probs, ant) at each item's own step count."""
        b, h, w = state.shape
        dev = self.device
        state = state.to(dev).long()
        steps = steps.to(dev)
        stochastic = stochastic.to(dev).bool()
        ctx = {k: v.to(dev) for k, v in ctx.items()}
        probs = F.one_hot(state, C_MAX).permute(0, 3, 1, 2).float()
        out_state, out_ant = state.clone(), ant.clone().to(dev) if ant is not None else None

        det = ~stochastic
        if det.any():
            idx = torch.nonzero(det).squeeze(1)
            s = state[idx]
            a = out_ant[idx] if out_ant is not None else None
            c = {k: v[idx] for k, v in ctx.items()}
            st = steps[idx]
            for t in range(int(st.max().item()) if len(st) else 0):
                live = st > t
                if not live.any():
                    break
                li = torch.nonzero(live).squeeze(1)
                logits, na = self._step_logits(s[li], a[li] if a is not None else None, {k: v[li] for k, v in c.items()})
                s[li] = logits.argmax(1)
                if a is not None and na is not None:
                    a[li] = na
            out_state[idx] = s
            probs[idx] = F.one_hot(s, C_MAX).permute(0, 3, 1, 2).float()
            if out_ant is not None and a is not None:
                out_ant[idx] = a
        if stochastic.any():
            m = self.mc_samples
            idx = torch.nonzero(stochastic).squeeze(1)
            s = state[idx].repeat_interleave(m, 0)
            c = {k: v[idx].repeat_interleave(m, 0) for k, v in ctx.items()}
            st = steps[idx].repeat_interleave(m, 0)
            gen = torch.Generator(device="cpu").manual_seed(0)
            for t in range(int(st.max().item())):
                live = st > t
                if not live.any():
                    break
                li = torch.nonzero(live).squeeze(1)
                logits, _ = self._step_logits(s[li], None, {k: v[li] for k, v in c.items()})
                p = torch.softmax(logits.float(), 1).permute(0, 2, 3, 1).reshape(-1, C_MAX)
                u = torch.rand(p.shape[0], 1, generator=gen).to(dev)
                nxt = (p.cumsum(1) < u).sum(1).clamp(max=C_MAX - 1)
                s[li] = nxt.view(len(li), h, w)
            oh = F.one_hot(s, C_MAX).permute(0, 3, 1, 2).float().view(len(idx), m, C_MAX, h, w)
            pm = oh.mean(1)
            probs[idx] = pm
            out_state[idx] = pm.argmax(1)
        return out_state.to(torch.uint8), probs, out_ant

    # ------------------------------------------------------------------ batched Q1

    @torch.inference_mode()
    def predict_batch(self, batch: dict[str, torch.Tensor]) -> Q1Result:
        """Q1 for a `QueryDataset`-style batch (frames, frame_mask, k, n, rule fields, [ants])."""
        dev = self.device
        b = {k: v.to(dev) for k, v in batch.items()}
        k = b["k"].long()
        n = b["n"].long()
        bs = len(k)
        verified = torch.zeros(bs, dtype=torch.bool, device=dev)
        if self.use_dynamics:
            assert self.dynamics is not None
            dp = self.dynamics.predict(b)
            regime, T, L, has = dp["regime"], dp["T"], dp["L"], dp["has_cycle"]
            if self.verify_cycles:
                has, verified, T = self.check_cycles(b, has, T, L, n)
        else:
            regime = torch.full((bs,), -1, device=dev)
            T = L = torch.full((bs,), -1, device=dev, dtype=torch.long)
            has = torch.zeros(bs, dtype=torch.bool, device=dev)
        n_eff = reduce_n(n, k, has, T, L)
        start = k - 1
        steps = torch.clamp(n_eff - start, min=0)
        unsure = steps > self.max_rollout
        steps = torch.clamp(steps, max=self.max_rollout)
        ar = torch.arange(bs, device=dev)
        in_warm = n_eff < k
        # n_eff inside the warmup: the given frame; otherwise roll from the last warmup frame.
        src = torch.where(in_warm, n_eff.clamp(max=k - 1), start)
        state0 = b["frames"][ar, src]
        ant0 = b["ants"][ar, src] if "ants" in b else None
        ctx = {key: b[key] for key in (_CLAUSE_KEYS if self.family == "clause" else ("rule", "num_states"))}
        steps = torch.where(in_warm, torch.zeros_like(steps), steps)
        state, probs, ant = self.rollout(state0, ant0, ctx, steps, b["stochastic"])
        return Q1Result(state, probs, ant, n_eff, steps, unsure, regime, T, L, verified)

    @torch.inference_mode()
    def check_cycles(
        self, b: dict[str, torch.Tensor], has: torch.Tensor, T: torch.Tensor, L: torch.Tensor, n: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stepper check of a predicted cycle before N is reduced (deterministic rules only).

        Trusts the model's period L̂ and lets the stepper locate the transient:
        rolls the stepper from S_0 (warmup frames first) and finds the first t
        with S_t == S_{t-L̂} (and the same ant), within a budget of
        min(max_rollout, 4 (T̂ + L̂) + 64) steps. On success T is replaced by
        t - L̂ (exact whenever L̂ is a multiple of the true period and the
        stepper is exact). A cycle that does not close in the budget is dropped,
        so the item falls back to a plain rollout. Only items whose reduction
        would apply (N > T̂ + L̂) are checked; the rest keep the prediction.
        This is a comparison at a model-predicted lag on the stepper's own
        trajectory: no hashing, no oracle.
        Returns (has_cycle, verified mask, T after refinement).
        """
        has, T = has.clone(), T.clone()
        verified = torch.zeros_like(has)
        stoch = b["stochastic"].bool()
        cand = has & ~stoch & (L > 0) & (L <= MAX_CHECK_PERIOD) & (n > T + L)
        if not cand.any():
            return has, verified, T
        idx = torch.nonzero(cand).squeeze(1)
        m = len(idx)
        frames = b["frames"][idx].long()
        ants = b["ants"][idx].long() if "ants" in b else None
        k = b["k"].long()[idx]
        Lh = L[idx]
        budget = torch.clamp(4 * (T[idx] + Lh) + 64, max=self.max_rollout)
        ctx = {key: b[key][idx] for key in (_CLAUSE_KEYS if self.family == "clause" else ("rule", "num_states"))}
        R = int(Lh.max()) + 1
        ring = torch.zeros((m, R) + frames.shape[-2:], dtype=torch.long, device=frames.device)
        aring = torch.zeros((m, R, 3), dtype=torch.long, device=frames.device) if ants is not None else None
        ar = torch.arange(m, device=frames.device)
        cur, acur = frames[:, 0].clone(), ants[:, 0].clone() if ants is not None else None
        found = torch.full((m,), -1, dtype=torch.long, device=frames.device)
        kmax = frames.shape[1]
        for t in range(int(budget.max()) + 1):
            open_ = (found < 0) & (t <= budget)
            if not open_.any():
                break
            if t > 0:
                warm = t < k
                roll = open_ & ~warm
                if roll.any():
                    ri = torch.nonzero(roll).squeeze(1)
                    logits, na = self._step_logits(cur[ri], acur[ri] if acur is not None else None, {kk: v[ri] for kk, v in ctx.items()})
                    cur[ri] = logits.argmax(1)
                    if acur is not None and na is not None:
                        acur[ri] = na
                wi = torch.nonzero(warm).squeeze(1)
                if len(wi):
                    cur[wi] = frames[wi, min(t, kmax - 1)]
                    if acur is not None and ants is not None:
                        acur[wi] = ants[wi, min(t, kmax - 1)]
            ring[ar, t % R] = cur
            if aring is not None and acur is not None:
                aring[ar, t % R] = acur
            back = (t - Lh) % R
            eq = (ring[ar, back] == cur).flatten(1).all(1)
            if aring is not None and acur is not None:
                eq &= (aring[ar, back] == acur).all(1)
            hit = open_ & (t >= Lh) & eq
            found = torch.where(hit, t - Lh, found)
        ok = found >= 0
        has[idx] = ok
        verified[idx] = ok
        T[idx] = torch.where(ok, found, T[idx])
        return has, verified, T

__all__ = ["DEFAULT_MAX_ROLLOUT", "DEFAULT_MC_SAMPLES", "Q1Pipeline", "Q1Result", "reduce_n"]

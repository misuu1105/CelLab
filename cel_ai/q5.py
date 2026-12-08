"""Q2 + Q5 refinement: model-proposed periods, checked on the stepper's own rollout.

`DynamicsNet` alone predicts the regime well, but its exact (T, L) is right
less than half the time on unseen deterministic rules: T is a regression and
L a classification over a few period classes. The Q5 verdict needs both
exactly, and Q2 needs t_stable = T + 1 exactly.

`refine_dynamics` turns the model's guess into an exact answer whenever the
neural stepper simulates the rule correctly:

1. Candidate lags come from the model: L = 1 (fixed point, which also answers
   Q2), the `top_k` most likely concrete period classes, and the lcm of the
   top two when it is at most `MAX_LAG`.
2. The stepper is rolled from S_0 (given warmup frames first) for up to
   `max_steps` steps. At every t each candidate lag c is checked:
   S_t == S_{t-c}. The first hit gives the transient exactly, T = t - c,
   because S_t == S_{t-c} holds iff t - c >= T and the true period divides c.
3. The period is the smallest divisor d of the hitting lag with
   S_{T+d} == S_T, so a model guess of 2L or 4L still gives L.
4. No hit within `max_steps`: deterministic answer "no cycle within limit".

Only lags the model proposes are compared, so a period the model never
suggests is missed (the answer is then "no cycle"). That keeps the model in
charge of the answer: this is the same model-proposed-lag check the Q1
pipeline already uses (`Q1Pipeline.check_cycles`), extended to search
several candidates and to refine T and L. No hashing and no oracle.

Stochastic rules keep the pure `DynamicsNet` answer (regime is
``stochastic_no_exact_cycle``; Q2 comes from the stable / t_stable heads).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from cel_ai.models.dynamics import PERIOD_CLASSES, PERIOD_OTHER, R_FIXED, R_NO_CYCLE, R_PERIODIC

DEFAULT_TOP_K = 5
MAX_LAG = 128  # longest candidate lag (ring buffer length)

_CLAUSE_KEYS = ("rule", "num_states", "boundary", "neighborhood", "fixed_state")


@dataclass
class DynamicsAnswer:
    """Batched Q2/Q5 answer (relative to S_0). -1 means "none".

    regime: index into `cel_ai.dataset.REGIMES`
    verified: the cycle was confirmed on the stepper rollout
    model_*: the raw `DynamicsNet.predict` values, kept for the ablation
    """

    regime: torch.Tensor
    has_cycle: torch.Tensor
    T: torch.Tensor
    L: torch.Tensor
    stable: torch.Tensor
    t_stable: torch.Tensor
    verified: torch.Tensor
    model_regime: torch.Tensor
    model_T: torch.Tensor
    model_L: torch.Tensor
    p_stable: torch.Tensor
    regime_probs: torch.Tensor


def candidate_lags(period_logits: torch.Tensor, top_k: int = DEFAULT_TOP_K) -> torch.Tensor:
    """Model period logits [B, N_PERIOD] -> candidate lags [B, top_k + 2] (0 = unused slot)."""
    pl = period_logits.clone()
    pl[:, PERIOD_OTHER] = -1e9
    pl[:, 0] = -1e9  # L = 1 is always a candidate on its own
    periods = torch.tensor(PERIOD_CLASSES, device=pl.device)
    top = periods[pl.topk(top_k, dim=1).indices]  # [B, top_k]
    a, b = top[:, 0].tolist(), top[:, 1].tolist() if top_k > 1 else top[:, 0].tolist()
    lcm = torch.tensor([math.lcm(x, y) for x, y in zip(a, b)], device=pl.device)
    lcm = torch.where((lcm <= MAX_LAG) & (lcm != top[:, 0]) & (lcm != top[:, min(1, top_k - 1)]), lcm, torch.zeros_like(lcm))
    ones = torch.ones(len(pl), 1, dtype=top.dtype, device=pl.device)
    return torch.cat([ones, top, lcm[:, None]], dim=1)


@torch.inference_mode()
def refine_dynamics(pipe, batch: dict[str, torch.Tensor], max_steps: torch.Tensor | int, top_k: int = DEFAULT_TOP_K) -> DynamicsAnswer:  # noqa: ANN001
    """Q2/Q5 for a `TrajectoryDataset`-style batch with a `Q1Pipeline` (stepper + dynamics)."""
    dev = pipe.device
    b = {k: v.to(dev) for k, v in batch.items()}
    bs = len(b["k"])
    ms = torch.as_tensor(max_steps, device=dev).long().expand(bs).clone()
    out = pipe.dynamics(b)
    dp = pipe.dynamics.predict(b)
    stoch = b["stochastic"].bool()

    regime, T, L = dp["regime"].clone(), dp["T"].clone(), dp["L"].clone()
    has, stable, t_stable = dp["has_cycle"].clone(), dp["stable"].clone(), dp["t_stable"].clone()
    verified = torch.zeros(bs, dtype=torch.bool, device=dev)

    det = torch.nonzero(~stoch).squeeze(1)
    if len(det):
        cands = candidate_lags(out["period"][det], top_k)  # [m, c]
        fT, fL = _search(pipe, {k: v[det] for k, v in b.items()}, cands, ms[det])
        ok = fT >= 0
        verified[det] = ok
        has[det] = ok
        T[det] = torch.where(ok, fT, -1)
        L[det] = torch.where(ok, fL, -1)
        regime[det] = torch.where(ok, torch.where(fL == 1, R_FIXED, R_PERIODIC), torch.full_like(fT, R_NO_CYCLE))
        st = ok & (fL == 1) & (fT + 1 <= ms[det])
        stable[det] = st
        t_stable[det] = torch.where(st, fT + 1, -1)
    return DynamicsAnswer(
        regime, has, T, L, stable, t_stable, verified, dp["regime"], dp["T"], dp["L"], dp["p_stable"], dp["regime_probs"]
    )


def _search(pipe, b: dict[str, torch.Tensor], cands: torch.Tensor, max_steps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: ANN001
    """Roll the stepper and test S_t == S_{t-c} for each candidate lag c; returns (T, L), -1 if none."""
    m = len(cands)
    frames = b["frames"].long()
    ants = b["ants"].long() if "ants" in b else None
    k = b["k"].long()
    kmax = frames.shape[1]
    keys = _CLAUSE_KEYS if pipe.family == "clause" else ("rule", "num_states")
    ctx = {key: b[key] for key in keys}
    R = int(cands.max()) + 1
    h, w = frames.shape[-2:]
    ring = torch.zeros((m, R, h, w), dtype=torch.uint8, device=frames.device)
    aring = torch.zeros((m, R, 3), dtype=torch.long, device=frames.device) if ants is not None else None
    ar = torch.arange(m, device=frames.device)
    cur = frames[:, 0].clone()
    acur = ants[:, 0].clone() if ants is not None else None
    fT = torch.full((m,), -1, dtype=torch.long, device=frames.device)
    fL = torch.full((m,), -1, dtype=torch.long, device=frames.device)
    valid = cands > 0

    def same(t_back: torch.Tensor, idx: torch.Tensor, ref: torch.Tensor, aref: torch.Tensor | None) -> torch.Tensor:
        """S_{t_back} == ref for items idx (t_back per item, inside the ring)."""
        eq = (ring[idx, t_back % R] == ref).flatten(1).all(1)
        if aring is not None and aref is not None:
            eq &= (aring[idx, t_back % R] == aref).all(1)
        return eq

    for t in range(int(max_steps.max()) + 1):
        open_ = (fT < 0) & (t <= max_steps)
        if not open_.any():
            break
        if t > 0:
            warm = open_ & (t < k)
            roll = open_ & ~warm
            if roll.any():
                ri = torch.nonzero(roll).squeeze(1)
                logits, na = pipe._step_logits(cur[ri], acur[ri] if acur is not None else None, {kk: v[ri] for kk, v in ctx.items()})
                cur[ri] = logits.argmax(1)
                if acur is not None and na is not None:
                    acur[ri] = na
            wi = torch.nonzero(warm).squeeze(1)
            if len(wi):
                cur[wi] = frames[wi, min(t, kmax - 1)]
                if acur is not None and ants is not None:
                    acur[wi] = ants[wi, min(t, kmax - 1)]
        ring[ar, t % R] = cur.to(torch.uint8)
        if aring is not None and acur is not None:
            aring[ar, t % R] = acur
        oi = torch.nonzero(open_).squeeze(1)
        if not len(oi):
            continue
        hit_lag = torch.zeros(len(oi), dtype=torch.long, device=frames.device)
        for j in range(cands.shape[1]):  # candidates in order: 1, top-1, top-2, ..., lcm
            c = cands[oi, j]
            ok = valid[oi, j] & (t >= c) & (hit_lag == 0)
            if not ok.any():
                continue
            sub = torch.nonzero(ok).squeeze(1)
            items = oi[sub]
            eq = same(t - c[sub], items, cur[items].to(torch.uint8), acur[items] if acur is not None else None)
            hit_lag[sub[eq]] = c[sub[eq]]
        hi = torch.nonzero(hit_lag > 0).squeeze(1)
        for i in hi.tolist():  # rare: once per item
            item = int(oi[i])
            c = int(hit_lag[i])
            T0 = t - c
            Lmin = c
            for d in range(1, c):
                if c % d == 0 and bool(same(torch.tensor([T0 + d], device=frames.device), torch.tensor([item], device=frames.device), ring[item, T0 % R][None], aring[item, T0 % R][None] if aring is not None else None)[0]):
                    Lmin = d
                    break
            fT[item], fL[item] = T0, Lmin
    return fT, fL


__all__ = ["DEFAULT_TOP_K", "MAX_LAG", "DynamicsAnswer", "candidate_lags", "refine_dynamics"]

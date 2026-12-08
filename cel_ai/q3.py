"""Q3 rollout matcher: "does pattern P appear by step N, and when first?" (AI path).

`rollout_occurs_batch` scans the states predicted by the step-6 Q1 pipeline:
the given warmup frames S_0..S_{k-1} first, then the stepper's rollout from
S_{k-1}, one step at a time. Each grid is matched with
`AutomataOracle._match`, the oracle's own matcher (sub-grid search, wrapping
windows on toroidal rules, -1 wildcards), so the semantics are identical.

Scan length: up to N, but when the dynamics model predicts a cycle (T̂, L̂)
the scan stops after step T̂ + L̂ - 1 (later states repeat earlier ones),
mirroring how the oracle stops at the first repeated state. A predicted
cycle is first checked with the stepper (`Q1Pipeline.check_cycles`); one that
does not close falls back to the full scan. Rollouts are capped
at `max_rollout` steps; hitting the cap without a match sets ``unsure``.

Stochastic rules: `mc_samples` sampled rollouts; ``p_found`` is the fraction
of samples where P appears, ``found = p_found >= 0.5`` and ``t_hit`` is the
median first hit over the samples that found it. Deterministic rules use one
argmax rollout, so ``p_found`` is 0 or 1.

The stretch `OccurrenceNet` (plan step 8) was not built; this matcher is the
Q3 AI answer.
"""

from __future__ import annotations

import numpy as np
import torch

from cel_ai.q1 import Q1Pipeline, reduce_n  # noqa: F401  (reduce_n re-exported for callers)
from cel_core.oracle import AutomataOracle

_CLAUSE_KEYS = ("rule", "num_states", "boundary", "neighborhood", "fixed_state")
B_TOROIDAL = 0


def _wrap(batch: dict[str, torch.Tensor], family: str) -> np.ndarray:
    """Matcher wrap flag per item: spec.boundary == toroidal (as AutomataOracle.occurs)."""
    if family == "clause":
        return (batch["boundary"] == B_TOROIDAL).cpu().numpy()
    # Langton specs in the dataset use boundary=toroidal with border_policy=wrap; the
    # embedding only has the border policy, which is what we can see here.
    from cel_ai.models.stepper import langton_wrap

    return langton_wrap(batch["rule"]).cpu().numpy()


@torch.inference_mode()
def rollout_occurs_batch(
    pipe: Q1Pipeline,
    batch: dict[str, torch.Tensor],
    mc_samples: int = 8,
    max_rollout: int | None = None,
) -> dict[str, np.ndarray]:
    """Batched Q3 over a `PatternDataset`-style batch (frames, frame_mask, k, n, pattern, rule fields)."""
    dev = pipe.device
    fam = pipe.family
    cap = pipe.max_rollout if max_rollout is None else max_rollout
    b = {k: v.to(dev) for k, v in batch.items()}
    bs = len(b["k"])
    k = b["k"].long().cpu().numpy()
    n = b["n"].long().cpu().numpy()
    stoch = b["stochastic"].bool().cpu().numpy()
    wrap = _wrap(b, fam)
    patterns = b["pattern"].cpu().numpy().astype(np.int16)
    frames = b["frames"].cpu().numpy()

    scan_end = n.copy()
    if pipe.use_dynamics and pipe.dynamics is not None:
        dp = pipe.dynamics.predict(b)
        has_t = dp["has_cycle"]
        if pipe.verify_cycles:
            has_t, _, T_t = pipe.check_cycles(b, has_t, dp["T"], dp["L"], b["n"].long())
        else:
            T_t = dp["T"]
        has = has_t.cpu().numpy()
        T, L = T_t.cpu().numpy(), dp["L"].cpu().numpy()
        cyc_end = np.maximum(T + L - 1, k - 1)
        scan_end = np.where(has & (L > 0), np.minimum(n, cyc_end), n)

    reps = np.where(stoch, mc_samples, 1)
    owner = np.repeat(np.arange(bs), reps)  # item of each rollout row
    first = np.full(len(owner), -1, dtype=np.int64)
    # warmup frames (identical for every sample of an item)
    for row, i in enumerate(owner):
        for t in range(min(k[i], n[i] + 1)):
            if AutomataOracle._match(frames[i, t], patterns[i], False, bool(wrap[i])):
                first[row] = t
                break

    start = k[owner] - 1
    need = np.clip(scan_end[owner] - start, 0, None)
    steps = np.minimum(need, cap)
    unsure_row = need > cap
    live_rows = np.nonzero((first < 0) & (steps > 0))[0]
    if len(live_rows):
        ar = torch.arange(bs, device=dev)
        idx_t = torch.as_tensor(owner[live_rows], device=dev)
        s = b["frames"][ar, b["k"] - 1][idx_t].long()
        a = b["ants"][ar, b["k"] - 1][idx_t] if "ants" in b else None
        keys = _CLAUSE_KEYS if fam == "clause" else ("rule", "num_states")
        ctx = {kk: b[kk][idx_t] for kk in keys}
        row_stoch = torch.as_tensor(stoch[owner[live_rows]], device=dev)
        gen = torch.Generator(device="cpu").manual_seed(0)
        alive = np.ones(len(live_rows), bool)
        max_steps = int(steps[live_rows].max())
        for t in range(1, max_steps + 1):
            alive &= steps[live_rows] >= t
            if not alive.any():
                break
            li = np.nonzero(alive)[0]
            li_t = torch.as_tensor(li, device=dev)
            logits, na = pipe._step_logits(s[li_t], a[li_t] if a is not None else None, {kk: v[li_t] for kk, v in ctx.items()})
            nxt = logits.argmax(1)
            st = row_stoch[li_t]
            if st.any():
                p = torch.softmax(logits[st].float(), 1).permute(0, 2, 3, 1)
                u = torch.rand(*p.shape[:-1], 1, generator=gen).to(dev)
                nxt[st] = (p.cumsum(-1) < u).sum(-1).clamp(max=p.shape[-1] - 1)
            s[li_t] = nxt
            if a is not None and na is not None:
                a[li_t] = na
            grids = nxt.to(torch.uint8).cpu().numpy()
            for j, lr in enumerate(li):
                row = live_rows[lr]
                i = owner[row]
                if AutomataOracle._match(grids[j], patterns[i], False, bool(wrap[i])):
                    first[row] = start[row] + t
                    alive[lr] = False

    found = np.zeros(bs, bool)
    p_found = np.zeros(bs)
    t_hit = np.full(bs, -1, dtype=np.int64)
    unsure = np.zeros(bs, bool)
    for i in range(bs):
        rows = np.nonzero(owner == i)[0]
        hits = first[rows]
        p_found[i] = float((hits >= 0).mean())
        found[i] = p_found[i] >= 0.5
        if found[i]:
            t_hit[i] = int(np.median(hits[hits >= 0]))
        unsure[i] = bool(unsure_row[rows][hits < 0].any())
    return {"found": found, "p_found": p_found, "t_hit": t_hit, "unsure": unsure}


__all__ = ["rollout_occurs_batch"]

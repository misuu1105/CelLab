"""Shared metric helpers and model evaluations for the Lab 11 models (needs torch).

Everything here compares a model answer with the oracle label stored in the
v2 dataset, and groups results the same way: ``all``, deterministic vs
stochastic, ``kind=...``, ``bucket=...`` and, for warmup questions,
``cycle_in_warmup=yes/no``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cel_ai.dataset import REGIMES
from cel_ai.torch_data import TrajectoryDataset, load_split

R_FIXED, R_PERIODIC, R_NO_CYCLE, R_STOCHASTIC = range(4)


# ------------------------------------------------------------------ plain metrics


def f1_binary(y: np.ndarray, p: np.ndarray) -> float | None:
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    tp = float((y & p).sum())
    denom = 2 * tp + float((y & ~p).sum()) + float((~y & p).sum())
    return None if denom == 0 else 2 * tp / denom


def macro_f1(y: np.ndarray, p: np.ndarray, labels: Iterable[int]) -> float | None:
    """Macro F1 over the labels present in y (labels absent from y are skipped)."""
    scores = [f1_binary(y == c, p == c) for c in labels if (y == c).any()]
    scores = [s for s in scores if s is not None]
    return float(np.mean(scores)) if scores else None


def confusion(y: np.ndarray, p: np.ndarray, n: int) -> list[list[int]]:
    m = np.zeros((n, n), dtype=int)
    np.add.at(m, (y, p), 1)
    return m.tolist()


def _mean(x: np.ndarray) -> float | None:
    return float(np.mean(x)) if len(x) else None


# ------------------------------------------------------------------ dynamics (Q2 + Q5)


def dynamics_metrics(rows: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, Any]:
    """Q2/Q5 metrics on the rows selected by `mask`.

    rows: true_regime, pred_regime, true_T, pred_T, raw_log_t, true_L, pred_L,
    true_stable, pred_stable, true_t_stable, pred_t_stable, has_cycle.
    T errors are on samples whose true trajectory has a cycle, using the
    model's T head (``raw_log_t``), whatever regime it predicted.
    """
    r = {k: v[mask] for k, v in rows.items()}
    n = int(mask.sum())
    if n == 0:
        return {"n": 0}
    out: dict[str, Any] = {
        "n": n,
        "regime_acc": float((r["true_regime"] == r["pred_regime"]).mean()),
        "regime_macro_f1": macro_f1(r["true_regime"], r["pred_regime"], range(len(REGIMES))),
        "stable_f1": f1_binary(r["true_stable"], r["pred_stable"]),
        "stable_acc": float((r["true_stable"] == r["pred_stable"]).mean()),
    }
    per = r["true_regime"] == R_PERIODIC
    if per.any():
        out["period_top1"] = float((r["pred_L"][per] == r["true_L"][per]).mean())
        out["n_periodic"] = int(per.sum())
    cyc = r["has_cycle"]
    if cyc.any():
        t_true = r["true_T"][cyc].astype(float)
        t_pred = np.expm1(np.clip(r["raw_log_t"][cyc], 0, None))
        out["T_mae_log"] = float(np.abs(np.log1p(t_pred) - np.log1p(t_true)).mean())
        out["T_mae"] = float(np.abs(t_pred - t_true).mean())
        out["T_within_10pct_or_1"] = float((np.abs(t_pred - t_true) <= np.maximum(1, 0.1 * t_true)).mean())
        out["n_cycle"] = int(cyc.sum())
    both = r["true_stable"] & r["pred_stable"] & (r["pred_t_stable"] >= 0)
    if both.any():
        out["t_stable_mae"] = float(np.abs(r["pred_t_stable"][both] - r["true_t_stable"][both]).mean())
        out["t_stable_exact"] = float((r["pred_t_stable"][both] == r["true_t_stable"][both]).mean())
    out["confusion"] = confusion(r["true_regime"], r["pred_regime"], len(REGIMES))
    return out


def grouped(
    rows: dict[str, np.ndarray], groups: dict[str, np.ndarray], fn: Callable[[dict[str, np.ndarray], np.ndarray], dict]
) -> dict[str, Any]:
    """`fn(rows, mask)` for every non-empty group mask."""
    return {name: fn(rows, m) for name, m in groups.items() if m.any()}


def standard_groups(split_path: Path, rule_idx: np.ndarray, stochastic: np.ndarray, **extra: np.ndarray) -> dict[str, np.ndarray]:
    """all / deterministic / stochastic / kind=... / bucket=... plus boolean extras as name=yes/no."""
    split = load_split(split_path)
    kinds = split.arrays["rule_kind"][rule_idx]
    buckets = split.arrays["rule_bucket"][rule_idx]
    g: dict[str, np.ndarray] = {
        "all": np.ones(len(rule_idx), bool),
        "deterministic": ~stochastic,
        "stochastic": stochastic,
    }
    for k in np.unique(kinds):
        g[f"kind={k}"] = kinds == k
    for b in np.unique(buckets):
        g[f"bucket={b}"] = buckets == b
    for name, m in extra.items():
        g[f"{name}=yes"] = m
        g[f"{name}=no"] = ~m
    return g


@torch.no_grad()
def collect_dynamics(
    model: torch.nn.Module,
    path: Path,
    family: str,
    device: torch.device,
    k: int = 4,
    batch_size: int = 128,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Run `model.predict` (a DynamicsNet) over a split with warmup length k; returns (rows, info)."""
    model.eval()
    ds = TrajectoryDataset(path, family=family, k_range=(k, k))  # type: ignore[arg-type]
    acc: dict[str, list[np.ndarray]] = defaultdict(list)
    for cpu in DataLoader(ds, batch_size=batch_size):
        batch = {kk: v.to(device) for kk, v in cpu.items()}
        out = model(batch)
        pred = model.predict(batch)
        acc["true_regime"].append(cpu["regime"].numpy())
        acc["pred_regime"].append(pred["regime"].cpu().numpy())
        acc["true_T"].append(cpu["T"].numpy())
        acc["pred_T"].append(pred["T"].cpu().numpy())
        acc["raw_log_t"].append(out["log_t"].float().cpu().numpy())
        acc["true_L"].append(cpu["L"].numpy())
        acc["pred_L"].append(pred["L"].cpu().numpy())
        acc["true_stable"].append(cpu["stable"].numpy())
        acc["pred_stable"].append(pred["stable"].cpu().numpy())
        acc["true_t_stable"].append(cpu["t_stable"].numpy())
        acc["pred_t_stable"].append(pred["t_stable"].cpu().numpy())
        acc["has_cycle"].append(cpu["has_cycle"].numpy())
        acc["cycle_in_warmup"].append(cpu["cycle_in_warmup"].numpy())
        acc["rule_idx"].append(cpu["rule_idx"].numpy())
        acc["stochastic"].append(cpu["stochastic"].numpy())
    rows = {kk: np.concatenate(v) for kk, v in acc.items()}
    info = {kk: rows.pop(kk) for kk in ("cycle_in_warmup", "rule_idx", "stochastic")}
    return rows, info


def dynamics_baselines(path: Path, family: str, train_path: Path, k: int = 4) -> dict[str, dict[str, np.ndarray]]:
    """Prediction rows for three baselines on a split (same row format as `collect_dynamics`).

    - majority: the most frequent deterministic train regime (stochastic rules get the
      stochastic regime, as in the model); T = train median T; L = most common train period.
    - median_T: as majority, but only the T column matters (constant train median T).
    - hash_warmup: exact (T, L) if a state repeats inside the k warmup frames, else majority.
    """
    from cel_ai.dataset import FAMILY_PREFIX

    pre = FAMILY_PREFIX[family]  # type: ignore[index]
    tr = load_split(train_path).arrays
    te = load_split(path).arrays
    tr_reg = tr[pre + "q5_regime"]
    det_reg = tr_reg[tr_reg != R_STOCHASTIC]
    maj = int(np.bincount(det_reg, minlength=4).argmax()) if len(det_reg) else R_STOCHASTIC
    tr_T = tr[pre + "q5_T"][tr[pre + "q5_has_cycle"]]
    med_T = float(np.median(tr_T)) if len(tr_T) else 0.0
    tr_L = tr[pre + "q5_L"][tr_reg == R_PERIODIC]
    maj_L = int(np.bincount(tr_L).argmax()) if len(tr_L) else 2
    stable_rate = float(tr[pre + "q2_stable"].mean())

    rid = te[pre + "rule_idx"]
    stoch = te["rule_stochastic"][rid].astype(bool)
    n = len(rid)
    base = {
        "true_regime": te[pre + "q5_regime"].astype(np.int64),
        "true_T": te[pre + "q5_T"].astype(np.int64),
        "true_L": te[pre + "q5_L"].astype(np.int64),
        "true_stable": te[pre + "q2_stable"].astype(bool),
        "true_t_stable": te[pre + "q2_t"].astype(np.int64),
        "has_cycle": te[pre + "q5_has_cycle"].astype(bool),
    }

    def const_rows() -> dict[str, np.ndarray]:
        reg = np.where(stoch, R_STOCHASTIC, maj)
        fixed = reg == R_FIXED
        T = np.full(n, round(med_T))
        return base | {
            "pred_regime": reg,
            "pred_T": T,
            "raw_log_t": np.full(n, np.log1p(med_T)),
            "pred_L": np.where(fixed, 1, np.where(reg == R_PERIODIC, maj_L, -1)),
            "pred_stable": np.where(stoch, stable_rate > 0.5, fixed),
            "pred_t_stable": np.where(fixed, T + 1, -1),
        }

    maj_rows = const_rows()
    hash_rows = {kk: v.copy() for kk, v in maj_rows.items()}
    frames = te[pre + "traj"][:, :k]
    for i in range(n):
        if stoch[i]:
            continue
        seen: dict[bytes, int] = {}
        for t in range(k):
            key = frames[i, t].tobytes()
            if family == "agent":
                key += te[pre + "ant_traj"][i, t].tobytes()
            if key in seen:
                T0, L0 = seen[key], t - seen[key]
                hash_rows["pred_regime"][i] = R_FIXED if L0 == 1 else R_PERIODIC
                hash_rows["pred_T"][i] = T0
                hash_rows["raw_log_t"][i] = np.log1p(T0)
                hash_rows["pred_L"][i] = L0
                hash_rows["pred_stable"][i] = L0 == 1
                hash_rows["pred_t_stable"][i] = T0 + 1 if L0 == 1 else -1
                break
            seen[key] = t
    return {"majority": maj_rows, "median_T": maj_rows, "hash_warmup": hash_rows}


# ------------------------------------------------------------------ Q1 (state after N steps)

N_BUCKETS: tuple[str, ...] = ("1", "2-8", "9-64", "65-1024", "far")
PROB_EPS = 1e-3  # probability smoothing for NLL of sampled / one-hot predictions


def n_bucket(n: np.ndarray, far: np.ndarray) -> np.ndarray:
    """Bucket name per query: 1, 2-8, 9-64, 65-1024 (up to the horizon) or far (N > horizon)."""
    out = np.where(n <= 1, "1", np.where(n <= 8, "2-8", np.where(n <= 64, "9-64", "65-1024")))
    return np.where(far, "far", out).astype(object)


Q1Method = Callable[[dict[str, torch.Tensor]], tuple[torch.Tensor, torch.Tensor, "torch.Tensor | None"]]


def q1_query_subset(path: Path, family: str, max_queries: int | None, seed: int = 0) -> list[int]:
    """A fixed, seeded subset of query indices (stratified only by being a uniform sample)."""
    from cel_ai.torch_data import QueryDataset

    n = len(QueryDataset(path, family=family))  # type: ignore[arg-type]
    idx = np.arange(n)
    if max_queries is not None and n > max_queries:
        idx = np.sort(np.random.default_rng(seed).choice(n, max_queries, replace=False))
    return idx.tolist()


@torch.no_grad()
def evaluate_q1(
    path: Path,
    family: str,
    methods: dict[str, Q1Method],
    device: torch.device,
    max_queries: int | None = 512,
    k: int = 4,
    batch_size: int = 64,
    seed: int = 0,
) -> dict[str, Any]:
    """Q1 accuracy per method, grouped by N bucket, deterministic/stochastic and true regime.

    Each method maps a device batch to (state uint8 [B,H,W], probs [B,C,H,W], ant [B,3] or None).
    Deterministic rules: cell accuracy, exact-grid accuracy (+ ant / full for Langton).
    Stochastic rules: NLL of the realised oracle state under the predicted
    per-cell probabilities (smoothed with PROB_EPS), Brier score, expected-count
    error vs the realised counts, and cell accuracy of the most likely state.
    Also records each method's wall time per query.
    """
    import time

    from torch.utils.data import Subset

    from cel_ai.torch_data import QueryDataset

    ds = QueryDataset(path, family=family, k_range=(k, k))  # type: ignore[arg-type]
    idx = q1_query_subset(path, family, max_queries, seed)
    loader = DataLoader(Subset(ds, idx), batch_size=batch_size)
    split = load_split(path)
    pre = "lt_" if family == "agent" else ""
    regimes = split.arrays[pre + "q5_regime"]
    per: dict[str, dict[str, list[np.ndarray]]] = {m: defaultdict(list) for m in methods}
    meta: dict[str, list[np.ndarray]] = defaultdict(list)
    timing: dict[str, float] = defaultdict(float)
    seen = 0
    for cpu in loader:
        b = {kk: v.to(device) for kk, v in cpu.items()}
        true = cpu["state_n"].long()
        ns = cpu["num_states"]
        stoch = cpu["stochastic"].numpy()
        meta["n"].append(cpu["n"].numpy())
        meta["far"].append(cpu["far"].numpy())
        meta["stoch"].append(stoch)
        meta["rule_idx"].append(cpu["rule_idx"].numpy())
        qidx = np.asarray(idx)[seen : seen + len(cpu["n"])]
        seen += len(cpu["n"])
        meta["regime"].append(regimes[ds.a["q_traj"][qidx]])
        for name, fn in methods.items():
            t0 = time.perf_counter()
            state, probs, ant = fn(b)
            if device.type == "mps":
                torch.mps.synchronize()
            timing[name] += time.perf_counter() - t0
            state = state.cpu().long()
            probs = probs.float().cpu()
            ok = state == true
            r = per[name]
            r["cell"].append(ok.flatten(1).float().mean(1).numpy())
            r["grid"].append(ok.flatten(1).all(1).numpy())
            if family == "agent" and ant is not None:
                aok = (ant.cpu() == cpu["ant_n"]).all(1).numpy()
                r["ant"].append(aok)
                r["full"].append(aok & ok.flatten(1).all(1).numpy())
            # smoothed probabilities over the valid states
            c = probs.shape[1]
            valid = (torch.arange(c)[None, :] < ns[:, None]).float()[:, :, None, None]
            pv = probs * valid
            pv = pv / pv.sum(1, keepdim=True).clamp(min=1e-12)
            ps = (1 - PROB_EPS) * pv + PROB_EPS * valid / ns.view(-1, 1, 1, 1).float()
            p_true = ps.gather(1, true.unsqueeze(1)).squeeze(1)
            r["nll"].append((-torch.log(p_true)).flatten(1).mean(1).numpy())
            oh = F.one_hot(true, c).permute(0, 3, 1, 2).float()
            r["brier"].append(((pv - oh) ** 2 * valid).sum(1).flatten(1).mean(1).numpy())
            exp_counts = pv.sum((2, 3))
            r["count_err"].append(((exp_counts - cpu["counts"][:, :c].float()).abs() * valid[:, :, 0, 0]).sum(1).div(ns.float()).numpy())
    m = {kk: np.concatenate(v) for kk, v in meta.items()}
    rows = {name: {kk: np.concatenate(v) for kk, v in r.items()} for name, r in per.items()}
    buckets = n_bucket(m["n"], m["far"])
    stoch = m["stoch"].astype(bool)
    groups: dict[str, np.ndarray] = {"all": np.ones(len(buckets), bool), "deterministic": ~stoch, "stochastic": stoch}
    for bk in N_BUCKETS:
        groups[f"N={bk}"] = buckets == bk
        groups[f"N={bk}|deterministic"] = (buckets == bk) & ~stoch
        groups[f"N={bk}|stochastic"] = (buckets == bk) & stoch
    for ri, rn in enumerate(REGIMES):
        groups[f"regime={rn}"] = m["regime"] == ri

    def summarise(r: dict[str, np.ndarray], g: np.ndarray) -> dict[str, Any]:
        out: dict[str, Any] = {"n": int(g.sum())}
        det = g & ~stoch
        st = g & stoch
        if det.any():
            out["det_cell_acc"] = float(r["cell"][det].mean())
            out["det_grid_acc"] = float(r["grid"][det].mean())
            if "ant" in r:
                out["ant_acc"] = float(r["ant"][det].mean())
                out["full_acc"] = float(r["full"][det].mean())
        if st.any():
            out["stoch_nll"] = float(r["nll"][st].mean())
            out["stoch_brier"] = float(r["brier"][st].mean())
            out["stoch_count_err"] = float(r["count_err"][st].mean())
            out["stoch_cell_acc"] = float(r["cell"][st].mean())
        return out

    res: dict[str, Any] = {"n_queries": len(buckets), "k": k, "methods": {}}
    for name, r in rows.items():
        res["methods"][name] = {gn: summarise(r, g) for gn, g in groups.items() if g.any()}
        res["methods"][name]["seconds_per_query"] = timing[name] / max(1, len(buckets))
    return res


def q1_table(res: dict[str, Any], metric: str = "det_cell_acc") -> str:
    """Plain-text accuracy-vs-N table (rows = methods, columns = N buckets)."""
    cols = ["all"] + [f"N={b}" for b in N_BUCKETS]
    lines = [f"{metric:<16}" + "".join(f"{c:>12}" for c in cols)]
    for name, g in res["methods"].items():
        vals = []
        for c in cols:
            v = g.get(c, {}).get(metric)
            vals.append(f"{v:12.4f}" if v is not None else f"{'-':>12}")
        lines.append(f"{name:<16}" + "".join(vals))
    return "\n".join(lines)


# ------------------------------------------------------------------ Q4 (counts)


@torch.no_grad()
def evaluate_counts(
    path: Path,
    family: str,
    model: torch.nn.Module,
    pipeline: Any,
    device: torch.device,
    max_queries: int | None = 512,
    k: int = 4,
    batch_size: int = 64,
    seed: int = 0,
) -> dict[str, Any]:
    """Q4 errors for gated / CountsNet / Q1-pipeline / last-warmup-frame counts.

    mae_cells: mean over valid states of |pred - true| (cells); rel_err: mean over
    valid states of |pred - true| / max(true, 1); tv: total-variation distance of
    the proportions. Grouped by all / deterministic / stochastic / N bucket, plus
    the per-state MAE (state index -> MAE) on ``all``.
    """
    from torch.utils.data import Subset

    from cel_ai.models.counts import CountsQueryDataset
    from cel_ai.q4 import predict_counts

    ds = CountsQueryDataset(path, family=family, k_range=(k, k))  # type: ignore[arg-type]
    idx = q1_query_subset(path, family, max_queries, seed)
    rows: dict[str, list[np.ndarray]] = defaultdict(list)
    meta: dict[str, list[np.ndarray]] = defaultdict(list)
    for cpu in DataLoader(Subset(ds, idx), batch_size=batch_size):
        res = predict_counts(model, pipeline, cpu)
        true = cpu["counts"].float()
        ns = cpu["num_states"]
        valid = (torch.arange(true.shape[1])[None] < ns[:, None]).float()
        ar = torch.arange(len(ns))
        last = cpu["frames"][ar, cpu["k"] - 1].long()
        last_counts = F.one_hot(last, true.shape[1]).sum((1, 2)).float()
        hw = float(last[0].numel())
        preds = {
            "gated": res.counts.cpu(),
            "counts_net": res.counts_net.cpu(),
            "q1_pipeline": res.counts_pipeline.cpu(),
            "last_frame": last_counts,
        }
        for name, pr in preds.items():
            err = (pr - true).abs() * valid
            rows[f"{name}.mae"].append((err.sum(1) / ns).numpy())
            rows[f"{name}.rel"].append(((err / true.clamp(min=1)).sum(1) / ns).numpy())
            rows[f"{name}.tv"].append((0.5 * err.sum(1) / hw).numpy())
            rows[f"{name}.per_state"].append(torch.where(valid > 0, err, torch.nan).numpy())
        rows["gate"].append(res.gate.cpu().numpy())
        meta["n"].append(cpu["n"].numpy())
        meta["far"].append(cpu["far"].numpy())
        meta["stoch"].append(cpu["stochastic"].numpy())
    r = {kk: np.concatenate(v) for kk, v in rows.items()}
    m = {kk: np.concatenate(v) for kk, v in meta.items()}
    stoch = m["stoch"].astype(bool)
    buckets = n_bucket(m["n"], m["far"])
    groups = {"all": np.ones(len(stoch), bool), "deterministic": ~stoch, "stochastic": stoch}
    for bk in N_BUCKETS:
        groups[f"N={bk}"] = buckets == bk
    out: dict[str, Any] = {"n_queries": len(stoch), "k": k, "methods": {}}
    for name in ("gated", "counts_net", "q1_pipeline", "last_frame"):
        res_m: dict[str, Any] = {}
        for gn, g in groups.items():
            if g.any():
                res_m[gn] = {
                    "n": int(g.sum()),
                    "mae_cells": float(r[f"{name}.mae"][g].mean()),
                    "rel_err": float(r[f"{name}.rel"][g].mean()),
                    "tv": float(r[f"{name}.tv"][g].mean()),
                }
        ps = r[f"{name}.per_state"]
        with np.errstate(invalid="ignore"):
            col = np.nanmean(ps, axis=0)
        res_m["per_state_mae"] = {str(i): float(v) for i, v in enumerate(col) if np.isfinite(v)}
        out["methods"][name] = res_m
    out["mean_gate"] = {gn: float(r["gate"][g].mean()) for gn, g in groups.items() if g.any()}
    return out


# ------------------------------------------------------------------ Q3 (occurrence)


def auroc(y: np.ndarray, score: np.ndarray) -> float | None:
    """Rank-based AUROC (ties averaged); None if only one class is present."""
    y = np.asarray(y, bool)
    if y.all() or not y.any():
        return None
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    s = np.asarray(score)[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def balanced_accuracy(y: np.ndarray, p: np.ndarray) -> float | None:
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    parts = [float((p[y] == y[y]).mean())] if y.any() else []
    parts += [float((p[~y] == y[~y]).mean())] if (~y).any() else []
    return float(np.mean(parts)) if parts else None


def q3_metrics(r: dict[str, np.ndarray], g: np.ndarray) -> dict[str, Any]:
    y, pf, ps, th, tt = r["true_found"][g], r["pred_found"][g], r["p_found"][g], r["true_t"][g], r["pred_t"][g]
    out: dict[str, Any] = {
        "n": int(g.sum()),
        "found_rate": float(y.mean()),
        "acc": float((y == pf).mean()),
        "balanced_acc": balanced_accuracy(y, pf),
        "f1": f1_binary(y, pf),
        "auroc": auroc(y, ps),
    }
    both = y & pf
    if both.any():
        out["t_hit_mae"] = float(np.abs(th[both] - tt[both]).mean())
        out["t_hit_exact"] = float((th[both] == tt[both]).mean())
    if "unsure" in r:
        out["unsure_rate"] = float(r["unsure"][g].mean())
    return out


@torch.no_grad()
def evaluate_q3(
    path: Path,
    family: str,
    pipeline: Any,
    device: torch.device,
    max_queries: int | None = 1024,
    k: int = 4,
    batch_size: int = 64,
    seed: int = 0,
    mc_samples: int = 8,
) -> dict[str, Any]:
    """Q3 for the rollout matcher and a warmup-only baseline, per pattern kind x det/stoch."""
    import time

    from torch.utils.data import Subset

    from cel_ai.dataset import PATTERN_KINDS
    from cel_ai.q3 import rollout_occurs_batch
    from cel_ai.torch_data import PatternDataset
    from cel_core.oracle import AutomataOracle

    ds = PatternDataset(path, family=family, k_range=(k, k))  # type: ignore[arg-type]
    n_all = len(ds)
    idx = np.arange(n_all)
    if max_queries is not None and n_all > max_queries:
        idx = np.sort(np.random.default_rng(seed).choice(n_all, max_queries, replace=False))
    rows: dict[str, list[np.ndarray]] = defaultdict(list)
    base: dict[str, list[np.ndarray]] = defaultdict(list)
    seconds = 0.0
    for cpu in DataLoader(Subset(ds, idx.tolist()), batch_size=batch_size):
        t0 = time.perf_counter()
        res = rollout_occurs_batch(pipeline, cpu, mc_samples=mc_samples)
        seconds += time.perf_counter() - t0
        tf, tt = cpu["found"].numpy(), cpu["t_hit"].numpy()
        common = {"true_found": tf, "true_t": tt, "kind": cpu["pattern_kind"].numpy(), "stoch": cpu["stochastic"].numpy()}
        for kk, v in common.items():
            rows[kk].append(v)
            base[kk].append(v)
        rows["pred_found"].append(res["found"])
        rows["p_found"].append(res["p_found"])
        rows["pred_t"].append(res["t_hit"])
        rows["unsure"].append(res["unsure"])
        # warmup-only baseline: found iff P is in a given warmup frame (t <= N)
        fr = cpu["frames"].numpy()
        pats = cpu["pattern"].numpy().astype(np.int16)
        bnd_wrap = (cpu["boundary"] == 0).numpy() if "boundary" in cpu else np.ones(len(tf), bool)
        bf, bt = np.zeros(len(tf), bool), np.full(len(tf), -1)
        for i in range(len(tf)):
            for t in range(min(int(cpu["k"][i]), int(cpu["n"][i]) + 1)):
                if AutomataOracle._match(fr[i, t], pats[i], False, bool(bnd_wrap[i])):
                    bf[i], bt[i] = True, t
                    break
        base["pred_found"].append(bf)
        base["p_found"].append(bf.astype(float))
        base["pred_t"].append(bt)
    r = {kk: np.concatenate(v) for kk, v in rows.items()}
    bb = {kk: np.concatenate(v) for kk, v in base.items()}
    stoch = r["stoch"].astype(bool)
    groups: dict[str, np.ndarray] = {"all": np.ones(len(stoch), bool), "deterministic": ~stoch, "stochastic": stoch}
    for ki, kn in enumerate(PATTERN_KINDS):
        m = r["kind"] == ki
        groups[f"kind={kn}"] = m
        groups[f"kind={kn}|deterministic"] = m & ~stoch
        groups[f"kind={kn}|stochastic"] = m & stoch
    groups = {kk: v for kk, v in groups.items() if v.any()}
    return {
        "n_queries": len(stoch),
        "k": k,
        "mc_samples": mc_samples,
        "seconds_per_query": seconds / max(1, len(stoch)),
        "methods": {
            "rollout_matcher": {gn: q3_metrics(r, g) for gn, g in groups.items()},
            "warmup_only": {gn: q3_metrics(bb, g) for gn, g in groups.items()},
        },
    }


__all__ = [
    "collect_dynamics",
    "confusion",
    "dynamics_baselines",
    "dynamics_metrics",
    "evaluate_counts",
    "evaluate_q1",
    "evaluate_q3",
    "auroc",
    "balanced_accuracy",
    "n_bucket",
    "q1_table",
    "f1_binary",
    "grouped",
    "macro_f1",
    "standard_groups",
]

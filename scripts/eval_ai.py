"""Lab 11 evaluation report (step 10): reports/lab11/metrics.json, tables.md and plots.

    .venv/bin/python scripts/eval_ai.py --data data/datasets/lab11_v2 --models models --out reports/lab11

Collects the per-model metrics written by the training scripts (stepper,
dynamics, jump, counts) and runs the pipeline-level evaluations:

- Q1: rollout pipeline vs JumpNet vs copy-last, accuracy vs N bucket, per split and family
- Q3: rollout matcher vs warmup-only baseline, per pattern kind
- Q4: Q1-pipeline counts (the AIAnswerer answer) vs gated vs CountsNet vs last frame
- Q2/Q5: dynamics model vs majority / median-T / warmup-hash baselines (from dynamics metrics)
- timing: AI pipeline vs oracle wall time as N grows

Plots (PNG): q1_acc_vs_n, time_vs_n, regime_confusion, T_scatter, q3_by_kind,
stepper_breakdown, q1_failures. Everything the report quotes is in metrics.json;
tables.md renders the main tables from it.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

from cel_ai.dataset import PATTERN_KINDS, REGIMES  # noqa: E402
from cel_ai.evaluation import N_BUCKETS, collect_dynamics, evaluate_counts, evaluate_q1, evaluate_q3, q1_query_subset  # noqa: E402
from cel_ai.models.counts import CountsModel  # noqa: E402
from cel_ai.models.jump import JumpNet  # noqa: E402
from cel_ai.q1 import Q1Pipeline  # noqa: E402
from cel_ai.torch_data import QueryDataset, load_split  # noqa: E402
from cel_ai.utils import get_device, git_commit, load_checkpoint  # noqa: E402
from cel_core.engine import SimulationEngine  # noqa: E402
from cel_core.oracle import AutomataOracle  # noqa: E402
from cel_core.types import Agent, Direction, WorldState  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("val", "test", "test_ood")
FAMILIES = {"clause": "clause", "agent": "langton"}

# colours (colour-blind-safe Okabe-Ito subset)
C_PIPE, C_JUMP, C_COPY, C_ORACLE = "#0072B2", "#D55E00", "#999999", "#009E73"


def load_json(p: Path) -> dict[str, Any] | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def strip(d: Any, drop: tuple[str, ...] = ("history",)) -> Any:
    if isinstance(d, dict):
        return {k: strip(v, drop) for k, v in d.items() if k not in drop}
    return d


# ------------------------------------------------------------------ methods


def build_methods(fam: str, models: Path, device: torch.device) -> tuple[dict[str, Any], Q1Pipeline]:
    import importlib.util

    spec = importlib.util.spec_from_file_location("train_jump", ROOT / "scripts" / "train_jump.py")
    tj = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(tj)  # type: ignore[union-attr]
    pipe = Q1Pipeline.load(models, family=fam, device=device)
    methods: dict[str, Any] = {"pipeline": tj.pipeline_method(pipe)}
    # ablation: trust the dynamics model's cycle without the stepper check
    raw = Q1Pipeline(pipe.stepper, pipe.dynamics, family=fam, device=device, verify_cycles=False)
    methods["pipeline_no_check"] = tj.pipeline_method(raw)
    jp = models / ("jump.pt" if fam == "clause" else "jump_langton.pt")
    if jp.exists():
        jm, _ = load_checkpoint(jp, JumpNet, device=device)
        methods["jump"] = tj.jump_method(jm)
    methods["copy_last"] = tj.copy_last_method
    return methods, pipe


# ------------------------------------------------------------------ timing


def time_vs_n(pipe: Q1Pipeline, fam: str, data: Path, ns: list[int], n_traj: int = 4) -> dict[str, Any]:
    """Wall time of one AI Q1 answer vs one oracle `state_at(N)` from S_0, on test trajectories."""
    split = load_split(data / "test.npz")
    pre = "lt_" if fam == "agent" else ""
    a = split.arrays
    trajs = a[pre + "traj"]
    rid = a[pre + "rule_idx"]
    det = ~a["rule_stochastic"][rid].astype(bool)
    has = a[pre + "q5_has_cycle"].astype(bool)
    sel = det & has if (det & has).any() else det  # Langton test has no periodic trajectories
    pick = np.nonzero(sel)[0][:: max(1, int(sel.sum()) // n_traj)][:n_traj]
    ds = QueryDataset(data / "test.npz", family=fam, k_range=(4, 4))  # type: ignore[arg-type]
    out: dict[str, Any] = {"n": ns, "ai_s": [], "oracle_s": [], "trajectories": [int(j) for j in pick]}
    for n in ns:
        ai_t, or_t = [], []
        for j in pick:
            q = int(np.nonzero(ds.a["q_traj"] == j)[0][0])
            item = ds[q]
            item["n"] = torch.tensor(n)
            batch = {k: v.unsqueeze(0) for k, v in item.items()}
            pipe.predict_batch(batch)  # warm-up
            t0 = time.perf_counter()
            pipe.predict_batch(batch)
            if pipe.device.type == "mps":
                torch.mps.synchronize()
            ai_t.append(time.perf_counter() - t0)
            spec = split.spec(int(rid[j]))
            agents = []
            if fam == "agent":
                y, x, d = (int(v) for v in a["lt_ant_traj"][j, 0])
                agents = [Agent(y=y, x=x, direction=Direction(d))]
            init = WorldState(grid=trajs[j, 0], agents=agents)
            t0 = time.perf_counter()
            AutomataOracle(SimulationEngine(spec, init, store_history=False)).state_at(n)
            or_t.append(time.perf_counter() - t0)
        out["ai_s"].append(float(np.median(ai_t)))
        out["oracle_s"].append(float(np.median(or_t)))
    return out


# ------------------------------------------------------------------ failure gallery


@torch.no_grad()
def failure_gallery(pipe: Q1Pipeline, data: Path, out_png: Path, n_show: int = 10, max_queries: int = 512) -> list[dict[str, Any]]:
    ds = QueryDataset(data / "test.npz", family="clause", k_range=(4, 4))
    idx = q1_query_subset(data / "test.npz", "clause", max_queries)
    scored: list[tuple[float, int, np.ndarray, np.ndarray, np.ndarray]] = []
    for start in range(0, len(idx), 64):
        sub = idx[start : start + 64]
        cpu = next(iter(DataLoader(Subset(ds, sub), batch_size=len(sub))))
        det = ~cpu["stochastic"]
        if not det.any():
            continue
        res = pipe.predict_batch(cpu)
        pred = res.state.cpu().numpy()
        true = cpu["state_n"].numpy()
        for i in np.nonzero(det.numpy())[0]:
            acc = float((pred[i] == true[i]).mean())
            last = cpu["frames"][i, int(cpu["k"][i]) - 1].numpy()
            scored.append((acc, sub[i], last, pred[i], true[i]))
    scored.sort(key=lambda t: t[0])
    worst = scored[:n_show]
    split = load_split(data / "test.npz")
    fig, axes = plt.subplots(len(worst), 4, figsize=(8, 2 * len(worst)))
    info = []
    for r, (acc, q, last, pred, true) in enumerate(worst):
        j = int(ds.a["q_traj"][q])
        ridx = int(ds.a["rule_idx"][j])
        n = int(ds.a["q_n"][q])
        rule_id = str(split.arrays["rule_ids"][ridx])
        info.append({"query": int(q), "rule_id": rule_id, "n": n, "cell_acc": acc, "bucket": str(split.arrays["rule_bucket"][ridx])})
        vmax = max(int(true.max()), int(pred.max()), 1)
        for c, (img, title) in enumerate([(last, "S_3 (input)"), (pred, "AI S_N"), (true, "oracle S_N"), (pred != true, "wrong cells")]):
            ax = axes[r, c] if len(worst) > 1 else axes[c]
            ax.imshow(img, cmap="gray_r" if c == 3 else "viridis", vmin=0, vmax=1 if c == 3 else vmax, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=9)
        (axes[r, 0] if len(worst) > 1 else axes[0]).set_ylabel(f"{rule_id}\nN={n} acc={acc:.2f}", fontsize=7)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    return info


# ------------------------------------------------------------------ plots


def plot_q1_vs_n(q1: dict[str, Any], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, (fam, metric, label) in zip(axes, [("clause", "det_cell_acc", "clause family, deterministic rules"), ("agent", "full_acc", "Langton (grid + ant exact)")]):
        res = q1.get(fam, {}).get("test")
        if not res:
            ax.set_visible(False)
            continue
        x = np.arange(len(N_BUCKETS))
        for name, colour, ls in (("pipeline", C_PIPE, "-"), ("pipeline_no_check", C_PIPE, ":"), ("jump", C_JUMP, "-"), ("copy_last", C_COPY, "-")):
            g = res["methods"].get(name)
            if g is None:
                continue
            ys = [g.get(f"N={b}", {}).get(metric, np.nan) for b in N_BUCKETS]
            ax.plot(x, ys, marker="o", color=colour, label=name, linewidth=2, linestyle=ls)
        ax.set_xticks(x, N_BUCKETS)
        ax.set_xlabel("N bucket (far = N > 1024)")
        ax.set_ylabel(metric.replace("_", " "))
        ax.set_ylim(0, 1.02)
        ax.set_title(f"Q1 test: {label}", fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_time(timing: dict[str, Any], out: Path) -> None:
    fig, axes = plt.subplots(1, len(timing), figsize=(5 * len(timing), 3.6))
    axes = np.atleast_1d(axes)
    for ax, (fam, t) in zip(axes, timing.items()):
        ax.loglog(t["n"], t["ai_s"], marker="o", color=C_PIPE, label="AI pipeline", linewidth=2)
        ax.loglog(t["n"], t["oracle_s"], marker="s", color=C_ORACLE, label="oracle (fast-forward)", linewidth=2)
        ax.set_xlabel("N")
        ax.set_ylabel("seconds per answer (median)")
        ax.set_title(f"Q1 time vs N ({FAMILIES[fam]})", fontsize=10)
        ax.grid(alpha=0.3, which="both")
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_confusion(conf: list[list[int]], out: Path) -> None:
    m = np.asarray(conf, float)
    norm = m / np.maximum(m.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    labels = ["fixed", "periodic", "no cycle", "stochastic"]
    ax.set_xticks(range(4), labels, rotation=30, fontsize=8)
    ax.set_yticks(range(4), labels, fontsize=8)
    for i in range(4):
        for j in range(4):
            if m[i, j]:
                ax.text(j, i, f"{int(m[i, j])}", ha="center", va="center", fontsize=8, color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("oracle")
    ax.set_title("Q5 regime, test split, k=4 (row-normalised)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_t_scatter(rows: dict[str, np.ndarray], out: Path) -> None:
    cyc = rows["has_cycle"].astype(bool)
    t_true = rows["true_T"][cyc]
    t_pred = np.expm1(np.clip(rows["raw_log_t"][cyc], 0, None))
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.scatter(t_true + 1, t_pred + 1, s=6, alpha=0.4, color=C_PIPE)
    lim = max(t_true.max(), t_pred.max()) + 2
    ax.plot([1, lim], [1, lim], color=C_COPY, linewidth=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("oracle T + 1")
    ax.set_ylabel("predicted T + 1")
    ax.set_title("Q5 transient, test split, k=4", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_q3(q3: dict[str, Any], out: Path) -> None:
    res = q3.get("clause", {}).get("test")
    if not res:
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    x = np.arange(len(PATTERN_KINDS))
    for off, (name, colour) in zip((-0.2, 0.2), (("rollout_matcher", C_PIPE), ("warmup_only", C_COPY))):
        g = res["methods"][name]
        ys = [g.get(f"kind={k}|deterministic", {}).get("acc", np.nan) for k in PATTERN_KINDS]
        ax.bar(x + off, ys, width=0.38, color=colour, label=name)
    ax.set_xticks(x, PATTERN_KINDS)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("accuracy (found / not found)")
    ax.set_title("Q3 test, deterministic clause rules, by pattern kind", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_stepper_breakdown(stepper: dict[str, Any], out: Path) -> None:
    ev = stepper["eval"]["test"]
    names = [k for k in ev if k.startswith(("kind=", "bucket=")) and "cell_acc" in ev[k]]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ys = [ev[k]["cell_acc"] for k in names]
    ax.barh(range(len(names)), ys, color=C_PIPE)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_xlim(min(ys) - 0.01, 1.0005)
    ax.set_xlabel("one-step cell accuracy (stochastic rules: vs the sampled next state)")
    ax.set_title("Clause stepper, test split (unseen rules)", fontsize=10)
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


# ------------------------------------------------------------------ tables


def fmt(v: Any, nd: int = 4) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def tables_md(m: dict[str, Any]) -> str:
    L: list[str] = []
    st = m["models"]["stepper_clause"]["eval"]
    L += ["## Q1 stepper (one step, unseen rules)", "", "| split | det cell acc | det exact grid | stoch NLL gap | stoch mean abs prob err | stoch TV |", "| --- | --- | --- | --- | --- | --- |"]
    for s in SPLITS:
        d, sto = st[s].get("deterministic", {}), st[s].get("stochastic", {})
        L.append(f"| {s} | {fmt(d.get('cell_acc'), 5)} | {fmt(d.get('grid_acc'))} | {fmt(sto.get('nll_gap'))} | {fmt(sto.get('prob_abs_err'))} | {fmt(sto.get('prob_tv'))} |")
    lt = m["models"].get("stepper_langton", {}).get("eval", {})
    if lt:
        L += ["", "| Langton split | cell acc | ant acc | exact (grid + ant) |", "| --- | --- | --- | --- |"]
        for s in SPLITS:
            a = lt[s]["all"]
            L.append(f"| {s} | {fmt(a.get('cell_acc'), 5)} | {fmt(a.get('ant_acc'))} | {fmt(a.get('full_acc'))} |")
    for fam, metric in (("clause", "det_cell_acc"), ("clause", "det_grid_acc"), ("clause", "stoch_nll"), ("agent", "full_acc")):
        res = m["q1"].get(fam, {}).get("test")
        if not res:
            continue
        L += ["", f"## Q1 for any N, test split, {FAMILIES[fam]}: `{metric}`", "", "| method | all | " + " | ".join(f"N={b}" for b in N_BUCKETS) + " | s/query |", "| --- " * (len(N_BUCKETS) + 3) + "|"]
        for name, g in res["methods"].items():
            vals = [fmt(g.get("all", {}).get(metric))] + [fmt(g.get(f"N={b}", {}).get(metric)) for b in N_BUCKETS]
            L.append(f"| {name} | " + " | ".join(vals) + f" | {fmt(g.get('seconds_per_query'), 4)} |")
    for fam in ("clause", "agent"):
        dyn = m["models"].get("dynamics" if fam == "clause" else "dynamics_langton")
        if not dyn:
            continue
        L += ["", f"## Q2 + Q5 dynamics ({FAMILIES[fam]}), k=4", "", "| split | method | regime macro-F1 | regime acc | period top-1 | T MAE (log) | T MAE | stable F1 | t_stable MAE |", "| --- " * 9 + "|"]
        for s in SPLITS:
            rows = [("model", dyn["eval"][s]["k=4"].get("all", {}))]
            rows += [(n, v.get("all", {})) for n, v in dyn["baselines"][s]["k=4"].items() if n != "median_T"]
            for name, a in rows:
                L.append(f"| {s} | {name} | {fmt(a.get('regime_macro_f1'))} | {fmt(a.get('regime_acc'))} | {fmt(a.get('period_top1'))} | {fmt(a.get('T_mae_log'))} | {fmt(a.get('T_mae'), 1)} | {fmt(a.get('stable_f1'))} | {fmt(a.get('t_stable_mae'), 2)} |")
        L += ["", f"Stratified by cycle inside the warmup (test, k=4, {FAMILIES[fam]}):", "", "| group | n | regime macro-F1 | T MAE (log) |", "| --- | --- | --- | --- |"]
        for gname in ("cycle_in_warmup=yes", "cycle_in_warmup=no"):
            a = dyn["eval"]["test"]["k=4"].get(gname)
            if a:
                L.append(f"| {gname} | {a['n']} | {fmt(a.get('regime_macro_f1'))} | {fmt(a.get('T_mae_log'))} |")
        a1 = dyn["eval"]["test"]["k=1"]["all"]
        L.append(f"| k=1 (single initial state), all | {a1['n']} | {fmt(a1.get('regime_macro_f1'))} | {fmt(a1.get('T_mae_log'))} |")
    for fam in ("clause", "agent"):
        q4 = m.get("q4", {}).get(fam)
        if not q4:
            continue
        L += ["", f"## Q4 counts ({FAMILIES[fam]}), MAE in cells per state / relative error (Q1 pipeline = the AIAnswerer answer)", "", "| split | gated | CountsNet | Q1 pipeline | last frame |", "| --- | --- | --- | --- | --- |"]
        for s in SPLITS:
            ms = q4[s]["methods"]
            L.append(f"| {s} | " + " | ".join(f"{fmt(ms[n]['all']['mae_cells'], 2)} / {fmt(ms[n]['all']['rel_err'], 3)}" for n in ("gated", "counts_net", "q1_pipeline", "last_frame")) + " |")
    for fam in ("clause", "agent"):
        res = m["q3"].get(fam, {}).get("test")
        if not res:
            continue
        L += ["", f"## Q3 occurrence, test split ({FAMILIES[fam]})", "", "| group | method | n | found rate | acc | balanced acc | AUROC | t_hit MAE |", "| --- " * 8 + "|"]
        groups = ["all", "deterministic", "stochastic"] + [f"kind={k}" for k in PATTERN_KINDS]
        for gname in groups:
            for name in ("rollout_matcher", "warmup_only"):
                a = res["methods"][name].get(gname)
                if a:
                    L.append(f"| {gname} | {name} | {a['n']} | {fmt(a['found_rate'], 3)} | {fmt(a['acc'], 3)} | {fmt(a.get('balanced_acc'), 3)} | {fmt(a.get('auroc'), 3)} | {fmt(a.get('t_hit_mae'), 2)} |")
    if m.get("timing"):
        L += ["", "## Q1 time vs N (median seconds per answer)", ""]
        for fam, t in m["timing"].items():
            L += [f"{FAMILIES[fam]}:", "", "| N | " + " | ".join(str(n) for n in t["n"]) + " |", "| --- " * (len(t["n"]) + 1) + "|"]
            L.append("| AI | " + " | ".join(f"{v:.4f}" for v in t["ai_s"]) + " |")
            L.append("| oracle | " + " | ".join(f"{v:.4f}" for v in t["oracle_s"]) + " |")
            L.append("")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "datasets" / "lab11_v2")
    ap.add_argument("--models", type=Path, default=ROOT / "models")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "lab11")
    ap.add_argument("--q1-queries", type=int, default=512)
    ap.add_argument("--q3-queries", type=int, default=512)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = get_device(args.device)
    t_start = time.perf_counter()

    m: dict[str, Any] = {"git_commit": git_commit(), "dataset": str(args.data.name), "models": {}, "q1": {}, "q3": {}, "q4": {}, "timing": {}}
    for name in ("stepper_clause", "stepper_langton", "dynamics", "dynamics_langton", "jump", "jump_langton", "counts", "counts_langton"):
        j = load_json(args.models / f"{name}.metrics.json")
        if j is not None:
            m["models"][name] = strip(j)
            m["models"][name]["training_curve"] = j.get("history", [])
    print(f"loaded metrics for {list(m['models'])}")

    for fam in ("clause", "agent"):
        if fam == "agent" and not (args.models / "dynamics_langton.pt").exists():
            continue
        methods, pipe = build_methods(fam, args.models, device)
        m["q1"][fam], m["q3"][fam], m["q4"][fam] = {}, {}, {}
        cp = args.models / ("counts.pt" if fam == "clause" else "counts_langton.pt")
        counts_model = load_checkpoint(cp, CountsModel, device=device)[0].eval() if cp.exists() else None
        nq = args.q1_queries if fam == "clause" else args.q1_queries // 2
        for split in SPLITS:
            t0 = time.perf_counter()
            m["q1"][fam][split] = evaluate_q1(args.data / f"{split}.npz", fam, methods, device, max_queries=nq)
            print(f"Q1 {fam} {split}: {time.perf_counter() - t0:.0f}s", flush=True)
            t0 = time.perf_counter()
            m["q3"][fam][split] = evaluate_q3(args.data / f"{split}.npz", fam, pipe, device, max_queries=args.q3_queries if fam == "clause" else args.q3_queries // 2)
            print(f"Q3 {fam} {split}: {time.perf_counter() - t0:.0f}s", flush=True)
            if counts_model is not None:
                t0 = time.perf_counter()
                m["q4"][fam][split] = evaluate_counts(args.data / f"{split}.npz", fam, counts_model, pipe, device, max_queries=nq)
                print(f"Q4 {fam} {split}: {time.perf_counter() - t0:.0f}s", flush=True)
            (args.out / "metrics.partial.json").write_text(json.dumps(m, indent=1, default=float), encoding="utf-8")
            if device.type == "mps":
                torch.mps.empty_cache()
        m["timing"][fam] = time_vs_n(pipe, fam, args.data, [1, 10, 100, 1000, 10_000, 100_000, 1_000_000])
        print(f"timing {fam}: {m['timing'][fam]}", flush=True)
        if fam == "clause":
            rows, _ = collect_dynamics(pipe.dynamics, args.data / "test.npz", "clause", device, k=4)
            plot_t_scatter(rows, args.out / "T_scatter.png")
            m["failures"] = failure_gallery(pipe, args.data, args.out / "q1_failures.png", max_queries=args.q1_queries)

    if "dynamics" in m["models"]:
        plot_confusion(m["models"]["dynamics"]["eval"]["test"]["k=4"]["all"]["confusion"], args.out / "regime_confusion.png")
    plot_q1_vs_n(m["q1"], args.out / "q1_acc_vs_n.png")
    plot_time(m["timing"], args.out / "time_vs_n.png")
    plot_q3(m["q3"], args.out / "q3_by_kind.png")
    if "stepper_clause" in m["models"]:
        plot_stepper_breakdown(m["models"]["stepper_clause"], args.out / "stepper_breakdown.png")
    m["eval_minutes"] = (time.perf_counter() - t_start) / 60
    (args.out / "metrics.json").write_text(json.dumps(m, indent=1, default=float), encoding="utf-8")
    (args.out / "tables.md").write_text(tables_md(m), encoding="utf-8")
    (args.out / "metrics.partial.json").unlink(missing_ok=True)
    print(f"wrote {args.out}/metrics.json, tables.md and plots in {m['eval_minutes']:.1f} min")


if __name__ == "__main__":
    main()

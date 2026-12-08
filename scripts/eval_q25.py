"""Q2 / Q5 accuracy as the AIAnswerer verdict scores it, DynamicsNet alone vs refined.

Exact-match accuracy per trajectory: Q5 needs regime, T and L equal to the
oracle's; Q2 needs `reached` and the step equal (stochastic rules: `reached`
only, as in `AIAnswerer._verdict`). "model" is `DynamicsNet.predict`;
"refined" is `cel_ai.q5.refine_dynamics` (model-proposed lags checked on the
stepper rollout). Writes reports/lab11/q25.json and q25.md.

    .venv/bin/python scripts/eval_q25.py [--splits test test_ood] [--k 1 4] [--top-k 5]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from cel_ai.q1 import Q1Pipeline
from cel_ai.q5 import DEFAULT_TOP_K, refine_dynamics
from cel_ai.torch_data import TrajectoryDataset

R_NO_CYCLE = 2


def score(regime, has, T, L, stable, t_stable, b) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: ANN001
    hz = b["horizon"]
    late = has & (T + L > hz)  # AIAnswerer: a cycle closing after max_steps is "no cycle"
    regime = torch.where(late, torch.full_like(regime, R_NO_CYCLE), regime)
    has = has & ~late
    q5 = (regime == b["regime"]) & (~has | ((T == b["T"]) & (L == b["L"])))
    reached = stable & (t_stable >= 0) & (t_stable <= hz)
    st = b["stable"]
    q2 = torch.where(b["stochastic"].bool(), reached == st, (reached == st) & (~st | (t_stable == b["t_stable"])))
    return q5, q2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/datasets/lab11_v2")
    ap.add_argument("--models", default="models")
    ap.add_argument("--splits", nargs="+", default=["val", "test", "test_ood"])
    ap.add_argument("--k", nargs="+", type=int, default=[1, 4])
    ap.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    ap.add_argument("--out", default="reports/lab11")
    args = ap.parse_args()

    rows = []
    for fam, pf in (("clause", "clause"), ("agent", "langton")):
        pipe = Q1Pipeline.load(args.models, family=pf)
        for split in args.splits:
            for k in args.k:
                ds = TrajectoryDataset(f"{args.data}/{split}.npz", family=fam, k_range=(k, k))
                acc = {key: 0 for key in ("n", "det", "m5", "m2", "r5", "r2", "m5d", "m2d", "r5d", "r2d")}
                t0 = time.perf_counter()
                for b in DataLoader(ds, batch_size=128):
                    a = refine_dynamics(pipe, b, b["horizon"], args.top_k)
                    c = lambda x: x.cpu()  # noqa: E731
                    m5, m2 = score(c(a.model_regime), c(a.model_regime) <= 1, c(a.model_T), c(a.model_L), *_model_q2(pipe, b), b)
                    r5, r2 = score(c(a.regime), c(a.has_cycle), c(a.T), c(a.L), c(a.stable), c(a.t_stable), b)
                    det = ~b["stochastic"].bool()
                    acc["n"] += len(det)
                    acc["det"] += int(det.sum())
                    for name, v in (("m5", m5), ("m2", m2), ("r5", r5), ("r2", r2)):
                        acc[name] += int(v.sum())
                        acc[name + "d"] += int((v & det).sum())
                secs = time.perf_counter() - t0
                n, d = acc["n"], max(acc["det"], 1)
                row = {
                    "family": fam, "split": split, "k": k, "n": n, "n_det": acc["det"],
                    "q5_model": acc["m5"] / n, "q5_refined": acc["r5"] / n,
                    "q5_model_det": acc["m5d"] / d, "q5_refined_det": acc["r5d"] / d,
                    "q2_model": acc["m2"] / n, "q2_refined": acc["r2"] / n,
                    "q2_model_det": acc["m2d"] / d, "q2_refined_det": acc["r2d"] / d,
                    "seconds_per_item": secs / n,
                }
                rows.append(row)
                print(json.dumps(row), flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "q25.json").write_text(json.dumps({"top_k": args.top_k, "rows": rows}, indent=2))
    lines = [
        f"## Q2 / Q5 exact-match accuracy (AIAnswerer verdict), DynamicsNet alone vs refined (top_k={args.top_k})",
        "",
        "| family | split | k | n | Q5 model | Q5 refined | Q5 det model | Q5 det refined | Q2 model | Q2 refined | Q2 det model | Q2 det refined | s/item |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['family']} | {r['split']} | {r['k']} | {r['n']} | {r['q5_model']:.3f} | {r['q5_refined']:.3f} | "
            f"{r['q5_model_det']:.3f} | {r['q5_refined_det']:.3f} | {r['q2_model']:.3f} | {r['q2_refined']:.3f} | "
            f"{r['q2_model_det']:.3f} | {r['q2_refined_det']:.3f} | {r['seconds_per_item']:.3f} |"
        )
    (out / "q25.md").write_text("\n".join(lines) + "\n")


def _model_q2(pipe, b) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: ANN001
    with torch.inference_mode():
        p = pipe.dynamics.predict({k: v.to(pipe.device) for k, v in b.items()})
    return p["stable"].cpu(), p["t_stable"].cpu()


if __name__ == "__main__":
    main()

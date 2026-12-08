"""Train the Q4 counts model (Lab 11 step 7): CountsNet, then the gate with the Q1 pipeline.

    .venv/bin/python scripts/train_counts.py --family clause --data data/datasets/lab11_v2 \
        --out models/counts.pt --epochs 25 --seed 0
    .venv/bin/python scripts/train_counts.py --family agent --out models/counts_langton.pt

1. CountsNet on `CountsQueryDataset` train queries (random k, `default_augment`),
   KL(true proportions || predicted), with the step-5 dynamics model frozen
   (its embedding and rule vector are inputs). Early stopping on val MAE.
2. The gate: the Q1 pipeline (`models/stepper_*.pt` + `models/dynamics*.pt`) is
   run once on `--gate-queries` train queries; the gate is fitted on those cached
   outputs to minimise the KL of the mixed proportions.
3. Evaluation on val / test / test_ood (`--eval-queries` each): gated, CountsNet
   alone, Q1-pipeline counts alone and last-warmup-frame counts.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from cel_ai.evaluation import evaluate_counts, q1_query_subset
from cel_ai.models.counts import CountsModel, CountsQueryDataset, gate_features
from cel_ai.models.dynamics import DynamicsNet
from cel_ai.q1 import Q1Pipeline
from cel_ai.q4 import counts_net_logp
from cel_ai.torch_data import default_augment
from cel_ai.utils import get_device, load_checkpoint, save_checkpoint, seed_everything

ROOT = Path(__file__).resolve().parents[1]


def kl_loss(logp: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    true = counts.float() / counts.sum(1, keepdim=True).float()
    return (true * (torch.log(true.clamp(min=1e-12)) - logp)).sum(1).mean()


@torch.no_grad()
def val_mae(model: CountsModel, dyn: DynamicsNet, path: Path, fam: str, device: torch.device, n_items: int = 2048) -> float:
    model.eval()
    ds = CountsQueryDataset(path, family=fam, k_range=(4, 4))  # type: ignore[arg-type]
    idx = np.linspace(0, len(ds) - 1, min(n_items, len(ds))).astype(int).tolist()
    errs = []
    for cpu in DataLoader(Subset(ds, idx), batch_size=256):
        b = {k: v.to(device) for k, v in cpu.items()}
        logp, _ = counts_net_logp(model, dyn, b)
        hw = b["frames"].shape[-1] * b["frames"].shape[-2]
        valid = torch.arange(logp.shape[1], device=device)[None] < b["num_states"][:, None]
        err = ((logp.exp() * hw - b["counts"].float()).abs() * valid).sum(1) / b["num_states"]
        errs.append(err.cpu().numpy())
    model.train()
    return float(np.concatenate(errs).mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--family", choices=("clause", "agent"), default="clause")
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "datasets" / "lab11_v2")
    ap.add_argument("--models", type=Path, default=ROOT / "models")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--time-budget", type=float, default=30.0)
    ap.add_argument("--gate-queries", type=int, default=1536)
    ap.add_argument("--gate-steps", type=int, default=600)
    ap.add_argument("--eval-queries", type=int, default=512)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    fam = args.family
    out_path = args.out or args.models / ("counts.pt" if fam == "clause" else "counts_langton.pt")
    seed_everything(args.seed)
    device = get_device(args.device)
    meta = json.loads((args.data / "meta.json").read_text(encoding="utf-8"))
    pipe = Q1Pipeline.load(args.models, family=fam, device=device)
    dyn = pipe.dynamics
    assert dyn is not None, "train the dynamics model first (scripts/train_dynamics.py)"
    for p in dyn.parameters():
        p.requires_grad_(False)
    model = CountsModel(embed_dim=dyn.embed_dim, d_rule=dyn.config["d_rule"]).to(device)

    # ---------------------------------------------------------------- 1. CountsNet
    ds = CountsQueryDataset(args.data / "train.npz", family=fam, transform=default_augment(fam), seed=args.seed)  # type: ignore[arg-type]
    steps = len(ds) // args.batch_size
    opt = torch.optim.AdamW(model.net.parameters(), lr=args.lr, weight_decay=1e-4)
    total = steps * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total))))
    )
    print(f"family={fam} device={device} queries={len(ds)} steps/epoch={steps}")
    history: list[dict[str, Any]] = []
    best, best_state, best_epoch, bad = 1e9, None, -1, 0
    t_start = time.perf_counter()
    for epoch in range(args.epochs):
        ds.set_epoch(epoch)
        g = torch.Generator().manual_seed(args.seed * 1000 + epoch)
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, generator=g, num_workers=args.workers, drop_last=True)
        model.train()
        tot, n = 0.0, 0
        for cpu in dl:
            b = {k: v.to(device) for k, v in cpu.items()}
            logp, _ = counts_net_logp(model, dyn, b)
            loss = kl_loss(logp, b["counts"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss.detach())
            n += 1
        mae = val_mae(model, dyn, args.data / "val.npz", fam, device)
        improved = mae < best
        if improved:
            best, best_epoch, bad = mae, epoch, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
        elapsed = (time.perf_counter() - t_start) / 60
        history.append({"epoch": epoch, "kl": tot / max(1, n), "val_mae_cells": mae})
        print(f"epoch {epoch:3d} kl {tot / max(1, n):.5f} | val MAE {mae:.3f} cells | {elapsed:.1f} min{' *' if improved else ''}", flush=True)
        if bad >= args.patience or elapsed >= args.time_budget:
            print("stopping (patience or time budget)")
            break
    assert best_state is not None
    model.load_state_dict(best_state)

    # ---------------------------------------------------------------- 2. gate
    model.eval()
    gds = CountsQueryDataset(args.data / "train.npz", family=fam, seed=args.seed + 7)  # type: ignore[arg-type]
    gidx = q1_query_subset(args.data / "train.npz", fam, args.gate_queries, seed=args.seed + 7)
    feats, p_nets, p_pipes, trues = [], [], [], []
    t0 = time.perf_counter()
    with torch.no_grad():
        for cpu in DataLoader(Subset(gds, gidx), batch_size=64):
            b = {k: v.to(device) for k, v in cpu.items()}
            logp, dp = counts_net_logp(model, dyn, b)
            q1 = pipe.predict_batch(b)
            hw = b["frames"].shape[-1] * b["frames"].shape[-2]
            p_net = logp.exp()
            p_pipe = q1.probs.float().sum((2, 3)) / hw
            feats.append(gate_features(b, dp["regime_probs"], dp["period_other_prob"], q1.unsure, p_net, p_pipe).cpu())
            p_nets.append(p_net.cpu())
            p_pipes.append(p_pipe.cpu())
            trues.append(b["counts"].float().cpu() / hw)
    gate_cache_s = time.perf_counter() - t0
    F_, PN, PP, TR = (torch.cat(x) for x in (feats, p_nets, p_pipes, trues))
    gate = model.gate.cpu().train()
    gopt = torch.optim.Adam(gate.parameters(), lr=3e-3)
    gen = torch.Generator().manual_seed(args.seed)
    for s in range(args.gate_steps):
        i = torch.randint(0, len(F_), (256,), generator=gen)
        gw = gate(F_[i])[:, None]
        p = (gw * PP[i] + (1 - gw) * PN[i]).clamp(min=1e-6)
        loss = (TR[i] * (torch.log(TR[i].clamp(min=1e-12)) - torch.log(p))).sum(1).mean()
        gopt.zero_grad()
        loss.backward()
        gopt.step()
    model.gate.to(device).eval()
    print(f"gate fitted on {len(F_)} train queries (pipeline cache {gate_cache_s:.0f}s), final KL {float(loss):.5f}")

    # ---------------------------------------------------------------- 3. eval
    metrics: dict[str, Any] = {
        "family": fam,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "train_minutes": (time.perf_counter() - t_start) / 60,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "history": history,
        "eval": {},
    }
    for split in ("val", "test", "test_ood"):
        res = evaluate_counts(args.data / f"{split}.npz", fam, model, pipe, device, max_queries=args.eval_queries)
        metrics["eval"][split] = res
        line = " | ".join(
            f"{m}: MAE {v['all']['mae_cells']:.2f} rel {v['all']['rel_err']:.3f}" for m, v in res["methods"].items()
        )
        print(f"{split} ({res['n_queries']} q): {line} | mean gate {res['mean_gate']['all']:.2f}")
    save_checkpoint(out_path, model, dict(model.config), metrics, f"{args.data.name} (v{meta.get('version')})", half=True)
    mp = out_path.with_suffix(".metrics.json")
    mp.write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")
    print(f"wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) and {mp}")


if __name__ == "__main__":
    main()

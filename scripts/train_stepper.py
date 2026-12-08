"""Train the Q1 one-step stepper (Lab 11 step 4) and write its checkpoint + metrics JSON.

    .venv/bin/python scripts/train_stepper.py --family clause --data data/datasets/lab11_v2 \
        --out models/stepper_clause.pt --epochs 20 --seed 0
    .venv/bin/python scripts/train_stepper.py --family agent --data data/datasets/lab11_v2 \
        --out models/stepper_langton.pt --epochs 60 --seed 0

Clause family: every step mixes a batch of stored v2 train pairs
(`StepPairDataset`) with a batch of on-the-fly pairs (`OnTheFlyStepDataset`,
rules from `cel_ai.rule_sampler`, rejected if their canonical fingerprint is a
val/test/test_ood rule). Both get `default_augment("clause")` (D4, translation
on toroidal rules, state permutation). Cross-entropy on the stored/sampled next
state; for stochastic rules that learns the transition probabilities.

Agent family (Langton): stored train pairs with `default_augment("agent")`
(rotations + translation). Loss = colour CE + per-cell 5-way ant CE + a
spatial CE over all (cell, direction) ant scores.

Early stopping on the val one-step accuracy (clause: deterministic-rule cell
accuracy; agent: exact next-state accuracy, grid and ant). The best epoch is
then evaluated in full on val / test / test_ood; metrics go to
``<out>.metrics.json`` (and into the checkpoint).

Prints one summary line per epoch. ``--time-budget`` (minutes) stops training
after the epoch that crosses it.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from cel_ai.canonical import clause_transition_probs
from cel_ai.models.stepper import (
    ClauseStepper,
    LangtonStepper,
    ant_cell_target,
    ant_scores,
    ant_target_index,
    decode_ant,
)
from cel_ai.torch_data import (
    OnTheFlyStepDataset,
    StepPairDataset,
    default_augment,
    heldout_fingerprints,
    load_split,
)
from cel_ai.utils import Timer, get_device, save_checkpoint, seed_everything

ROOT = Path(__file__).resolve().parents[1]
RULE_ROOTS = [ROOT / "data" / "rules" / "custom", ROOT / "data" / "rules" / "native"]
EVAL_SPLITS = ("val", "test", "test_ood")


def to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def cat_batches(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: torch.cat([a[k], b[k]]) for k in a if k in b}


# ------------------------------------------------------------------ losses


CELLS_PER_GRID = 0  # set from --cells-per-grid; 0 = every cell


def clause_loss(model: ClauseStepper, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    target = batch["next"].long()
    b, h, w = target.shape
    cells = None
    if 0 < CELLS_PER_GRID < h * w:
        # uniform cells per grid (unbiased for the stochastic probabilities too)
        cells = torch.rand(b, h * w, device=target.device).argsort(dim=1)[:, :CELLS_PER_GRID]
        target = target.flatten(1).gather(1, cells)
    logits = model.forward_batch(batch, cells)
    loss = F.cross_entropy(logits, target)
    acc = (logits.argmax(1) == target).float().mean()
    return loss, acc


def langton_loss(model: LangtonStepper, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    col, al = model.forward_batch(batch)
    _, h, w = batch["state"].shape
    nxt = batch["next"].long()
    na = batch["next_ant"]
    loss = (
        F.cross_entropy(col, nxt)
        + F.cross_entropy(al, ant_cell_target(na, h, w))
        + 0.1 * F.cross_entropy(ant_scores(al), ant_target_index(na, h, w))
    )
    exact = (col.argmax(1) == nxt).flatten(1).all(1) & (decode_ant(al) == na).all(1)
    return loss, exact.float().mean()


# ------------------------------------------------------------------ evaluation


class GroupStats:
    """Running sums for one metric group."""

    def __init__(self) -> None:
        self.s: dict[str, float] = defaultdict(float)

    def add(self, **kv: float) -> None:
        for k, v in kv.items():
            self.s[k] += float(v)

    def summary(self) -> dict[str, float]:
        s = self.s
        out: dict[str, float] = {"grids": int(s["grids"]), "cells": int(s["cells"])}
        if s["cells"]:
            out["cell_acc"] = s["cell_ok"] / s["cells"]
        if s["grids"]:
            out["grid_acc"] = s["grid_ok"] / s["grids"]
        if s["stoch_cells"]:
            c = s["stoch_cells"]
            out |= {
                "nll": s["nll"] / c,  # -log p_model(sampled next), nats per cell
                "nll_exact": s["nll_exact"] / c,  # same under the exact probabilities (the floor)
                "nll_gap": (s["nll"] - s["nll_exact"]) / c,
                "kl_exact_model": s["kl"] / c,  # KL(p_true || p_model) per cell
                "prob_abs_err": s["abs_err"] / s["abs_terms"],  # mean |p_model - p_true| over states x cells
                "prob_tv": s["tv"] / c,  # mean total variation per cell
                "prob_max_abs_err": s["max_abs"],
                "expected_count_abs_err": s["cnt_err"] / s["cnt_terms"],  # |E_model - E_true| cells per state
            }
        if s["ant_grids"]:
            out["ant_acc"] = s["ant_ok"] / s["ant_grids"]
            out["full_acc"] = s["full_ok"] / s["ant_grids"]
        return out


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    family: str,
    path: Path,
    device: torch.device,
    batch_size: int = 256,
    max_items: int | None = None,
    workers: int = 0,
) -> dict[str, Any]:
    """One-step metrics on a stored split, grouped as overall / det / stoch / kind / bucket."""
    model.eval()
    ds = StepPairDataset(path, family=family)  # type: ignore[arg-type]
    if not len(ds):
        return {}
    split = load_split(path)
    pre = "lt_" if family == "agent" else ""
    data: Any = ds
    if max_items is not None and len(ds) > max_items:
        idx = np.linspace(0, len(ds) - 1, max_items).round().astype(int)
        data = Subset(ds, idx.tolist())
    loader = DataLoader(data, batch_size=batch_size, num_workers=workers)
    kinds = split.arrays["rule_kind"]
    buckets = split.arrays["rule_bucket"]
    groups: dict[str, GroupStats] = defaultdict(GroupStats)
    for cpu_batch in loader:
        batch = to_device(cpu_batch, device)
        nxt = batch["next"].long()
        b, h, w = nxt.shape
        if family == "agent":
            col, al = model.forward_batch(batch)
            pred = col.argmax(1)
            ant_ok = (decode_ant(al) == batch["next_ant"]).all(1).cpu().numpy()
        else:
            logits = model.forward_batch(batch)
            pred = logits.argmax(1)
            logp = F.log_softmax(logits, dim=1)
        cell_ok = (pred == nxt).flatten(1).sum(1).cpu().numpy()
        grid_ok = (pred == nxt).flatten(1).all(1).cpu().numpy()
        stoch = cpu_batch["stochastic"].numpy()
        ridx = cpu_batch["rule_idx"].numpy()
        if family == "clause" and stoch.any():
            logp_cpu = logp.cpu().double().numpy()
        for i in range(b):
            r = int(ridx[i])
            keys = ["all", "stochastic" if stoch[i] else "deterministic", f"kind={kinds[r]}", f"bucket={buckets[r]}"]
            if family == "agent":
                keys.append(f"colours={split.spec(r).num_states}")
            row: dict[str, float] = {"grids": 1, "cells": h * w, "cell_ok": cell_ok[i], "grid_ok": grid_ok[i]}
            if family == "agent":
                row |= {"ant_grids": 1, "ant_ok": ant_ok[i], "full_ok": ant_ok[i] and grid_ok[i]}
            if family == "clause" and stoch[i]:
                spec = split.spec(r)
                n = spec.num_states
                state = cpu_batch["state"][i].numpy()
                target = cpu_batch["next"][i].numpy().astype(np.intp)
                p_true = clause_transition_probs(spec, state)  # [n, H, W]
                lp = logp_cpu[i, :n]
                p_model = np.exp(lp)
                ys, xs = np.indices(target.shape)
                with np.errstate(divide="ignore"):
                    log_true = np.log(p_true)
                diff = np.abs(p_model - p_true)
                kl = np.where(p_true > 0, p_true * (log_true - lp), 0.0).sum()
                row |= {
                    "stoch_cells": h * w,
                    "nll": -lp[target, ys, xs].sum(),
                    "nll_exact": -log_true[target, ys, xs].sum(),
                    "kl": kl,
                    "abs_err": diff.sum(),
                    "abs_terms": diff.size,
                    "tv": 0.5 * diff.sum(),
                    "cnt_err": np.abs(p_model.sum((1, 2)) - p_true.sum((1, 2))).sum(),
                    "cnt_terms": n,
                }
            for k in keys:
                g = groups[k]
                if "stoch_cells" in row:
                    g.s["max_abs"] = max(g.s["max_abs"], float(np.abs(p_model - p_true).max()))
                g.add(**row)
    model.train()
    return {k: groups[k].summary() for k in sorted(groups, key=lambda x: (x != "all", x))}


def selection_score(family: str, m: dict[str, Any]) -> float:
    if family == "agent":
        return m["all"]["full_acc"]
    det = m.get("deterministic") or m["all"]
    return det["cell_acc"] + 1e-3 * det["grid_acc"]


# ------------------------------------------------------------------ main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--family", choices=("clause", "agent"), default="clause")
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "datasets" / "lab11_v2")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--steps-per-epoch", type=int, default=0, help="0 = one pass over the stored train pairs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=128, help="stored pairs per step")
    ap.add_argument("--otf-batch-size", type=int, default=128, help="on-the-fly pairs per step (clause only, 0 = off)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--otf-workers", type=int, default=7)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--cross-attn", action="store_true", help="clause: add cell->clause cross-attention (ablation)")
    ap.add_argument("--no-count-onehot", action="store_true", help="clause: counts only as counts/max_n")
    ap.add_argument("--d-cell", type=int, default=128)
    ap.add_argument("--d-hidden", type=int, default=256)
    ap.add_argument("--n-blocks", type=int, default=4)
    ap.add_argument("--cells-per-grid", type=int, default=128, help="clause: cells per grid in the loss (0 = all)")
    ap.add_argument("--d-rule", type=int, default=256)
    ap.add_argument("--val-items", type=int, default=8192, help="val pairs used for early stopping")
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--time-budget", type=float, default=60.0, help="minutes; stop after the epoch crossing it")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    family = args.family
    global CELLS_PER_GRID
    CELLS_PER_GRID = args.cells_per_grid
    out = args.out or ROOT / "models" / f"stepper_{'clause' if family == 'clause' else 'langton'}.pt"
    seed_everything(args.seed)
    device = get_device(args.device)
    train_path = args.data / "train.npz"
    eval_paths = {s: args.data / f"{s}.npz" for s in EVAL_SPLITS}
    meta = json.loads((args.data / "meta.json").read_text(encoding="utf-8"))
    dataset_version = f"{args.data.name} (v{meta.get('version')})"

    if family == "clause":
        config = dict(
            d_cell=args.d_cell,
            d_hidden=args.d_hidden,
            n_blocks=args.n_blocks,
            d_rule=args.d_rule,
            cross_attn=args.cross_attn,
            count_onehot=not args.no_count_onehot,
        )
        model: torch.nn.Module = ClauseStepper(**config)
        loss_fn = clause_loss
    else:
        config = dict(d=64, d_hidden=128, n_blocks=2, d_rule=128)
        model = LangtonStepper(**config)
        loss_fn = langton_loss
    model.to(device)
    config = dict(model.config)  # full constructor kwargs
    n_params = sum(p.numel() for p in model.parameters())

    stored = StepPairDataset(train_path, family=family, transform=default_augment(family), seed=args.seed)
    steps = args.steps_per_epoch or len(stored) // args.batch_size
    otf: OnTheFlyStepDataset | None = None
    if family == "clause" and args.otf_batch_size > 0:
        exclude = heldout_fingerprints(RULE_ROOTS)
        otf = OnTheFlyStepDataset(
            seed=args.seed + 1,
            epoch_size=steps * args.otf_batch_size,
            exclude=exclude,
            transform=default_augment("clause"),
        )
        print(f"on-the-fly: excluding {len(exclude)} held-out clause rules")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total = steps * args.epochs
    warm = min(500, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, warm)) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total))))
    )
    print(
        f"family={family} device={device} params={n_params:,} stored_pairs={len(stored):,} "
        f"steps/epoch={steps} batch={args.batch_size}+{args.otf_batch_size if otf else 0} epochs={args.epochs}"
    )

    history: list[dict[str, Any]] = []
    best_score, best_state, best_epoch, bad = -1.0, None, -1, 0
    t_start = time.perf_counter()
    for epoch in range(args.epochs):
        stored.set_epoch(epoch)
        g = torch.Generator().manual_seed(args.seed * 1000 + epoch)
        dl = DataLoader(
            stored, batch_size=args.batch_size, shuffle=True, generator=g, num_workers=args.workers, drop_last=True
        )
        it_otf = None
        if otf is not None:
            otf.set_epoch(epoch)
            it_otf = iter(DataLoader(otf, batch_size=args.otf_batch_size, num_workers=args.otf_workers))
        t0 = time.perf_counter()
        sums = defaultdict(float)
        n = 0
        for step, b in enumerate(dl):
            if step >= steps:
                break
            if it_otf is not None:
                b = cat_batches(b, next(it_otf))
            batch = to_device(b, device)
            loss, acc = loss_fn(model, batch)  # type: ignore[arg-type]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            sums["loss"] += loss.item()
            sums["acc"] += acc.item()
            n += 1
        train_s = time.perf_counter() - t0
        val = evaluate(model, family, eval_paths["val"], device, max_items=args.val_items, workers=2)
        score = selection_score(family, val)
        rec = {
            "epoch": epoch,
            "loss": sums["loss"] / max(1, n),
            "train_acc": sums["acc"] / max(1, n),
            "val_score": score,
            "val_all": val["all"],
            "val_det": val.get("deterministic"),
            "val_stoch": val.get("stochastic"),
            "lr": sched.get_last_lr()[0],
            "train_s": train_s,
        }
        history.append(rec)
        improved = score > best_score
        if improved:
            best_score, best_epoch, bad = score, epoch, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
        extra = ""
        if family == "clause":
            det, st = val.get("deterministic", {}), val.get("stochastic", {})
            extra = (
                f"val det cell {det.get('cell_acc', float('nan')):.5f} grid {det.get('grid_acc', float('nan')):.4f} | "
                f"stoch nll_gap {st.get('nll_gap', float('nan')):.4f} |p-p*| {st.get('prob_abs_err', float('nan')):.4f}"
            )
        else:
            a = val["all"]
            extra = f"val cell {a['cell_acc']:.5f} ant {a['ant_acc']:.4f} full {a['full_acc']:.4f}"
        elapsed = (time.perf_counter() - t_start) / 60
        print(
            f"epoch {epoch:3d} loss {rec['loss']:.5f} train_acc {rec['train_acc']:.5f} | {extra} | "
            f"{train_s:.0f}s, {elapsed:.1f} min{' *' if improved else ''}",
            flush=True,
        )
        if bad >= args.patience:
            print(f"early stop: no val improvement for {args.patience} epochs")
            break
        if elapsed >= args.time_budget:
            print(f"time budget {args.time_budget} min reached")
            break
    train_minutes = (time.perf_counter() - t_start) / 60

    assert best_state is not None
    model.load_state_dict(best_state)
    metrics: dict[str, Any] = {
        "family": family,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "train_minutes": train_minutes,
        "params": n_params,
        "device": str(device),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "history": history,
        "eval": {},
    }
    for s, p in eval_paths.items():
        with Timer(sync=device) as t:
            metrics["eval"][s] = evaluate(model, family, p, device, workers=2)
        print(f"{s}: {json.dumps(metrics['eval'][s].get('all', {}))} ({t.seconds:.0f}s)")
        for k in ("deterministic", "stochastic"):
            if k in metrics["eval"][s]:
                print(f"  {k}: {json.dumps(metrics['eval'][s][k])}")
    save_checkpoint(out, model, config, metrics, dataset_version, half=True)
    mpath = out.with_suffix(".metrics.json")
    mpath.write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB) and {mpath}")


if __name__ == "__main__":
    main()

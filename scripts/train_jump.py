"""Train the direct-jump Q1 ablation `JumpNet` (Lab 11 step 6) and compare it with the rollout pipeline.

    .venv/bin/python scripts/train_jump.py --family clause --data data/datasets/lab11_v2 \
        --out models/jump.pt --epochs 30 --seed 0
    .venv/bin/python scripts/train_jump.py --family agent --out models/jump_langton.pt --epochs 30

Data: `QueryDataset` train queries ``(S_0:k, R, N) -> S_N`` (k random in 1..4)
with `default_augment`; cross-entropy on S_N (plus the ant head for Langton).
Early stopping on val deterministic cell accuracy (k = 4).

At the end it prints the quick accuracy-vs-N table on the test split for the
Q1 pipeline (`cel_ai.q1`, needs models/stepper_*.pt and models/dynamics*.pt),
JumpNet and the copy-last-frame baseline, and stores it in the metrics JSON.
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from cel_ai.evaluation import evaluate_q1, q1_table
from cel_ai.models.jump import JumpNet
from cel_ai.models.stepper import ant_cell_target, ant_scores, ant_target_index, decode_ant
from cel_ai.q1 import Q1Pipeline
from cel_ai.rule_embedding import C_MAX
from cel_ai.torch_data import QueryDataset, default_augment
from cel_ai.utils import get_device, save_checkpoint, seed_everything

ROOT = Path(__file__).resolve().parents[1]


def jump_loss(model: JumpNet, b: dict[str, torch.Tensor]) -> torch.Tensor:
    logits, al = model(b)
    loss = F.cross_entropy(logits, b["state_n"].long())
    if al is not None:
        _, h, w = b["state_n"].shape
        loss = loss + F.cross_entropy(al, ant_cell_target(b["ant_n"], h, w))
        loss = loss + 0.1 * F.cross_entropy(ant_scores(al), ant_target_index(b["ant_n"], h, w))
    return loss


def jump_method(model: JumpNet):
    def fn(b: dict[str, torch.Tensor]):
        logits, al = model(b)
        probs = torch.softmax(logits.float(), 1)
        return logits.argmax(1).to(torch.uint8), probs, (decode_ant(al) if al is not None else None)

    return fn


def copy_last_method(b: dict[str, torch.Tensor]):
    ar = torch.arange(len(b["k"]), device=b["k"].device)
    last = b["frames"][ar, b["k"] - 1]
    probs = F.one_hot(last.long(), C_MAX).permute(0, 3, 1, 2).float()
    ant = b["ants"][ar, b["k"] - 1] if "ants" in b else None
    return last, probs, ant


def pipeline_method(pipe: Q1Pipeline):
    def fn(b: dict[str, torch.Tensor]):
        r = pipe.predict_batch(b)
        return r.state, r.probs, r.ant

    return fn


@torch.no_grad()
def val_acc(model: JumpNet, path: Path, family: str, device: torch.device, n_items: int = 2048) -> float:
    model.eval()
    ds = QueryDataset(path, family=family, k_range=(4, 4))  # type: ignore[arg-type]
    idx = np.linspace(0, len(ds) - 1, min(n_items, len(ds))).astype(int).tolist()
    ok = tot = 0
    for cpu in DataLoader(Subset(ds, idx), batch_size=256):
        det = ~cpu["stochastic"]
        if not det.any():
            continue
        b = {k: v[det].to(device) for k, v in cpu.items()}
        logits, al = model(b)
        good = logits.argmax(1) == b["state_n"].long()
        if al is not None:
            good = good.flatten(1).all(1) & (decode_ant(al) == b["ant_n"]).all(1)
        ok += int(good.sum())
        tot += good.numel()
    model.train()
    return ok / max(1, tot)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--family", choices=("clause", "agent"), default="clause")
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "datasets" / "lab11_v2")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--models", type=Path, default=ROOT / "models")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--time-budget", type=float, default=40.0)
    ap.add_argument("--eval-queries", type=int, default=512)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    fam = args.family
    tag = "clause" if fam == "clause" else "langton"
    out_path = args.out or args.models / ("jump.pt" if fam == "clause" else "jump_langton.pt")
    seed_everything(args.seed)
    device = get_device(args.device)
    meta = json.loads((args.data / "meta.json").read_text(encoding="utf-8"))

    model = JumpNet(**({"family": fam} if fam == "clause" else {"family": fam, "d_rule": 128}))
    init = args.models / f"stepper_{tag}.pt"
    if init.exists():
        print(f"encoder init from {init}: {model.load_encoder_from(str(init))} tensors")
    model.to(device)
    ds = QueryDataset(args.data / "train.npz", family=fam, transform=default_augment(fam), seed=args.seed)  # type: ignore[arg-type]
    steps = len(ds) // args.batch_size
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total = steps * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total))))
    )
    print(f"family={fam} device={device} params={sum(p.numel() for p in model.parameters()):,} queries={len(ds)} steps/epoch={steps}")

    history: list[dict[str, Any]] = []
    best, best_state, best_epoch, bad = -1.0, None, -1, 0
    t_start = time.perf_counter()
    for epoch in range(args.epochs):
        ds.set_epoch(epoch)
        g = torch.Generator().manual_seed(args.seed * 1000 + epoch)
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, generator=g, num_workers=args.workers, drop_last=True)
        model.train()
        tot, n = 0.0, 0
        t0 = time.perf_counter()
        for cpu in dl:
            b = {k: v.to(device) for k, v in cpu.items()}
            loss = jump_loss(model, b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss.detach())
            n += 1
        acc = val_acc(model, args.data / "val.npz", fam, device)
        improved = acc > best
        if improved:
            best, best_epoch, bad = acc, epoch, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
        elapsed = (time.perf_counter() - t_start) / 60
        history.append({"epoch": epoch, "loss": tot / max(1, n), "val_det_acc": acc, "train_s": time.perf_counter() - t0})
        metric = "exact (grid+ant)" if fam == "agent" else "det cell acc"
        print(f"epoch {epoch:3d} loss {tot / max(1, n):.4f} | val {metric} {acc:.4f} | {elapsed:.1f} min{' *' if improved else ''}", flush=True)
        if bad >= args.patience:
            print(f"early stop: no val improvement for {args.patience} epochs")
            break
        if elapsed >= args.time_budget:
            print(f"time budget {args.time_budget} min reached")
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    metrics: dict[str, Any] = {
        "family": fam,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "train_minutes": (time.perf_counter() - t_start) / 60,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "history": history,
    }
    methods = {"jump": jump_method(model), "copy_last": copy_last_method}
    try:
        pipe = Q1Pipeline.load(args.models, family=fam, device=device)
        methods = {"pipeline": pipeline_method(pipe), **methods}
    except FileNotFoundError as e:
        print(f"pipeline not evaluated: {e}")
    res = evaluate_q1(args.data / "test.npz", fam, methods, device, max_queries=args.eval_queries)
    metrics["quick_eval_test"] = res
    print(f"\ntest, {res['n_queries']} queries, k=4")
    print(q1_table(res, "det_cell_acc"))
    print(q1_table(res, "det_grid_acc"))
    if fam == "clause":
        print(q1_table(res, "stoch_nll"))
    else:
        print(q1_table(res, "full_acc"))
    print("seconds/query: " + ", ".join(f"{m}={v['seconds_per_query']:.4f}" for m, v in res["methods"].items()))
    save_checkpoint(out_path, model, dict(model.config), metrics, f"{args.data.name} (v{meta.get('version')})", half=True)
    mp = out_path.with_suffix(".metrics.json")
    mp.write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")
    print(f"wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) and {mp}")


if __name__ == "__main__":
    main()

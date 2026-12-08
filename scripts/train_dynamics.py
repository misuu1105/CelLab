"""Train the Q2 + Q5 dynamics model (Lab 11 step 5) and write its checkpoint + metrics JSON.

    .venv/bin/python scripts/train_dynamics.py --family clause --data data/datasets/lab11_v2 \
        --out models/dynamics.pt --epochs 60 --seed 0
    .venv/bin/python scripts/train_dynamics.py --family agent --out models/dynamics_langton.pt --epochs 60

Data: `TrajectoryDataset` (random warmup k in 1..4) with `default_augment`.
Regimes are balanced with inverse-frequency class weights. The rule encoder
starts from the step-4 stepper checkpoint (``--init-encoder``) and is fine-tuned.

Early stopping on val: regime macro-F1 + stable F1 - 0.1 * log-T MAE (k = 4).
The best epoch is evaluated at k = 4 and k = 1 on val / test / test_ood,
stratified by cycle-in-warmup, deterministic/stochastic, kind and bucket,
next to three baselines (majority regime, constant median T, hashing the
warmup frames).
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
from torch.utils.data import DataLoader

from cel_ai.dataset import FAMILY_PREFIX, REGIMES
from cel_ai.evaluation import collect_dynamics, dynamics_baselines, dynamics_metrics, grouped, standard_groups
from cel_ai.models.dynamics import PERIOD_OTHER, DynamicsNet, period_class
from cel_ai.torch_data import (
    OnTheFlyTrajectoryDataset,
    TrajectoryDataset,
    default_augment,
    heldout_fingerprints,
    load_split,
)
from cel_ai.utils import save_checkpoint, get_device, seed_everything

ROOT = Path(__file__).resolve().parents[1]
RULE_ROOTS = [ROOT / "data" / "rules" / "custom", ROOT / "data" / "rules" / "native"]
EVAL_SPLITS = ("val", "test", "test_ood")
R_NO_CYCLE = REGIMES.index("no_cycle_within_limit")


def dynamics_loss(
    out: dict[str, torch.Tensor], b: dict[str, torch.Tensor], class_w: torch.Tensor
) -> tuple[torch.Tensor, dict[str, float]]:
    regime = b["regime"]
    has = b["has_cycle"]
    l_reg = F.cross_entropy(out["regime"], regime, weight=class_w)
    parts = {"regime": l_reg}
    if has.any():
        parts["period"] = F.cross_entropy(out["period"][has], period_class(b["L"][has]))
        parts["T"] = F.huber_loss(out["log_t"][has], torch.log1p(b["T"][has].float()))
    nc = regime == R_NO_CYCLE
    if nc.any():
        parts["T_hinge"] = F.relu(torch.log1p(b["horizon"][nc].float()) - out["log_t"][nc]).mean()
    parts["stable"] = F.binary_cross_entropy_with_logits(out["stable"], b["stable"].float())
    st = b["stable"]
    if st.any():
        parts["t_stable"] = F.huber_loss(out["log_t_stable"][st], torch.log1p(b["t_stable"][st].float()))
    total = sum(parts.values())
    return total, {k: float(v.detach()) for k, v in parts.items()}  # type: ignore[return-value]


def score(m: dict[str, Any]) -> float:
    a = m["all"]
    return (a.get("regime_macro_f1") or 0) + (a.get("stable_f1") or 0) - 0.1 * (a.get("T_mae_log") or 0)


def evaluate(model: DynamicsNet, path: Path, family: str, device: torch.device, k: int) -> dict[str, Any]:
    rows, info = collect_dynamics(model, path, family, device, k=k)
    groups = standard_groups(path, info["rule_idx"], info["stochastic"].astype(bool), cycle_in_warmup=info["cycle_in_warmup"].astype(bool))
    return grouped(rows, groups, dynamics_metrics)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--family", choices=("clause", "agent"), default="clause")
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "datasets" / "lab11_v2")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--init-encoder", type=Path, default=None, help="stepper checkpoint (default: models/stepper_<family>.pt)")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--otf-batch-size", type=int, default=64, help="clause: on-the-fly oracle-labelled trajectories per step (0 = off)")
    ap.add_argument("--otf-workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--encoder-lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--epoch-repeats", type=int, default=1, help="passes over the stored trajectories per epoch (small datasets, e.g. Langton)")
    ap.add_argument("--time-budget", type=float, default=45.0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    fam = args.family
    tag = "clause" if fam == "clause" else "langton"
    out_path = args.out or ROOT / "models" / ("dynamics.pt" if fam == "clause" else "dynamics_langton.pt")
    init = args.init_encoder or ROOT / "models" / f"stepper_{tag}.pt"
    seed_everything(args.seed)
    device = get_device(args.device)
    train_path = args.data / "train.npz"
    meta = json.loads((args.data / "meta.json").read_text(encoding="utf-8"))

    cfg: dict[str, Any] = {"family": fam} if fam == "clause" else {"family": fam, "d_rule": 128}
    model = DynamicsNet(**cfg)
    n_copied = model.load_encoder_from(init) if init.exists() else 0
    model.to(device)
    config = dict(model.config)
    print(f"encoder init from {init}: {n_copied} tensors")

    ds = TrajectoryDataset(train_path, family=fam, transform=default_augment(fam), seed=args.seed)  # type: ignore[arg-type]
    reg = load_split(train_path).arrays[FAMILY_PREFIX[fam] + "q5_regime"]  # type: ignore[index]
    counts = np.bincount(reg, minlength=len(REGIMES)).astype(float)
    w = np.where(counts > 0, counts.sum() / np.maximum(counts, 1) / (counts > 0).sum(), 0.0)
    class_w = torch.tensor(w, dtype=torch.float32, device=device)
    print(f"train trajectories {len(ds)}, regime counts {counts.astype(int).tolist()}, weights {np.round(w, 3).tolist()}")

    otf = None
    steps_per_epoch = len(ds) * args.epoch_repeats // args.batch_size
    if fam == "clause" and args.otf_batch_size > 0:
        exclude = heldout_fingerprints(RULE_ROOTS)
        otf = OnTheFlyTrajectoryDataset(
            seed=args.seed + 1,
            epoch_size=steps_per_epoch * args.otf_batch_size,
            exclude=exclude,
            transform=default_augment("clause"),
            horizon=load_split(train_path).config.horizon,
        )
        print(f"on-the-fly trajectories: {otf.epoch_size}/epoch, excluding {len(exclude)} held-out rules")

    enc_params = list(model.encoder.parameters())
    enc_ids = {id(p) for p in enc_params}
    rest = [p for p in model.parameters() if id(p) not in enc_ids]
    opt = torch.optim.AdamW(
        [{"params": rest, "lr": args.lr}, {"params": enc_params, "lr": args.encoder_lr}], weight_decay=args.weight_decay
    )
    steps = len(ds) * args.epoch_repeats // args.batch_size
    total = steps * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total))))
    )
    print(f"family={fam} device={device} params={sum(p.numel() for p in model.parameters()):,} steps/epoch={steps}")

    history: list[dict[str, Any]] = []
    best, best_state, best_epoch, bad = -1e9, None, -1, 0
    t_start = time.perf_counter()
    for epoch in range(args.epochs):
        ds.set_epoch(epoch)
        g = torch.Generator().manual_seed(args.seed * 1000 + epoch)
        sampler = torch.utils.data.RandomSampler(ds, replacement=args.epoch_repeats > 1, num_samples=len(ds) * args.epoch_repeats, generator=g)
        dl = DataLoader(ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.workers, drop_last=True, persistent_workers=False)
        it_otf = None
        if otf is not None:
            otf.set_epoch(epoch)
            it_otf = iter(DataLoader(otf, batch_size=args.otf_batch_size, num_workers=args.otf_workers))
        model.train()
        sums: dict[str, float] = defaultdict(float)
        n = 0
        t0 = time.perf_counter()
        for cpu in dl:
            if it_otf is not None:
                extra = next(it_otf, None)
                if extra is not None:
                    cpu = {k: torch.cat([cpu[k], extra[k]]) for k in cpu if k in extra}
            b = {k: v.to(device) for k, v in cpu.items()}
            out = model(b)
            loss, parts = dynamics_loss(out, b, class_w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            sums["loss"] += float(loss)
            for k, v in parts.items():
                sums[k] += v
            n += 1
        val = evaluate(model, args.data / "val.npz", fam, device, k=4)
        s = score(val)
        a = val["all"]
        rec = {"epoch": epoch, **{k: v / max(1, n) for k, v in sums.items()}, "val_score": s, "val_all": {k: v for k, v in a.items() if k != "confusion"}, "train_s": time.perf_counter() - t0}
        history.append(rec)
        improved = s > best
        if improved:
            best, best_epoch, bad = s, epoch, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
        elapsed = (time.perf_counter() - t_start) / 60
        print(
            f"epoch {epoch:3d} loss {rec['loss']:.4f} | val regime F1 {a.get('regime_macro_f1') or 0:.4f} acc {a['regime_acc']:.4f} "
            f"period {a.get('period_top1', float('nan')):.3f} T_mae_log {a.get('T_mae_log', float('nan')):.3f} "
            f"stable F1 {a.get('stable_f1') or 0:.4f} | {rec['train_s']:.0f}s {elapsed:.1f} min{' *' if improved else ''}",
            flush=True,
        )
        if bad >= args.patience:
            print(f"early stop: no val improvement for {args.patience} epochs")
            break
        if elapsed >= args.time_budget:
            print(f"time budget {args.time_budget} min reached")
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    metrics: dict[str, Any] = {
        "family": fam,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "train_minutes": (time.perf_counter() - t_start) / 60,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "regimes": list(REGIMES),
        "history": history,
        "eval": {},
        "baselines": {},
    }
    for split in EVAL_SPLITS:
        p = args.data / f"{split}.npz"
        metrics["eval"][split] = {f"k={k}": evaluate(model, p, fam, device, k) for k in (4, 1)}
        bl: dict[str, Any] = {}
        for name, rows in dynamics_baselines(p, fam, train_path, k=4).items():
            te = load_split(p)
            rid = te.arrays[FAMILY_PREFIX[fam] + "rule_idx"]  # type: ignore[index]
            stoch = te.arrays["rule_stochastic"][rid].astype(bool)
            T, L = te.arrays[FAMILY_PREFIX[fam] + "q5_T"], te.arrays[FAMILY_PREFIX[fam] + "q5_L"]  # type: ignore[index]
            in_w = te.arrays[FAMILY_PREFIX[fam] + "q5_has_cycle"] & (T + L < 4)  # type: ignore[index]
            bl[name] = grouped(rows, standard_groups(p, rid, stoch, cycle_in_warmup=in_w), dynamics_metrics)
        metrics["baselines"][split] = {"k=4": bl}
        m4 = metrics["eval"][split]["k=4"]["all"]
        print(
            f"{split} k=4: regime F1 {m4.get('regime_macro_f1')} acc {m4['regime_acc']:.4f} period {m4.get('period_top1')} "
            f"T_mae_log {m4.get('T_mae_log')} stable F1 {m4.get('stable_f1')} | "
            + " | ".join(f"{n}: F1 {v['all'].get('regime_macro_f1'):.3f} T_log {v['all'].get('T_mae_log', float('nan')):.3f}" for n, v in bl.items())
        )
    save_checkpoint(out_path, model, config, metrics, f"{args.data.name} (v{meta.get('version')})", half=True)
    mp = out_path.with_suffix(".metrics.json")
    mp.write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")
    print(f"wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) and {mp}")


if __name__ == "__main__":
    main()

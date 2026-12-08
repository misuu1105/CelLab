"""Print one batch's shapes for each cel_ai.torch_data dataset class (Lab 11 step 3 check).

    .venv/bin/python scripts/inspect_torch_data.py --data data/datasets/lab11_v2 --split train
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from cel_ai.torch_data import (
    OnTheFlyStepDataset,
    PatternDataset,
    QueryDataset,
    StepPairDataset,
    TrajectoryDataset,
    default_augment,
    heldout_fingerprints,
    load_split,
)

ROOT = Path(__file__).resolve().parents[1]
RULE_ROOTS = [ROOT / "data" / "rules" / "custom", ROOT / "data" / "rules" / "native"]


def describe(name: str, batch: dict[str, torch.Tensor], n_items: int | None) -> None:
    size = "unbounded" if n_items is None else f"{n_items} items"
    print(f"\n{name} ({size})")
    for key, v in batch.items():
        print(f"  {key:<16} {str(tuple(v.shape)):<20} {str(v.dtype).removeprefix('torch.')}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "datasets" / "lab11_v2")
    ap.add_argument("--split", default="train")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    path = args.data / f"{args.split}.npz"
    t0 = time.perf_counter()
    load_split(path)
    print(f"loaded {path} in {time.perf_counter() - t0:.1f}s")

    for cls in (StepPairDataset, TrajectoryDataset, QueryDataset, PatternDataset):
        for family in ("clause", "agent"):
            ds = cls(path, family=family, transform=default_augment(family), seed=args.seed)
            if not len(ds):
                print(f"\n{cls.__name__}[{family}]: empty in this split")
                continue
            loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, generator=torch.Generator().manual_seed(args.seed))
            describe(f"{cls.__name__}[{family}]", next(iter(loader)), len(ds))

    otf = OnTheFlyStepDataset(
        seed=args.seed,
        epoch_size=args.batch_size * 4,
        exclude=heldout_fingerprints(RULE_ROOTS),
        transform=default_augment("clause"),
    )
    describe("OnTheFlyStepDataset[clause]", next(iter(DataLoader(otf, batch_size=args.batch_size))), None)


if __name__ == "__main__":
    main()

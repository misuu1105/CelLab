"""Q4 counts model: how many cells of each state at step N.

`CountsNet` is an MLP over a population summary of the warmup:

- per-frame state densities [K_WARMUP x C_MAX] (zeros on padded frames) and the
  density change between the last two valid frames [C_MAX]
- per-state statistics of the last warmup frame from `scipy.ndimage.label`
  (4-connected clusters): number of clusters, mean and max cluster size, and
  the fraction of the state's cells on a boundary with another state, all
  normalised by H*W [4 x C_MAX]
- the frozen step-5 dynamics model's trajectory embedding and rule vector r
- log N features (`cel_ai.models.jump.n_features`), the stochastic flag and k / K_WARMUP

It outputs a softmax over the valid states; predicted counts are that times
H*W. Loss: KL(true proportions || predicted).

`CountGate` mixes CountsNet with the bincount of the step-6 Q1 pipeline output:
``counts = g * pipeline + (1 - g) * countsnet`` with ``g`` from a small MLP on
the dynamics regime probabilities, the "period other" probability, the
stochastic flag, log N, the rollout "unsure" flag, k and the L1 distance
between the two count vectors. It is fitted after CountsNet on cached
pipeline outputs for a train subset.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from torch import nn

from cel_ai.models.jump import N_FREQS, n_features
from cel_ai.models.rule_encoder import mlp
from cel_ai.rule_embedding import C_MAX
from cel_ai.torch_data import K_WARMUP, QueryDataset, Sample

POP_DIM = K_WARMUP * C_MAX + C_MAX + 4 * C_MAX
N_FEAT_DIM = 1 + 2 * N_FREQS
_STRUCT4 = ndimage.generate_binary_structure(2, 1)


def population_features(frames: np.ndarray, k: int, num_states: int) -> np.ndarray:
    """Warmup frames [k, H, W] (only the valid ones) -> float32 [POP_DIM]."""
    h, w = frames.shape[-2:]
    hw = float(h * w)
    dens = np.zeros((K_WARMUP, C_MAX), np.float32)
    for t in range(k):
        dens[t, :num_states] = np.bincount(frames[t].ravel(), minlength=num_states)[:num_states] / hw
    delta = dens[k - 1] - dens[k - 2] if k >= 2 else np.zeros(C_MAX, np.float32)
    last = frames[k - 1]
    stats = np.zeros((4, C_MAX), np.float32)
    # cells with at least one 4-neighbour of another state (non-wrapping)
    edge = np.zeros_like(last, dtype=bool)
    edge[1:] |= last[1:] != last[:-1]
    edge[:-1] |= last[:-1] != last[1:]
    edge[:, 1:] |= last[:, 1:] != last[:, :-1]
    edge[:, :-1] |= last[:, :-1] != last[:, 1:]
    for s in range(num_states):
        m = last == s
        n = int(m.sum())
        if not n:
            continue
        lab, nc = ndimage.label(m, structure=_STRUCT4)
        sizes = np.bincount(lab.ravel())[1:]
        stats[0, s] = nc / hw
        stats[1, s] = sizes.mean() / hw
        stats[2, s] = sizes.max() / hw
        stats[3, s] = (edge & m).sum() / n
    return np.concatenate([dens.ravel(), delta, stats.ravel()]).astype(np.float32)


class CountsQueryDataset(QueryDataset):
    """`QueryDataset` items plus ``pop`` [POP_DIM] (`population_features` of the warmup)."""

    def _tensors(self, sample: Sample) -> dict[str, torch.Tensor]:
        out = super()._tensors(sample)
        frames = sample.grids["frames"]
        out["pop"] = torch.from_numpy(population_features(frames, frames.shape[0], sample.spec.num_states))
        return out


def pop_from_batch(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """`population_features` for a batch that lacks ``pop`` (CPU, numpy; for inference)."""
    frames = batch["frames"].cpu().numpy()
    k = batch["k"].cpu().numpy()
    ns = batch["num_states"].cpu().numpy()
    return torch.from_numpy(np.stack([population_features(frames[i, : k[i]], int(k[i]), int(ns[i])) for i in range(len(k))]))


class CountsNet(nn.Module):
    def __init__(self, embed_dim: int = 192, d_rule: int = 256, d_hidden: int = 512) -> None:
        super().__init__()
        self.config: dict[str, Any] = dict(embed_dim=embed_dim, d_rule=d_rule, d_hidden=d_hidden)
        d_in = POP_DIM + embed_dim + d_rule + N_FEAT_DIM + 2
        self.norm = nn.LayerNorm(d_in)
        self.net = mlp(d_in, d_hidden, C_MAX, layers=3)

    def forward(
        self, pop: torch.Tensor, embed: torch.Tensor, r: torch.Tensor, batch: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Log-proportions [B, C_MAX] (masked to num_states)."""
        extra = torch.stack([batch["stochastic"].float(), batch["k"].float() / K_WARMUP], dim=1)
        x = torch.cat([pop, embed, r, n_features(batch["n"]), extra], dim=1)
        logits = self.net(self.norm(x))
        invalid = torch.arange(C_MAX, device=logits.device)[None] >= batch["num_states"][:, None]
        return F.log_softmax(logits.masked_fill(invalid, -1e4), dim=1)


GATE_DIM = 4 + 1 + 1 + N_FEAT_DIM + 1 + 1 + 1


def gate_features(
    batch: dict[str, torch.Tensor], regime_probs: torch.Tensor, period_other: torch.Tensor,
    unsure: torch.Tensor, p_net: torch.Tensor, p_pipe: torch.Tensor,
) -> torch.Tensor:
    l1 = (p_net - p_pipe).abs().sum(1, keepdim=True)
    return torch.cat(
        [
            regime_probs,
            period_other.unsqueeze(1),
            batch["stochastic"].float().unsqueeze(1),
            n_features(batch["n"]),
            unsure.float().unsqueeze(1),
            batch["k"].float().unsqueeze(1) / K_WARMUP,
            l1,
        ],
        dim=1,
    )


class CountGate(nn.Module):
    def __init__(self, d_hidden: int = 64) -> None:
        super().__init__()
        self.config: dict[str, Any] = dict(d_hidden=d_hidden)
        self.net = mlp(GATE_DIM, d_hidden, 1)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        """Gate g in (0, 1) [B]: the weight of the Q1-pipeline counts."""
        return torch.sigmoid(self.net(feats)).squeeze(1)


class CountsModel(nn.Module):
    """CountsNet + CountGate in one checkpoint (`models/counts.pt`)."""

    def __init__(self, embed_dim: int = 192, d_rule: int = 256, d_hidden: int = 512, gate_hidden: int = 64) -> None:
        super().__init__()
        self.config: dict[str, Any] = dict(embed_dim=embed_dim, d_rule=d_rule, d_hidden=d_hidden, gate_hidden=gate_hidden)
        self.net = CountsNet(embed_dim, d_rule, d_hidden)
        self.gate = CountGate(gate_hidden)


__all__ = [
    "CountsModel",
    "GATE_DIM",
    "POP_DIM",
    "CountGate",
    "CountsNet",
    "CountsQueryDataset",
    "gate_features",
    "pop_from_batch",
    "population_features",
]

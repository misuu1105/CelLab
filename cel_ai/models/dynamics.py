"""Q2 + Q5 dynamics model: ``(S_0:k, R) -> regime, period, T, stable, t_stable``.

`DynamicsNet` (one class, ``family="clause"`` or ``"agent"``)
---------------------------------------------------------------
Input channels (per cell), built on device from the uint8 warmup frames:

- clause: the K_WARMUP frame one-hots [K x C_MAX] (zero on padded frames) |
  the last valid frame one-hot [C_MAX] | K-1 "changed" masks between
  consecutive valid frames | K frame-mask channels
- agent: the same with colour one-hots, plus 4 ant channels per frame and for
  the last frame.

Spatial padding matches the rule's boundary: circular (toroidal / Langton
wrap), constant with the fixed state's one-hot (fixed) or replicate
(reflective; numpy "symmetric" at width 1). A conv stem, `n_blocks` residual
blocks (3x3 conv, GroupNorm, FiLM from the rule vector, GELU) and global
avg + max pooling give a trajectory embedding (`embed`), concatenated with r
and fed to the heads:

- ``regime``: 4 classes (`cel_ai.dataset.REGIMES`), CE with class weights
- ``period``: classes `PERIOD_CLASSES` + "other", CE when a cycle exists
- ``log_t``: log1p(T); Huber when the cycle is known, hinge
  ``max(0, log1p(horizon) - y)`` for ``no_cycle_within_limit``
- ``stable``: p_stable logit, BCE
- ``log_t_stable``: log1p(t_stable), Huber on stable samples

The rule encoder is the same class as the step-4 stepper's and is initialised
from its checkpoint (`load_encoder_from`), then fine-tuned.

`predict` applies the consistency rules at inference:

- stochastic rules always get ``stochastic_no_exact_cycle`` (the rule's
  stochastic flag is known from the spec), deterministic rules never do;
- deterministic: stable <=> regime fixed_point <=> L = 1, and t_stable = T + 1
  (the oracle's Q2 step is the first t with S_t == S_{t-1}, i.e. T + 1);
- periodic: L = the most likely concrete period class > 1;
- stochastic: stable and t_stable come from their own heads.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from cel_ai.dataset import REGIMES
from cel_ai.models.rule_encoder import ClauseRuleEncoder, LangtonRuleEncoder, mlp
from cel_ai.models.stepper import B_FIXED, B_TOROIDAL, langton_wrap
from cel_ai.rule_embedding import C_MAX
from cel_ai.torch_data import K_WARMUP, NUM_DIRECTIONS, ant_channels, one_hot

PERIOD_CLASSES: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8, 10, 12, 24, 32)
PERIOD_OTHER = len(PERIOD_CLASSES)  # index of the "other" class
N_PERIOD = len(PERIOD_CLASSES) + 1
R_FIXED, R_PERIODIC, R_NO_CYCLE, R_STOCHASTIC = (REGIMES.index(r) for r in REGIMES)


def period_class(L: torch.Tensor) -> torch.Tensor:
    """Period L (long, -1 = none) -> class index (PERIOD_OTHER for any other L)."""
    out = torch.full_like(L, PERIOD_OTHER)
    for i, p in enumerate(PERIOD_CLASSES):
        out[L == p] = i
    return out


def pad_features(x: torch.Tensor, boundary: torch.Tensor, fill: torch.Tensor) -> torch.Tensor:
    """Width-1 pad of features ``[B, C, H, W]``: circular / constant ``fill`` [B, C] / replicate per sample."""
    h, w = x.shape[-2:]
    circ = F.pad(x, (1, 1, 1, 1), mode="circular")
    rep = F.pad(x, (1, 1, 1, 1), mode="replicate")
    border = torch.ones(h + 2, w + 2, dtype=x.dtype, device=x.device)
    border[1:-1, 1:-1] = 0
    fix = F.pad(x, (1, 1, 1, 1)) + border * fill[:, :, None, None]
    bnd = boundary.view(-1, 1, 1, 1)
    return torch.where(bnd == B_TOROIDAL, circ, torch.where(bnd == B_FIXED, fix, rep))


class _PadConv(nn.Module):
    """3x3 conv with boundary-aware padding; hidden features are padded with zero fill."""

    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, 3)

    def forward(self, x: torch.Tensor, boundary: torch.Tensor, fill: torch.Tensor | None = None) -> torch.Tensor:
        if fill is None:
            fill = torch.zeros(x.shape[0], x.shape[1], dtype=x.dtype, device=x.device)
        return self.conv(pad_features(x, boundary, fill))


class ResFiLMBlock(nn.Module):
    def __init__(self, c: int, d_rule: int) -> None:
        super().__init__()
        self.c1 = _PadConv(c, c)
        self.n1 = nn.GroupNorm(8, c)
        self.film = nn.Linear(d_rule, 2 * c)
        self.c2 = _PadConv(c, c)
        self.n2 = nn.GroupNorm(8, c)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, r: torch.Tensor, boundary: torch.Tensor) -> torch.Tensor:
        g, b = self.film(r)[:, :, None, None].chunk(2, dim=1)
        z = F.gelu(self.n1(self.c1(x, boundary)) * (1 + g) + b)
        return F.gelu(x + self.n2(self.c2(z, boundary)))


def warmup_channels(
    frames: torch.Tensor,
    frame_mask: torch.Tensor,
    ants: torch.Tensor | None = None,
    fixed_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Warmup frames [B, K, H, W] (+ ants [B, K, 3]) -> (channels [B, C_in, H, W], fixed-pad fill [B, C_in])."""
    b, k, h, w = frames.shape
    m = frame_mask.to(torch.float32)
    oh = one_hot(frames, C_MAX, frame_mask)  # [B, K, C, H, W]
    last_idx = frame_mask.long().sum(1) - 1  # [B]
    ar = torch.arange(b, device=frames.device)
    last = oh[ar, last_idx]  # [B, C, H, W]
    changed = (frames[:, 1:] != frames[:, :-1]).float() * (m[:, 1:] * m[:, :-1])[:, :, None, None]
    masks = m[:, :, None, None].expand(b, k, h, w)
    parts = [oh.flatten(1, 2), last]
    fill_parts: list[torch.Tensor] = []
    if fixed_state is not None:
        fs = F.one_hot(fixed_state.long(), C_MAX).float()  # [B, C]
        fill_parts = [(m[:, :, None] * fs[:, None, :]).flatten(1), fs]
    else:
        fill_parts = [torch.zeros(b, k * C_MAX, device=frames.device), torch.zeros(b, C_MAX, device=frames.device)]
    if ants is not None:
        ac = ant_channels(ants, h, w).to(frames.device)  # [B, K, 4, H, W]
        parts += [ac.flatten(1, 2), ac[ar, last_idx]]
        fill_parts.append(torch.zeros(b, (k + 1) * NUM_DIRECTIONS, device=frames.device))
    parts += [changed, masks]
    fill_parts += [torch.zeros(b, k - 1, device=frames.device), m]
    return torch.cat(parts, dim=1), torch.cat(fill_parts, dim=1)


class DynamicsNet(nn.Module):
    """Q2 + Q5 model; see the module docstring."""

    def __init__(
        self,
        family: str = "clause",
        width: int = 96,
        n_blocks: int = 5,
        d_model: int = 128,
        d_rule: int = 256,
        encoder_layers: int = 2,
        d_head: int = 256,
    ) -> None:
        super().__init__()
        if family not in ("clause", "agent"):
            raise ValueError(f"unknown family {family!r}")
        self.config: dict[str, Any] = dict(
            family=family,
            width=width,
            n_blocks=n_blocks,
            d_model=d_model,
            d_rule=d_rule,
            encoder_layers=encoder_layers,
            d_head=d_head,
        )
        self.family = family
        k = K_WARMUP
        if family == "clause":
            self.encoder: nn.Module = ClauseRuleEncoder(d_model=d_model, d_rule=d_rule, n_layers=encoder_layers)
            c_in = (k + 1) * C_MAX + (k - 1) + k
        else:
            self.encoder = LangtonRuleEncoder(d_rule=d_rule)
            c_in = (k + 1) * (C_MAX + NUM_DIRECTIONS) + (k - 1) + k
        self.c_in = c_in
        self.stem = _PadConv(c_in, width)
        self.blocks = nn.ModuleList(ResFiLMBlock(width, d_rule) for _ in range(n_blocks))
        self.embed_dim = 2 * width
        self.trunk = mlp(2 * width + d_rule, d_head, d_head)
        self.heads = nn.ModuleDict(
            {
                "regime": nn.Linear(d_head, len(REGIMES)),
                "period": nn.Linear(d_head, N_PERIOD),
                "log_t": nn.Linear(d_head, 1),
                "stable": nn.Linear(d_head, 1),
                "log_t_stable": nn.Linear(d_head, 1),
            }
        )

    def _rule(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.family == "clause":
            r, _, _ = self.encoder(batch["rule"])
            return r
        return self.encoder(batch["rule"])

    def _boundary(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.family == "clause":
            return batch["boundary"]
        # Langton: wrap -> circular, halt/bounce -> zero (constant) pad
        return torch.where(langton_wrap(batch["rule"]), B_TOROIDAL, B_FIXED)

    def features(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """(trajectory embedding [B, 2*width], rule vector r [B, d_rule])."""
        r = self._rule(batch)
        bnd = self._boundary(batch)
        if self.family == "clause":
            x, fill = warmup_channels(batch["frames"], batch["frame_mask"], fixed_state=batch["fixed_state"])
        else:
            x, fill = warmup_channels(batch["frames"], batch["frame_mask"], ants=batch["ants"])
        z = F.gelu(self.stem(x, bnd, fill))
        for blk in self.blocks:
            z = blk(z, r, bnd)
        emb = torch.cat([z.mean((2, 3)), z.amax((2, 3))], dim=1)
        return emb, r

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        emb, r = self.features(batch)
        h = F.gelu(self.trunk(torch.cat([emb, r], dim=1)))
        out = {k: head(h) for k, head in self.heads.items()}
        for k in ("log_t", "stable", "log_t_stable"):
            out[k] = out[k].squeeze(-1)
        out["embed"] = emb
        return out

    @torch.no_grad()
    def predict(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Consistent Q2/Q5 answers; see the module docstring. -1 means "none"."""
        out = self(batch)
        stoch = batch["stochastic"].bool()
        logits = out["regime"].clone()
        logits[stoch, :] = -1e4
        logits[stoch, R_STOCHASTIC] = 0
        logits[~stoch, R_STOCHASTIC] = -1e4
        regime = logits.argmax(1)
        T = torch.expm1(out["log_t"].clamp(min=0)).round().long()
        pl = out["period"].clone()
        pl[:, 0] = -1e4  # periodic => L > 1
        pl[:, PERIOD_OTHER] = -1e4
        periods = torch.tensor(PERIOD_CLASSES, device=pl.device)
        L_per = periods[pl.argmax(1)]
        fixed, periodic = regime == R_FIXED, regime == R_PERIODIC
        has_cycle = fixed | periodic
        L = torch.where(fixed, torch.ones_like(T), torch.where(periodic, L_per, torch.full_like(T, -1)))
        T = torch.where(has_cycle, T, torch.full_like(T, -1))
        p_stable = torch.sigmoid(out["stable"])
        stable = torch.where(stoch, p_stable > 0.5, fixed)
        t_st_head = torch.expm1(out["log_t_stable"].clamp(min=0)).round().long()
        t_stable = torch.where(stoch, torch.where(stable, t_st_head, -1), torch.where(fixed, T + 1, -1))
        return {
            "regime": regime,
            "regime_probs": torch.softmax(logits, 1),
            "has_cycle": has_cycle,
            "T": T,
            "L": L,
            "period_other_prob": torch.softmax(out["period"], 1)[:, PERIOD_OTHER],
            "stable": stable,
            "p_stable": p_stable,
            "t_stable": t_stable,
            "embed": out["embed"],
        }

    def load_encoder_from(self, stepper_ckpt: str | Path) -> int:
        """Copy ``encoder.*`` weights from a step-4 stepper checkpoint; returns the tensors copied."""
        payload = torch.load(Path(stepper_ckpt), map_location="cpu", weights_only=True)
        enc = {k.removeprefix("encoder."): v for k, v in payload["state_dict"].items() if k.startswith("encoder.")}
        self.encoder.load_state_dict(enc)
        return len(enc)


__all__ = [
    "N_PERIOD",
    "PERIOD_CLASSES",
    "PERIOD_OTHER",
    "DynamicsNet",
    "pad_features",
    "period_class",
    "warmup_channels",
]

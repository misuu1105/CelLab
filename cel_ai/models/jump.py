"""Direct-jump ablation for Q1: ``f(S_0:k, R, N) -> S_N`` in one forward pass.

`JumpNet` is a small U-Net over the same warmup channels as `DynamicsNet`
(`warmup_channels`), with boundary-aware padding and FiLM conditioning on the
rule vector r plus an embedding of log N. It exists to measure what one-shot
prediction can do against the rollout pipeline (`cel_ai.q1`): for rules that
are computationally irreducible it should fall back towards "copy the last
frame" as N grows, which is the point of the ablation.

Outputs next-state logits ``[B, C_MAX, H, W]`` masked to num_states, and for
the agent family also the 5-way ant head of `LangtonStepper`.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from cel_ai.models.dynamics import ResFiLMBlock, _PadConv, warmup_channels
from cel_ai.models.rule_encoder import ClauseRuleEncoder, LangtonRuleEncoder, mlp
from cel_ai.models.stepper import ANT_CLASSES, B_FIXED, B_TOROIDAL, langton_wrap, state_mask_logits
from cel_ai.rule_embedding import C_MAX
from cel_ai.torch_data import K_WARMUP, NUM_DIRECTIONS

N_FREQS = 8


def n_features(n: torch.Tensor) -> torch.Tensor:
    """log N features [B, 1 + 2 * N_FREQS]: scaled log1p(N) plus sin/cos at several scales."""
    x = torch.log1p(n.float()).unsqueeze(1)  # up to ~14 for N = 1e6
    freqs = 2.0 ** torch.arange(N_FREQS, device=n.device).float() / 8.0
    return torch.cat([x / 14.0, torch.sin(x * freqs), torch.cos(x * freqs)], dim=1)


class JumpNet(nn.Module):
    def __init__(
        self,
        family: str = "clause",
        width: int = 64,
        d_model: int = 128,
        d_rule: int = 256,
        encoder_layers: int = 2,
    ) -> None:
        super().__init__()
        self.config: dict[str, Any] = dict(
            family=family, width=width, d_model=d_model, d_rule=d_rule, encoder_layers=encoder_layers
        )
        self.family = family
        k = K_WARMUP
        if family == "clause":
            self.encoder: nn.Module = ClauseRuleEncoder(d_model=d_model, d_rule=d_rule, n_layers=encoder_layers)
            c_in = (k + 1) * C_MAX + (k - 1) + k
        else:
            self.encoder = LangtonRuleEncoder(d_rule=d_rule)
            c_in = (k + 1) * (C_MAX + NUM_DIRECTIONS) + (k - 1) + k
        self.n_mlp = mlp(1 + 2 * N_FREQS, d_rule, d_rule)
        w = width
        self.stem = _PadConv(c_in, w)
        self.e0 = ResFiLMBlock(w, d_rule)
        self.e1 = ResFiLMBlock(w, d_rule)
        self.e2 = ResFiLMBlock(w, d_rule)
        self.mid = ResFiLMBlock(w, d_rule)
        self.u1 = nn.Conv2d(2 * w, w, 1)
        self.d1 = ResFiLMBlock(w, d_rule)
        self.u0 = nn.Conv2d(2 * w, w, 1)
        self.d0 = ResFiLMBlock(w, d_rule)
        self.head = nn.Conv2d(w, C_MAX, 1)
        self.ant_head = nn.Conv2d(w, ANT_CLASSES, 1) if family == "agent" else None

    def load_encoder_from(self, ckpt: str) -> int:
        payload = torch.load(ckpt, map_location="cpu", weights_only=True)
        enc = {k.removeprefix("encoder."): v for k, v in payload["state_dict"].items() if k.startswith("encoder.")}
        self.encoder.load_state_dict(enc)
        return len(enc)

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.family == "clause":
            r, _, _ = self.encoder(batch["rule"])
            bnd = batch["boundary"]
            x, fill = warmup_channels(batch["frames"], batch["frame_mask"], fixed_state=batch["fixed_state"])
        else:
            r = self.encoder(batch["rule"])
            bnd = torch.where(langton_wrap(batch["rule"]), B_TOROIDAL, B_FIXED)
            x, fill = warmup_channels(batch["frames"], batch["frame_mask"], ants=batch["ants"])
        c = r + self.n_mlp(n_features(batch["n"]))
        z0 = self.e0(F.gelu(self.stem(x, bnd, fill)), c, bnd)
        z1 = self.e1(F.avg_pool2d(z0, 2), c, bnd)
        z2 = self.mid(self.e2(F.avg_pool2d(z1, 2), c, bnd), c, bnd)
        y1 = F.interpolate(z2, size=z1.shape[-2:], mode="nearest")
        y1 = self.d1(self.u1(torch.cat([y1, z1], 1)), c, bnd)
        y0 = F.interpolate(y1, size=z0.shape[-2:], mode="nearest")
        y0 = self.d0(self.u0(torch.cat([y0, z0], 1)), c, bnd)
        logits = state_mask_logits(self.head(y0), batch["num_states"])
        return logits, (self.ant_head(y0) if self.ant_head is not None else None)


__all__ = ["JumpNet", "n_features"]

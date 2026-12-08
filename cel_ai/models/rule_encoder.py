"""Rule encoders: the rule embedding R -> a rule vector r (+ per-clause tokens).

- `ClauseRuleEncoder` (clause family): an MLP over the global block, plus a
  small transformer over the K_MAX clause slots. Slots get a learned position
  embedding, so the first-match-wins order is visible to the model, and empty
  slots are masked out (the mask comes from `split_rule`, i.e. the same layout
  as `rule_embedding_parts`). Outputs ``r`` [B, d_rule], the clause tokens
  [B, K_MAX, d_model] and the clause mask [B, K_MAX].
- `LangtonRuleEncoder` (agent family): an MLP over `langton_embedding`.

Both are reused by later steps (dynamics, counts), which may initialise from
the stepper's encoder weights.
"""

from __future__ import annotations

import torch
from torch import nn

from cel_ai.rule_embedding import CLAUSE_DIM, GLOBAL_DIM, K_MAX, LANGTON_DIM
from cel_ai.torch_data import split_rule


def mlp(d_in: int, d_hidden: int, d_out: int, layers: int = 2) -> nn.Sequential:
    """Linear-GELU stack with `layers` linear layers."""
    mods: list[nn.Module] = []
    d = d_in
    for _ in range(layers - 1):
        mods += [nn.Linear(d, d_hidden), nn.GELU()]
        d = d_hidden
    mods.append(nn.Linear(d, d_out))
    return nn.Sequential(*mods)


class ClauseRuleEncoder(nn.Module):
    """Flat clause embedding [B, EMBED_DIM] -> (r [B, d_rule], tokens [B, K, d_model], mask [B, K])."""

    def __init__(self, d_model: int = 128, d_rule: int = 256, n_layers: int = 2, n_heads: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_rule = d_rule
        self.global_mlp = mlp(GLOBAL_DIM, d_model, d_model)
        self.clause_in = mlp(CLAUSE_DIM, d_model, d_model)
        self.pos = nn.Parameter(torch.zeros(K_MAX, d_model))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=2 * d_model, dropout=0.0, batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.out = mlp(2 * d_model, d_rule, d_rule)

    def forward(self, rule: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g, clauses, mask = split_rule(rule)
        # A rule with no clauses (identity) would leave every key masked -> NaN; keep slot 0 visible.
        attn_mask = mask.clone()
        attn_mask[~mask.any(dim=1), 0] = True
        tok = self.clause_in(clauses) + self.pos
        tok = self.norm(self.transformer(tok, src_key_padding_mask=~attn_mask))
        m = attn_mask.unsqueeze(-1).to(tok.dtype)
        pooled = (tok * m).sum(1) / m.sum(1)
        r = self.out(torch.cat([self.global_mlp(g), pooled], dim=-1))
        return r, tok, attn_mask


class LangtonRuleEncoder(nn.Module):
    """Langton embedding [B, LANGTON_DIM] -> r [B, d_rule]."""

    def __init__(self, d_rule: int = 128, d_hidden: int = 128) -> None:
        super().__init__()
        self.d_rule = d_rule
        self.net = mlp(LANGTON_DIM, d_hidden, d_rule, layers=3)

    def forward(self, rule: torch.Tensor) -> torch.Tensor:
        return self.net(rule)


__all__ = ["ClauseRuleEncoder", "LangtonRuleEncoder", "mlp"]

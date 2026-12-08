"""Q1 one-step neural steppers: ``(S_t, R) -> S_{t+1}``.

`ClauseStepper` (clause family: lifelike, generations, forest_fire, custom)
--------------------------------------------------------------------------
1. A **fixed, non-learned** count conv (`neighbor_counts`) computes, for every
   state s, the number of neighbours in state s, with the rule's neighbourhood
   and boundary. It matches `cel_core.grid.neighbor_count` exactly:
   toroidal -> circular pad, fixed -> constant pad with the one-hot of
   `fixed_boundary_state`, reflective -> numpy ``mode="symmetric"``, which for a
   width-1 pad repeats the edge cell, i.e. torch ``mode="replicate"``.
2. Per-cell features: state one-hot [C_MAX] | counts / max_n [C_MAX] and, with
   ``count_onehot=True`` (default), the one-hot of every count value
   [C_MAX x (MAX_COUNT + 1)]. The last block has the same layout as the clause
   count masks in R, so "count of state j is in the clause's range" is linear
   in it; the scalar form alone needs learned thresholds.
3. Per-cell (1x1 conv == per-cell Linear) residual MLP blocks, FiLM-conditioned
   on the rule vector r from `ClauseRuleEncoder`. With ``cross_attn=True`` every
   block is followed by a cross-attention from each cell to the clause tokens
   (the ablation flag of the plan).
4. Next-state logits [B, C_MAX, H, W], masked to ``num_states``.

Stochastic rules are trained on the sampled next state, so the softmax learns
the per-cell transition probabilities (`cel_ai.canonical.clause_transition_probs`
is the exact reference used by the metrics).

`LangtonStepper` (agent family)
-------------------------------
Inputs: colour one-hot [C_MAX] | ant channels [4] (`ant_channels`) | the
per-cell turn one-hot [4] looked up from R for the cell's colour (a fixed,
non-learned gather, the agent-family analogue of the count conv). A FiLM-1x1
stem, two 3x3 convs (circular pad for ``border_policy="wrap"``, zero pad
otherwise) and FiLM-1x1 blocks give two heads:

- next colour logits [B, C_MAX, H, W], masked to ``num_states``
- a per-cell 5-way ant head [B, 5, H, W]: 0 = no ant, 1 + d = ant with
  direction d (N, E, S, W = `cel_core.types.Direction`).

`decode_ant` turns the ant head into one (y, x, dir) per grid: the argmax over
all cells and directions of ``logit[1 + d] - logit[0]``.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from cel_ai.models.rule_encoder import ClauseRuleEncoder, LangtonRuleEncoder
from cel_ai.rule_embedding import C_MAX, MAX_COUNT
from cel_ai.torch_data import NUM_DIRECTIONS, ant_channels, one_hot

NEG_INF = -1e4  # finite "minus infinity" (safe in fp16/MPS softmax)

# Index orders match cel_ai.rule_embedding._BOUNDARIES / _NEIGHBORHOODS.
B_TOROIDAL, B_FIXED, B_REFLECTIVE = 0, 1, 2
N_MOORE, N_VON_NEUMANN = 0, 1

_MOORE = torch.tensor([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=torch.float32)
_VON_NEUMANN = torch.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=torch.float32)


# ------------------------------------------------------------------ fixed count conv


def pad_boundary(x: torch.Tensor, boundary: torch.Tensor, fixed_state: torch.Tensor) -> torch.Tensor:
    """Width-1 pad of a one-hot grid ``[B, C, H, W]`` with a per-sample boundary.

    boundary [B] (0 toroidal, 1 fixed, 2 reflective); fixed_state [B] (used for
    fixed only: the border cells are the one-hot of that state).
    """
    b, c, h, w = x.shape
    circ = F.pad(x, (1, 1, 1, 1), mode="circular")
    rep = F.pad(x, (1, 1, 1, 1), mode="replicate")
    border = torch.ones(h + 2, w + 2, dtype=x.dtype, device=x.device)
    border[1:-1, 1:-1] = 0
    fixed_oh = F.one_hot(fixed_state.long(), c).to(x.dtype)  # [B, C]
    fix = F.pad(x, (1, 1, 1, 1)) + border * fixed_oh[:, :, None, None]
    bnd = boundary.view(b, 1, 1, 1)
    return torch.where(bnd == B_TOROIDAL, circ, torch.where(bnd == B_FIXED, fix, rep))


def neighbor_counts(
    x: torch.Tensor, boundary: torch.Tensor, neighborhood: torch.Tensor, fixed_state: torch.Tensor
) -> torch.Tensor:
    """Per-state neighbour counts ``[B, C, H, W]`` (float) of a one-hot grid ``[B, C, H, W]``.

    Equal to ``cel_core.grid.neighbor_count(grid, state=s, ...)`` for every s.
    """
    b, c, h, w = x.shape
    p = pad_boundary(x, boundary, fixed_state).reshape(b * c, 1, h + 2, w + 2)
    kernels = torch.stack([_MOORE, _VON_NEUMANN]).unsqueeze(1).to(x.device, x.dtype)  # [2, 1, 3, 3]
    both = F.conv2d(p, kernels).reshape(b, c, 2, h, w)
    nb = neighborhood.long().view(b, 1, 1, 1, 1).expand(b, c, 1, h, w)
    return both.gather(2, nb).squeeze(2)


def state_mask_logits(logits: torch.Tensor, num_states: torch.Tensor) -> torch.Tensor:
    """Set the logits of states >= num_states to NEG_INF; logits ``[B, C, H, W]``."""
    c = logits.shape[1]
    invalid = torch.arange(c, device=logits.device)[None, :] >= num_states.view(-1, 1)
    return logits.masked_fill(invalid[:, :, None, None], NEG_INF)


# ------------------------------------------------------------------ blocks


class FiLMBlock(nn.Module):
    """Pre-norm residual MLP on per-cell features ``[B, N, d]``, FiLM-modulated by r [B, d_rule]."""

    def __init__(self, d: int, d_rule: int, d_hidden: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d_hidden)
        self.film = nn.Linear(d_rule, 2 * d_hidden)
        self.fc2 = nn.Linear(d_hidden, d)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, h: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(r).unsqueeze(1).chunk(2, dim=-1)
        z = self.fc1(self.norm(h)) * (1 + gamma) + beta
        return h + self.fc2(F.gelu(z))


class CrossAttnBlock(nn.Module):
    """Every cell attends to the clause tokens (pre-norm, residual)."""

    def __init__(self, d: int, d_tok: int, n_heads: int = 4) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, kdim=d_tok, vdim=d_tok, batch_first=True)

    def forward(self, h: torch.Tensor, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        out, _ = self.attn(self.norm(h), tokens, tokens, key_padding_mask=~mask, need_weights=False)
        return h + out


# ------------------------------------------------------------------ clause stepper


class ClauseStepper(nn.Module):
    """One-step stepper for the clause family; see the module docstring."""

    def __init__(
        self,
        d_cell: int = 128,
        d_hidden: int = 256,
        n_blocks: int = 4,
        d_model: int = 128,
        d_rule: int = 256,
        encoder_layers: int = 2,
        cross_attn: bool = False,
        count_onehot: bool = True,
    ) -> None:
        super().__init__()
        self.config: dict[str, Any] = dict(
            d_cell=d_cell,
            d_hidden=d_hidden,
            n_blocks=n_blocks,
            d_model=d_model,
            d_rule=d_rule,
            encoder_layers=encoder_layers,
            cross_attn=cross_attn,
            count_onehot=count_onehot,
        )
        self.encoder = ClauseRuleEncoder(d_model=d_model, d_rule=d_rule, n_layers=encoder_layers)
        self.count_onehot = count_onehot
        d_in = 2 * C_MAX + (C_MAX * (MAX_COUNT + 1) if count_onehot else 0)
        self.inp = nn.Linear(d_in, d_cell)
        self.blocks = nn.ModuleList(FiLMBlock(d_cell, d_rule, d_hidden) for _ in range(n_blocks))
        self.xattn = (
            nn.ModuleList(CrossAttnBlock(d_cell, d_model) for _ in range(n_blocks)) if cross_attn else None
        )
        self.norm = nn.LayerNorm(d_cell)
        self.out = nn.Linear(d_cell, C_MAX)

    def cell_features(
        self, state: torch.Tensor, boundary: torch.Tensor, neighborhood: torch.Tensor, fixed_state: torch.Tensor
    ) -> torch.Tensor:
        """uint8/long grid [B, H, W] -> per-cell features [B, H*W, d_in]."""
        x = one_hot(state, C_MAX)
        counts = neighbor_counts(x, boundary, neighborhood, fixed_state)
        max_n = torch.where(neighborhood == N_MOORE, 8.0, 4.0).to(x.dtype).view(-1, 1, 1, 1)
        feats = [x, counts / max_n]
        if self.count_onehot:
            b, c, h, w = counts.shape
            oh = F.one_hot(counts.round().long(), MAX_COUNT + 1)  # [B, C, H, W, 9]
            feats.append(oh.permute(0, 1, 4, 2, 3).reshape(b, c * (MAX_COUNT + 1), h, w).to(x.dtype))
        f = torch.cat(feats, dim=1)
        return f.flatten(2).transpose(1, 2)

    def forward(
        self,
        state: torch.Tensor,
        rule: torch.Tensor,
        num_states: torch.Tensor,
        boundary: torch.Tensor,
        neighborhood: torch.Tensor,
        fixed_state: torch.Tensor,
        cells: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Next-state logits [B, C_MAX, H, W] (masked to num_states).

        `cells` [B, M] (flat cell indices) evaluates only those cells and returns
        [B, C_MAX, M]. After the count conv the model is per-cell, so training on
        a uniform random subset of cells is unbiased and much cheaper.
        """
        b, h, w = state.shape
        r, tokens, mask = self.encoder(rule)
        f = self.cell_features(state, boundary, neighborhood, fixed_state)
        if cells is not None:
            f = f.gather(1, cells.unsqueeze(-1).expand(-1, -1, f.shape[-1]))
        z = self.inp(f)
        for i, blk in enumerate(self.blocks):
            z = blk(z, r)
            if self.xattn is not None:
                z = self.xattn[i](z, tokens, mask)
        logits = self.out(self.norm(z)).transpose(1, 2)
        if cells is None:
            logits = logits.reshape(b, C_MAX, h, w)
        else:
            logits = logits.unsqueeze(-1)  # [B, C, M, 1] so the 4D state mask applies
        logits = state_mask_logits(logits, num_states)
        return logits if cells is None else logits.squeeze(-1)

    def forward_batch(self, batch: dict[str, torch.Tensor], cells: torch.Tensor | None = None) -> torch.Tensor:
        """`forward` on a `StepPairDataset` / `OnTheFlyStepDataset` batch already on the device."""
        return self(
            batch["state"],
            batch["rule"],
            batch["num_states"],
            batch["boundary"],
            batch["neighborhood"],
            batch["fixed_state"],
            cells,
        )


# ------------------------------------------------------------------ Langton stepper

_N_TURNS = 4  # R, L, N, U (cel_ai.rule_embedding._TURNS)
_N_POLICIES = 3  # wrap, halt, bounce
ANT_CLASSES = 1 + NUM_DIRECTIONS


def langton_turn_table(rule: torch.Tensor) -> torch.Tensor:
    """Langton R [B, LANGTON_DIM] -> per-colour turn one-hot [B, C_MAX, 4]."""
    return rule[:, : C_MAX * _N_TURNS].reshape(-1, C_MAX, _N_TURNS)


def langton_wrap(rule: torch.Tensor) -> torch.Tensor:
    """Langton R -> bool [B], True for ``border_policy="wrap"``."""
    return rule[:, C_MAX * _N_TURNS] > 0.5


class LangtonStepper(nn.Module):
    """One-step stepper for Langton's ant / turmites; see the module docstring."""

    def __init__(self, d: int = 64, d_hidden: int = 128, n_blocks: int = 2, d_rule: int = 128) -> None:
        super().__init__()
        self.config: dict[str, Any] = dict(d=d, d_hidden=d_hidden, n_blocks=n_blocks, d_rule=d_rule)
        self.encoder = LangtonRuleEncoder(d_rule=d_rule)
        d_in = C_MAX + NUM_DIRECTIONS + _N_TURNS
        self.inp = nn.Linear(d_in, d)
        self.pre = nn.ModuleList(FiLMBlock(d, d_rule, d_hidden) for _ in range(n_blocks))
        self.conv1 = nn.Conv2d(d, d, 3)
        self.conv2 = nn.Conv2d(d, d, 3)
        self.post = nn.ModuleList(FiLMBlock(d, d_rule, d_hidden) for _ in range(n_blocks))
        self.norm = nn.LayerNorm(d)
        self.colour_head = nn.Linear(d, C_MAX)
        self.ant_head = nn.Linear(d, ANT_CLASSES)

    @staticmethod
    def _pad(x: torch.Tensor, wrap: torch.Tensor) -> torch.Tensor:
        circ = F.pad(x, (1, 1, 1, 1), mode="circular")
        zero = F.pad(x, (1, 1, 1, 1))
        return torch.where(wrap.view(-1, 1, 1, 1), circ, zero)

    def forward(
        self, state: torch.Tensor, ant: torch.Tensor, rule: torch.Tensor, num_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (colour logits [B, C_MAX, H, W] masked, ant logits [B, 5, H, W])."""
        b, h, w = state.shape
        r = self.encoder(rule)
        col = one_hot(state, C_MAX)  # [B, C, H, W]
        ants = ant_channels(ant, h, w).to(col.device)
        turn = torch.einsum("bchw,bct->bthw", col, langton_turn_table(rule))
        x = torch.cat([col, ants, turn], dim=1).flatten(2).transpose(1, 2)  # [B, HW, d_in]
        z = self.inp(x)
        for blk in self.pre:
            z = blk(z, r)
        wrap = langton_wrap(rule)
        zi = z.transpose(1, 2).reshape(b, -1, h, w)
        zi = zi + self.conv2(self._pad(F.gelu(self.conv1(self._pad(zi, wrap))), wrap))
        z = zi.flatten(2).transpose(1, 2)
        for blk in self.post:
            z = blk(z, r)
        z = self.norm(z)
        colour = self.colour_head(z).transpose(1, 2).reshape(b, C_MAX, h, w)
        ant_logits = self.ant_head(z).transpose(1, 2).reshape(b, ANT_CLASSES, h, w)
        return state_mask_logits(colour, num_states), ant_logits

    def forward_batch(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        return self(batch["state"], batch["ant"], batch["rule"], batch["num_states"])


def ant_scores(ant_logits: torch.Tensor) -> torch.Tensor:
    """Per-(cell, direction) ant score ``logit[1 + d] - logit[0]``, flattened to [B, 4*H*W]
    in (dir, y, x) order."""
    return (ant_logits[:, 1:] - ant_logits[:, :1]).flatten(1)


def ant_target_index(ant: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """(y, x, dir) [B, 3] -> flat index into `ant_scores` order."""
    return ant[:, 2] * (h * w) + ant[:, 0] * w + ant[:, 1]


def decode_ant(ant_logits: torch.Tensor) -> torch.Tensor:
    """Ant head [B, 5, H, W] -> predicted ant (y, x, dir) [B, 3] (one ant per grid)."""
    _, _, h, w = ant_logits.shape
    idx = ant_scores(ant_logits).argmax(dim=1)
    d, rest = idx // (h * w), idx % (h * w)
    return torch.stack([rest // w, rest % w, d], dim=1)


def ant_cell_target(ant: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """(y, x, dir) [B, 3] -> per-cell 5-way target [B, H, W] (0 = no ant)."""
    b = ant.shape[0]
    tgt = torch.zeros(b, h, w, dtype=torch.long, device=ant.device)
    valid = ant[:, 2] >= 0
    idx = torch.nonzero(valid).squeeze(1)
    tgt[idx, ant[idx, 0], ant[idx, 1]] = 1 + ant[idx, 2]
    return tgt


__all__ = [
    "ANT_CLASSES",
    "ClauseStepper",
    "CrossAttnBlock",
    "FiLMBlock",
    "LangtonStepper",
    "ant_cell_target",
    "ant_scores",
    "ant_target_index",
    "decode_ant",
    "langton_turn_table",
    "neighbor_counts",
    "pad_boundary",
    "state_mask_logits",
]

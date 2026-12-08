"""Q4 inference: predicted cell counts per state at step N.

``predict_counts`` runs, for a `QueryDataset`-style batch:

1. the frozen dynamics model (trajectory embedding, rule vector r, regime probabilities),
2. `CountsNet` on the population features -> proportions p_net,
3. the step-6 Q1 pipeline -> bincount of its state (probability-map sums for
   stochastic rules) -> proportions p_pipe,
4. `CountGate` -> g; counts = (g * p_pipe + (1 - g) * p_net) * H * W.

It returns all three count vectors so evaluations can compare them.

Finding: on every split, for both families, the Q1-pipeline counts alone had a
lower MAE than the gated mix (the gate learned to sit near 1 but never chose
better than "always the pipeline"). `AIAnswerer` therefore uses
``counts_pipeline`` as the Q4 answer and reports the gated and CountsNet values
as details. CountsNet stays as the no-rollout ablation for the report.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from cel_ai.models.counts import CountsModel, gate_features, pop_from_batch
from cel_ai.models.dynamics import DynamicsNet
from cel_ai.q1 import Q1Pipeline, Q1Result


@dataclass
class CountsResult:
    counts: torch.Tensor  # [B, C_MAX] float, gated
    counts_net: torch.Tensor  # CountsNet alone
    counts_pipeline: torch.Tensor  # Q1-pipeline bincount alone
    gate: torch.Tensor  # [B] weight of the pipeline
    q1: Q1Result


def counts_net_logp(model: CountsModel, dynamics: DynamicsNet, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """CountsNet log-proportions plus the dynamics prediction it used."""
    with torch.no_grad():
        dp = dynamics.predict(batch)
        emb = dp["embed"]
        r = dynamics._rule(batch)
    pop = batch["pop"] if "pop" in batch else pop_from_batch(batch).to(emb.device)
    return model.net(pop, emb, r, batch), dp


@torch.inference_mode()
def predict_counts(
    model: CountsModel, pipeline: Q1Pipeline, batch: dict[str, torch.Tensor], q1: Q1Result | None = None
) -> CountsResult:
    dev = pipeline.device
    b = {k: v.to(dev) for k, v in batch.items()}
    assert pipeline.dynamics is not None
    logp, dp = counts_net_logp(model, pipeline.dynamics, b)
    hw = b["frames"].shape[-1] * b["frames"].shape[-2]
    p_net = logp.exp()
    if q1 is None:
        q1 = pipeline.predict_batch(b)
    p_pipe = q1.probs.to(dev).float().sum((2, 3)) / hw
    feats = gate_features(b, dp["regime_probs"], dp["period_other_prob"], q1.unsure, p_net, p_pipe)
    g = model.gate(feats)
    p = g[:, None] * p_pipe + (1 - g[:, None]) * p_net
    return CountsResult(p * hw, p_net * hw, p_pipe * hw, g, q1)


__all__ = ["CountsResult", "counts_net_logp", "predict_counts"]

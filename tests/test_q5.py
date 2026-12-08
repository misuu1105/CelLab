"""Q2/Q5 refinement (`cel_ai.q5`): candidate lags and the stepper-rollout period search."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from cel_ai.models.dynamics import N_PERIOD, PERIOD_CLASSES  # noqa: E402
from cel_ai.q5 import _search, candidate_lags  # noqa: E402
from cel_ai.rule_embedding import C_MAX  # noqa: E402


class _FakePipe:
    """A 'stepper' on uniform grids: value v -> v + 1, wrapping from T + L - 1 back to T."""

    family = "clause"

    def __init__(self, T: int, L: int) -> None:
        self.T, self.L = T, L

    def _step_logits(self, state, ant, ctx):  # noqa: ANN001, ANN202
        nxt = torch.where(state + 1 >= self.T + self.L, torch.full_like(state, self.T), state + 1)
        return torch.nn.functional.one_hot(nxt, C_MAX).permute(0, 3, 1, 2).float(), None


def _batch(k: int = 1) -> dict:
    frames = torch.zeros(1, 4, 3, 3, dtype=torch.uint8)
    for i in range(1, k):
        frames[0, i] = i  # warmup frames follow the same map (valid while i < T + L)
    z = torch.zeros(1, dtype=torch.long)
    return {"frames": frames, "k": torch.tensor([k]), "rule": z, "num_states": z, "boundary": z, "neighborhood": z, "fixed_state": z}


def _logits_for(periods: list[int]) -> torch.Tensor:
    lg = torch.zeros(1, N_PERIOD)
    for rank, p in enumerate(periods):
        lg[0, PERIOD_CLASSES.index(p)] = 10.0 - rank
    return lg


def test_candidate_lags_include_one_topk_and_lcm() -> None:
    c = candidate_lags(_logits_for([4, 6, 2]), top_k=3)[0].tolist()
    assert c[0] == 1
    assert c[1:4] == [4, 6, 2]
    assert c[4] == 12  # lcm(4, 6)


@pytest.mark.parametrize(("T", "L", "cands", "k"), [(5, 1, [1, 2], 1), (3, 4, [1, 4], 1), (0, 3, [1, 3], 2), (7, 2, [1, 8], 4)])
def test_search_finds_exact_transient_and_period(T: int, L: int, cands: list[int], k: int) -> None:
    fT, fL = _search(_FakePipe(T, L), _batch(k), torch.tensor([cands]), torch.tensor([64]))
    assert (int(fT[0]), int(fL[0])) == (T, L)  # lag 8 refines to the true period 2


def test_search_misses_a_period_no_candidate_divides() -> None:
    fT, fL = _search(_FakePipe(2, 5), _batch(), torch.tensor([[1, 2, 4]]), torch.tensor([64]))
    assert (int(fT[0]), int(fL[0])) == (-1, -1)


def test_search_respects_max_steps() -> None:
    fT, _ = _search(_FakePipe(10, 3), _batch(), torch.tensor([[1, 3]]), torch.tensor([12]))
    assert int(fT[0]) == -1  # the cycle closes at t = 13 > 12
    fT, _ = _search(_FakePipe(10, 3), _batch(), torch.tensor([[1, 3]]), torch.tensor([13]))
    assert int(fT[0]) == 10

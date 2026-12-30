# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_MOE_ROUTING_SIMULATION_SKIP_MASKED: in the routing simulation, rows a
real router sends to no expert (padding, rows a model marks unread) get expert
id -1 and weight 0, and every other row's simulated routing is unchanged."""

import pytest
import torch

from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
from vllm.model_executor.layers.fused_moe.router import (
    routing_simulator_router as rsr,
)

NUM_TOKENS = 24
NUM_EXPERTS = 512
TOP_K = 10


def _mask(rows: list[int]) -> torch.Tensor:
    mask = torch.zeros(NUM_TOKENS, dtype=torch.bool)
    mask[rows] = True
    return mask


def _route(
    monkeypatch,
    skip_masked: bool,
    padding: torch.Tensor | None = None,
    row_mask_fn=None,
    seed: int = 0,
):
    monkeypatch.setenv("VLLM_MOE_ROUTING_SIMULATION_STRATEGY", "uniform_random")
    monkeypatch.setenv(
        "VLLM_MOE_ROUTING_SIMULATION_SKIP_MASKED", "1" if skip_masked else "0"
    )
    monkeypatch.setattr(
        rsr,
        "get_moe_padding_mask",
        lambda n: None if padding is None else padding[:n],
    )
    router = rsr.RoutingSimulatorRouter(
        top_k=TOP_K,
        global_num_experts=NUM_EXPERTS,
        kernel_routing_method_type=RoutingMethodType.Renormalize,
    )
    if row_mask_fn is not None:
        router.row_mask_fn = row_mask_fn
    hidden_states = torch.zeros(NUM_TOKENS, 8)
    router_logits = torch.zeros(NUM_TOKENS, NUM_EXPERTS)
    torch.manual_seed(seed)
    weights, ids = router.select_experts(
        hidden_states=hidden_states,
        router_logits=router_logits,
        topk_indices_dtype=torch.int32,
    )
    return router, weights, ids


@pytest.mark.parametrize("seed", [0, 1])
def test_flag_off_ignores_mask(monkeypatch, seed):
    padding = _mask(list(range(6, NUM_TOKENS)))
    router, w_off, ids_off = _route(monkeypatch, False, padding, seed=seed)
    _, w_ref, ids_ref = _route(monkeypatch, False, None, seed=seed)
    assert not router.masks_padding
    assert (ids_off >= 0).all()
    assert torch.equal(ids_off, ids_ref)
    assert torch.equal(w_off, w_ref)


@pytest.mark.parametrize("seed", [0, 1])
def test_masked_rows_route_to_no_expert(monkeypatch, seed):
    # DP dummy-batch shape: 6 real rows, 18 padding rows.
    padding = _mask(list(range(6, NUM_TOKENS)))
    router, w_on, ids_on = _route(monkeypatch, True, padding, seed=seed)
    _, w_off, ids_off = _route(monkeypatch, False, padding, seed=seed)
    assert router.masks_padding
    assert (ids_on[padding] == -1).all()
    assert (w_on[padding] == 0).all()
    # Real rows: bitwise the same simulated routing as without the flag.
    assert torch.equal(ids_on[~padding], ids_off[~padding])
    assert torch.equal(w_on[~padding], w_off[~padding])
    assert ids_on.dtype == ids_off.dtype == torch.int32
    assert ids_on.is_contiguous() and w_on.is_contiguous()


def test_row_mask_fn_replaces_padding_mask(monkeypatch):
    unread = _mask([0, 1, 2, 3, 4])
    seen = []

    def row_mask_fn(n):
        seen.append(n)
        return unread[:n]

    _, w_on, ids_on = _route(monkeypatch, True, None, row_mask_fn=row_mask_fn)
    _, w_off, ids_off = _route(monkeypatch, False, None)
    assert seen == [NUM_TOKENS]
    assert (ids_on[unread] == -1).all() and (w_on[unread] == 0).all()
    assert torch.equal(ids_on[~unread], ids_off[~unread])
    assert torch.equal(w_on[~unread], w_off[~unread])


def test_no_mask_changes_nothing(monkeypatch):
    _, w_on, ids_on = _route(monkeypatch, True, None)
    _, w_off, ids_off = _route(monkeypatch, False, None)
    assert torch.equal(ids_on, ids_off)
    assert torch.equal(w_on, w_off)

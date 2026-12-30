# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nemotron Shortcut MoE under the routing simulation with
VLLM_MOE_ROUTING_SIMULATION_SKIP_MASKED: the layer hands the simulator its
router's row mask, so padding rows run no experts while every other row's
output is exactly as without the flag."""

import pytest
import torch

from vllm.config import get_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.fused_moe.router.routing_simulator_router import (
    RoutingSimulatorRouter,
)
from vllm.models.nemotron_shortcut.nvidia import path_counters
from vllm.models.nemotron_shortcut.nvidia.moe import NemotronShortcutMoE
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype

from ..utils import build, make_config

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Triton experts need CUDA"
)


@pytest.fixture(autouse=True)
def _forward_context(dist_init, workspace_init):
    with torch.inference_mode(), set_forward_context(None, get_current_vllm_config()):
        yield


@pytest.fixture
def simulated_moe(monkeypatch):
    monkeypatch.setenv("VLLM_MOE_ROUTING_SIMULATION_STRATEGY", "uniform_random")
    monkeypatch.setenv("VLLM_MOE_ROUTING_SIMULATION_SKIP_MASKED", "1")
    config = make_config(
        moe_router_bias_space="logit", moe_shared_expert_intermediate_size=None
    )
    with set_default_torch_dtype(torch.bfloat16):
        moe = build(lambda: NemotronShortcutMoE(config))
    router = moe.runner.router
    assert isinstance(router, RoutingSimulatorRouter)
    assert router.skip_masked and router.masks_padding
    assert router.row_mask_fn == moe._simulated_routing_row_mask
    return moe, router, config


def _forward(moe, routed, shared, is_padding, seed):
    torch.manual_seed(seed)
    if is_padding is None:
        return moe(routed, shared)
    with set_forward_context(None, get_current_vllm_config(), is_padding=is_padding):
        return moe(routed, shared)


@pytest.mark.parametrize("seed", [0, 1])
def test_simulated_padding_rows_get_no_experts(simulated_moe, monkeypatch, seed):
    """Padding rows run no experts; real rows come out bitwise as without the
    flag (the same simulated draws), and the path counter sees the mask."""
    moe, router, config = simulated_moe
    monkeypatch.setattr(path_counters, "ENABLED", True)
    monkeypatch.setattr(path_counters, "STATS", {})
    routed = torch.randn(40, config.hidden_size, device="cuda", dtype=torch.bfloat16)
    shared = torch.randn_like(routed)
    is_padding = torch.zeros(routed.size(0), dtype=torch.bool, device="cuda")
    is_padding[29:] = True
    is_padding[3] = True
    real = ~is_padding

    router.skip_masked = False
    unmasked = _forward(moe, routed, shared, is_padding, seed)
    assert not path_counters.STATS
    router.skip_masked = True
    masked = _forward(moe, routed, shared, is_padding, seed)

    assert torch.equal(masked[real], unmasked[real])
    assert not torch.equal(masked[is_padding], unmasked[is_padding])
    assert path_counters.STATS.get("routing_sim_mask.masked.eager") == 1


def test_simulation_without_a_mask_is_unchanged(simulated_moe, monkeypatch):
    moe, router, config = simulated_moe
    monkeypatch.setattr(path_counters, "ENABLED", True)
    monkeypatch.setattr(path_counters, "STATS", {})
    routed = torch.randn(16, config.hidden_size, device="cuda", dtype=torch.bfloat16)
    shared = torch.randn_like(routed)
    router.skip_masked = False
    reference = _forward(moe, routed, shared, None, 0)
    router.skip_masked = True
    output = _forward(moe, routed, shared, None, 0)
    assert torch.equal(output, reference)
    assert path_counters.STATS.get("routing_sim_mask.none.eager") == 1

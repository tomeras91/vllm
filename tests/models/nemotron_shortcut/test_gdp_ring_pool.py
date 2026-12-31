# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The GDP replay contract's ring pool (VLLM_NS_GDP_RING_POOL): when it applies,
that the state groups then reserve no speculative blocks, and the verify's
slot tables (s_0 from the running column, the ring row from the request slot,
in the builder's row order). The kernels and the engine schedule are covered
by test_gdp_replay.py (pooled arms). The slot tables need CUDA (they key their
cache on graph capture); the rest runs on CPU."""

import types

import pytest
import torch

from vllm.model_executor.layers.mamba.abstract import get_mamba_num_speculative_blocks
from vllm.models.nemotron_shortcut.nvidia import gdp_replay

NULL = 0
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _config(prefix_caching=True, k=2, arch="Nemotron4ForConditionalGeneration",
            replayssm=False):
    return types.SimpleNamespace(
        cache_config=types.SimpleNamespace(
            enable_prefix_caching=prefix_caching, use_replayssm=replayssm,
            use_kda_recoverssm=False,
        ),
        model_config=types.SimpleNamespace(architectures=[arch]),
        num_spec_tokens_for_verification=k,
    )


@pytest.fixture
def pool_env(monkeypatch):
    monkeypatch.setenv("VLLM_MAMBA_DEFERRED_COMMIT", "1")
    monkeypatch.setenv("VLLM_NS_GDP_RING_POOL", "1")
    return monkeypatch


def test_ring_pool_off_by_default(monkeypatch):
    monkeypatch.delenv("VLLM_NS_GDP_RING_POOL", raising=False)
    monkeypatch.setenv("VLLM_MAMBA_DEFERRED_COMMIT", "1")
    cfg = _config()
    assert not gdp_replay.ring_pool_applies(cfg)
    assert get_mamba_num_speculative_blocks(cfg) == 2


def test_ring_pool_needs_deferred_commit(pool_env):
    pool_env.setenv("VLLM_MAMBA_DEFERRED_COMMIT", "0")
    assert not gdp_replay.ring_pool_applies(_config())
    assert get_mamba_num_speculative_blocks(_config()) == 2


@pytest.mark.parametrize(
    ("kw", "applies"),
    [
        ({}, True),
        ({"k": 3}, True),
        ({"k": 1}, False),  # the replay kernels need K >= 2
        ({"prefix_caching": False}, False),  # the hooks are align-mode ones
        ({"arch": "Qwen3NextForCausalLM"}, False),
    ],
)
def test_ring_pool_applies(pool_env, kw, applies):
    cfg = _config(**kw)
    assert gdp_replay.ring_pool_applies(cfg) == applies
    k = cfg.num_spec_tokens_for_verification
    assert get_mamba_num_speculative_blocks(cfg) == (0 if applies else k)


def test_replayssm_keeps_its_own_zero(pool_env):
    cfg = _config(replayssm=True)
    assert not gdp_replay.ring_pool_applies(cfg)
    assert get_mamba_num_speculative_blocks(cfg) == 0


def _replay(row_req):
    """A GdpReplay stand-in with only what spec_rows reads."""
    return types.SimpleNamespace(
        row_req=torch.tensor(row_req, dtype=torch.int32), device=torch.device("cpu")
    )


def _md(num_prefills, masks=None, contiguous=False):
    return types.SimpleNamespace(
        num_prefills=num_prefills,
        spec_sequence_masks_cpu=None if masks is None else torch.tensor(masks),
        is_spec_prefix_contiguous=contiguous,
    )


def test_spec_rows_follow_the_builder_row_order():
    rep = _replay([7, 3, 5, 0, 2, 9, 0, 0])
    rows = gdp_replay.GdpReplay.spec_rows
    # Decode-only and spec-first batches: the leading rows (padding included).
    assert rows(rep, _md(0), 4).tolist() == [7, 3, 5, 0]
    assert rows(rep, _md(2, [True, True, False, False], True), 2).tolist() == [7, 3]
    # Spec rows scattered among prefills: gathered by the host mask.
    md = _md(3, [False, True, False, True, True, False])
    assert rows(rep, md, 3).tolist() == [3, 0, 2]


@cuda
def test_slot_tables_with_ring_pool():
    from vllm.models.nemotron_shortcut.nvidia.gdp import NemotronShortcutGDPMixer

    rep = _replay([4, 1, 6, 6])
    rep.spec_rows = types.MethodType(gdp_replay.GdpReplay.spec_rows, rep)
    mixer = types.SimpleNamespace(ring_pool=torch.zeros(1), gdp_replay=rep)
    # 0 speculative blocks: one column, the running block (NULL in padding rows).
    md = types.SimpleNamespace(
        spec_state_indices_tensor=torch.tensor([[11], [12], [13], [NULL]]),
        num_accepted_tokens=torch.tensor([1, 2, 3, 1]),
        num_prefills=0,
        spec_sequence_masks_cpu=None,
        is_spec_prefix_contiguous=False,
    )
    s0, ring, acc = NemotronShortcutGDPMixer._replay_slot_tables(mixer, md, 4)
    assert s0.tolist() == [11, 12, 13, -1]
    assert ring.tolist() == [4, 1, 6, 6]
    assert acc.tolist() == [1, 2, 3, 1]
    assert s0.dtype == ring.dtype == acc.dtype == torch.int32


@cuda
def test_spec_window_tables_with_one_state_column():
    """With a ring pool the builder's state table has one column per request
    (no speculative blocks): the window tables must not index past it."""
    from vllm.models.nemotron_shortcut.nvidia.gdp import NemotronShortcutGDPMixer

    mixer = types.SimpleNamespace(gdp_replay=_replay([0, 1]))
    md = types.SimpleNamespace(
        spec_state_indices_tensor=torch.tensor([[11], [12]]),
        num_accepted_tokens=torch.tensor([3, 2]),
        spec_query_start_loc=torch.tensor([0, 3, 5]),
    )
    dst, slots, read = NemotronShortcutGDPMixer._spec_slot_tables(mixer, md, 5, 2, 3)
    assert dst.tolist() == [0, 1, 2, 3, 4] and slots is None and read is None


@cuda
def test_slot_tables_ring_in_last_spec_slot():
    from vllm.models.nemotron_shortcut.nvidia.gdp import NemotronShortcutGDPMixer

    mixer = types.SimpleNamespace(ring_pool=None, gdp_replay=None)
    md = types.SimpleNamespace(
        spec_state_indices_tensor=torch.tensor([[11, 21, 31], [NULL, NULL, NULL]]),
        num_accepted_tokens=torch.tensor([2, 1]),
    )
    s0, ring, acc = NemotronShortcutGDPMixer._replay_slot_tables(mixer, md, 2)
    assert s0.tolist() == [11, -1] and ring.tolist() == [31, -1]

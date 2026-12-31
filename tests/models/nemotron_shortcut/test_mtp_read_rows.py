# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_NS_MTP_READ_ROWS: the MTP draft prefill's work after attention on its
read rows only, with DP on the all-gather/reduce-scatter transport. Runs on
CPU: DP ranks are emulated in one process with row-local stand-in experts, so
the read rows must come out bitwise equal to the uncompacted forward's."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import (
    DPMetadata,
    ForwardContext,
    get_forward_context,
    override_forward_context,
)
from vllm.model_executor.layers.fused_moe.router.base_router import (
    get_moe_padding_mask,
)
from vllm.models.nemotron_shortcut.nvidia import mtp_rows, path_counters
from vllm.models.nemotron_shortcut.nvidia.moe.layer import NemotronShortcutMoE
from vllm.models.nemotron_shortcut.nvidia.moe.runner import (
    NemotronShortcutMoERunner,
    _Combined,
    _compact_padding,
    _compacted_forward_context,
    _dp_read_row_sizes,
    _DPCompaction,
    _scatter_rows,
)
from vllm.models.nemotron_shortcut.nvidia.mtp import (
    NemotronShortcutMultiTokenPredictor,
)
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)

HIDDEN = 8
NUM_EXPERTS = 16
# The projection op is registered for the platform's device only.
DEVICE = current_platform.device_type
TOP_K = 3


@pytest.fixture
def counters(monkeypatch):
    monkeypatch.setattr(path_counters, "ENABLED", True)
    monkeypatch.setattr(path_counters, "STATS", {})
    return path_counters.STATS


@contextmanager
def _context(num_tokens_across_dp: list[int] | None):
    dp_metadata = None
    if num_tokens_across_dp is not None:
        dp_metadata = DPMetadata(torch.tensor(num_tokens_across_dp, dtype=torch.int32))
    ctx = ForwardContext(
        no_compile_layers={}, attn_metadata={}, slot_mapping={}, dp_metadata=dp_metadata
    )
    with override_forward_context(ctx):
        yield ctx


def _runner(rows: torch.Tensor | None, dp_rank: int, early: bool = False):
    """The state `_dp_compaction` reads."""
    return SimpleNamespace(
        _dp_read_rows=rows,
        early_experts=early,
        moe_config=SimpleNamespace(dp_rank=dp_rank),
    )


# ----------------------------------------------------------------- the bound
@pytest.mark.parametrize(
    "dp_size,mode,num_reqs,expected",
    [
        # Without DP: the batch's requests, as before.
        (1, CUDAGraphMode.NONE, 7, 7),
        (1, CUDAGraphMode.FULL, 7, 7),
        # A FULL capture passes the graph's request bound, the same on every rank.
        (4, CUDAGraphMode.FULL, 112, 112),
        # Otherwise the request cap, whatever this rank's requests.
        (4, CUDAGraphMode.NONE, 37, 16),
        (4, CUDAGraphMode.PIECEWISE, 1, 16),
    ],
)
def test_prefill_passes_a_dp_consistent_bound(
    monkeypatch, dp_size, mode, num_reqs, expected
):
    seen = []

    def prefill(self, *args, **kwargs):
        seen.append(("prefill", args, kwargs))

    monkeypatch.setattr(TargetDependentARSpeculator, "_prefill", prefill)
    spec = MTPSpeculator.__new__(MTPSpeculator)
    spec.dp_size = dp_size
    spec.max_num_reqs = 16
    spec.last_token_indices = torch.arange(200)
    spec.set_prefill_read_rows = lambda rows: seen.append(
        ("rows", None if rows is None else rows.numel())
    )
    # The capture's positional call and propose's keyword call.
    spec._prefill(num_reqs, 999, None, None, None, mode)
    spec._prefill(
        num_reqs, 999, None, None, num_tokens_across_dp=None,
        cudagraph_runtime_mode=mode, skip_sample=True,
    )  # fmt: skip
    for i in range(2):
        rows, call, reset = seen[3 * i : 3 * i + 3]
        assert rows == ("rows", expected)
        assert call[1] == (num_reqs, 999, None, None, None, mode)
        assert reset == ("rows", None)
    assert seen[4][2] == {"skip_sample": True}


# ------------------------------------------------------------ DP compaction
def test_sizes_compact_only_ranks_that_read_at_most_half():
    across = torch.tensor([3000, 40, 1100, 1024], dtype=torch.int32)
    sizes = _dp_read_row_sizes(512, across)
    assert sizes.tolist() == [512, 40, 512, 512]
    assert sizes.dtype == across.dtype
    graph = torch.tensor([336] * 4, dtype=torch.int32)
    assert _dp_read_row_sizes(112, graph).tolist() == [112] * 4
    assert _dp_read_row_sizes(169, graph).tolist() == [336] * 4


def test_compact_padding_keeps_a_first_row_of_zero():
    rows = torch.tensor([0, 5, 9, 0, 0])
    assert _compact_padding(rows).tolist() == [False, False, False, True, True]
    rows = torch.tensor([4, 0, 0])
    assert _compact_padding(rows).tolist() == [False, True, True]


def test_scatter_writes_each_read_row_once():
    rows = torch.tensor([0, 3, 7, 0, 0])
    compact = torch.arange(1, 6, dtype=torch.float32)[:, None].repeat(1, 2)
    out = _scatter_rows(compact, rows, 9)
    assert out.shape == (9, 2)
    assert out[0].tolist() == [1, 1]  # not overwritten by the padding
    assert out[3].tolist() == [2, 2]
    assert out[7].tolist() == [3, 3]
    others = torch.ones(9, dtype=torch.bool)
    others[[0, 3, 7]] = False
    assert out[others].eq(0).all()


def test_compacted_context_sets_the_collective_sizes_and_restores(counters):
    rows = torch.tensor([2, 5, 0, 0])
    with _context([12, 12, 12, 12]) as ctx:
        original = ctx.dp_metadata
        compaction = NemotronShortcutMoERunner._dp_compaction(_runner(rows, 1), 12)
        assert compaction is not None and compaction.rows is rows
        with _compacted_forward_context(compaction):
            dp = get_forward_context().dp_metadata
            with dp.sp_local_sizes(1, 1, True):
                # What the all-gather and reduce-scatter read.
                assert dp.get_chunk_sizes_across_dp_rank() == [4, 4, 4, 4]
            padding = get_forward_context().is_padding.tolist()
            assert padding == [False, False, True, True]
        assert ctx.dp_metadata is original and ctx.is_padding is None
    assert counters == {"mtp_read_rows.moe_rows_dp.eager": 1}


def test_peer_compaction_changes_only_the_sizes(counters):
    with _context([3000, 40]):
        compaction = NemotronShortcutMoERunner._dp_compaction(
            _runner(torch.zeros(32, dtype=torch.int64), 1), 40
        )
    assert compaction is not None and compaction.rows is None
    assert compaction.sizes.tolist() == [32, 40]
    assert counters == {"mtp_read_rows.moe_peer_dp.eager": 1}


def test_router_masks_exactly_the_compact_padding_rows():
    """Real routing and the routing simulation (with its skip-masked flag) both
    take the router's row mask; under compaction it is the compact padding."""
    rows = torch.tensor([0, 7, 3, 0, 0])
    with _context([12, 12]):
        compaction = NemotronShortcutMoERunner._dp_compaction(_runner(rows, 0), 12)
        with _compacted_forward_context(compaction):
            expected = [False, False, False, True, True]
            assert get_moe_padding_mask(rows.numel()).tolist() == expected
            moe = SimpleNamespace(draft_prefill=None)
            mask = NemotronShortcutMoE.routing_row_mask(moe, rows.numel())
            assert mask.tolist() == expected


def test_no_compaction_without_dp_metadata_rows_or_with_early_experts():
    rows = torch.zeros(4, dtype=torch.int64)
    with _context(None):
        assert NemotronShortcutMoERunner._dp_compaction(_runner(rows, 0), 12) is None
    with _context([12, 12]):
        assert NemotronShortcutMoERunner._dp_compaction(_runner(None, 0), 12) is None
        early = _runner(rows, 0, early=True)
        assert NemotronShortcutMoERunner._dp_compaction(early, 12) is None
        # Above half the rows on every rank: nothing changes.
        runner = _runner(torch.zeros(7, dtype=torch.int64), 0)
        assert NemotronShortcutMoERunner._dp_compaction(runner, 12) is None


def _route(x: torch.Tensor, is_padding: torch.Tensor | None):
    """Row-local routing; padding rows get no expert (VLLM_MOE_SKIP_PADDING)."""
    # Elementwise, so no GEMM tiling can depend on the row count.
    logits = torch.cat((x, -x), dim=1) * torch.arange(1, NUM_EXPERTS + 1)
    weights, ids = logits.sigmoid().topk(TOP_K)
    if is_padding is not None:
        ids = ids.masked_fill(is_padding[:, None], -1)
        weights = weights.masked_fill(is_padding[:, None], 0)
    return weights, ids


def _local_experts(x, weights, ids, rank, dp_size):
    """This rank's experts' (unreduced) output: row-local and in a fixed order,
    so a row's result does not depend on the other rows."""
    per_rank = NUM_EXPERTS // dp_size
    out = torch.zeros_like(x)
    for expert in range(rank * per_rank, (rank + 1) * per_rank):
        hit = (ids == expert).float()
        w = (weights * hit).sum(-1, keepdim=True)
        out = out + w * torch.tanh(x * (expert + 1) / NUM_EXPERTS)
    return out


def _dp_forward(xs, rows_bound, read_rows):
    """Every rank's routed output, emulating the transport's collectives with
    the sizes each rank's forward context gives them."""
    dp_size = len(xs)
    across = [x.shape[0] for x in xs]
    inputs, compactions, sizes_seen = [], [], []
    for rank, x in enumerate(xs):
        rows = None
        if read_rows is not None:
            rows = torch.zeros(rows_bound, dtype=torch.int64)
            rows[: len(read_rows[rank])] = torch.tensor(read_rows[rank])
        with _context(across):
            compaction = NemotronShortcutMoERunner._dp_compaction(
                _runner(rows, rank), x.shape[0]
            )
            with _compacted_forward_context(compaction):
                ctx = get_forward_context()
                with ctx.dp_metadata.sp_local_sizes(1, 1, True):
                    sizes_seen.append(ctx.dp_metadata.get_chunk_sizes_across_dp_rank())
                is_padding = ctx.is_padding
        if compaction is not None and compaction.rows is not None:
            x = x.index_select(0, compaction.rows)
        assert x.shape[0] == sizes_seen[-1][rank]
        inputs.append((x, *_route(x, is_padding)))
        compactions.append(compaction)
    # Every rank sizes the collectives alike.
    assert all(s == sizes_seen[0] for s in sizes_seen)
    sizes = sizes_seen[0]
    gathered = [torch.cat([t[i] for t in inputs]) for i in range(3)]
    partial = [_local_experts(*gathered, r, dp_size) for r in range(dp_size)]
    offsets = [0]
    for size in sizes:
        offsets.append(offsets[-1] + size)
    outputs = []
    for rank in range(dp_size):
        out = sum(p[offsets[rank] : offsets[rank + 1]] for p in partial)
        compaction = compactions[rank]
        if compaction is not None and compaction.rows is not None:
            out = _scatter_rows(out, compaction.rows, compaction.num_tokens)
        outputs.append(out)
    return outputs, sizes


@pytest.mark.parametrize(
    "across,read_rows,rows_bound,expected_sizes",
    [
        # FULL decode graph, K=5: six rows per request; rank 3 is a dummy.
        (
            [24, 24, 24, 24],
            [[5, 11, 17, 23], [0, 5], [5, 11, 17], [0]],
            4,
            [4, 4, 4, 4],
        ),
        # Eager mixed step: rank 1 keeps its rows, the others compact.
        (
            [300, 9, 120, 64],
            [[0, 40, 41, 299], [2, 5, 8], [7, 60, 119], [63]],
            32,
            [32, 9, 32, 32],
        ),
    ],
)
def test_dp_compaction_matches_the_full_forward_on_read_rows(
    across, read_rows, rows_bound, expected_sizes
):
    torch.manual_seed(0)
    xs = [torch.randn(n, HIDDEN) for n in across]
    full, full_sizes = _dp_forward(xs, rows_bound, None)
    compact, sizes = _dp_forward(xs, rows_bound, read_rows)
    assert full_sizes == across
    assert sizes == expected_sizes
    for rank, rows in enumerate(read_rows):
        read = torch.zeros(across[rank], dtype=torch.bool)
        read[rows] = True
        torch.testing.assert_close(
            compact[rank][read], full[rank][read], atol=0, rtol=0
        )
        if sizes[rank] < across[rank]:
            assert compact[rank][~read].eq(0).all()
        else:
            torch.testing.assert_close(compact[rank], full[rank], atol=0, rtol=0)


# ---------------------------------------------------- runner stage wiring
class _RouteRecorder:
    """The parts of a runner `_route` calls, recording what they see."""

    def __init__(self):
        self.seen = {}
        self.routed_experts = SimpleNamespace(_ensure_moe_quant_config_init=lambda: 0)
        self._quant_method = SimpleNamespace(topk_indices_dtype=None)
        self.router = SimpleNamespace(select_experts=self._select)

    def apply_routed_input_transform(self, x):
        self.seen["transform_rows"] = x.shape[0]
        return x * 2, x

    def _maybe_pad_hidden_states(self, block_input, x):
        return x, None, None

    def _sequence_parallel_context(self):
        ctx = get_forward_context()
        return ctx.dp_metadata.sp_local_sizes(1, 1, True)

    def _maybe_dispatch(self, x, logits):
        sizes = get_forward_context().dp_metadata.get_chunk_sizes_across_dp_rank()
        self.seen["dispatch_sizes"] = sizes
        return x, logits, None

    def _select(self, hidden_states, router_logits, topk_indices_dtype):
        self.seen["padding"] = get_moe_padding_mask(hidden_states.shape[0])
        return _route(hidden_states, self.seen["padding"])


def test_route_compacts_before_the_input_transform():
    rows = torch.tensor([3, 9, 0, 0])
    x = torch.randn(12, HIDDEN)
    logits = torch.randn(12, NUM_EXPERTS)
    rec = _RouteRecorder()
    with _context([12, 30]):
        compaction = NemotronShortcutMoERunner._dp_compaction(_runner(rows, 0), 12)
        routed = NemotronShortcutMoERunner._route(
            rec, x, logits, dispatch=False, compaction=compaction
        )
        assert get_forward_context().is_padding is None
    assert rec.seen["transform_rows"] == 4
    assert rec.seen["dispatch_sizes"] == [4, 4]
    assert rec.seen["padding"].tolist() == [False, False, True, True]
    assert routed.compaction is compaction
    torch.testing.assert_close(routed.hidden_states, x[rows] * 2, atol=0, rtol=0)


class _FinishRecorder:
    """The parts of a runner `_finish_impl` calls (non-split, stock finish)."""

    def __init__(self, combined):
        self._slot = 0
        self._combined = [combined]
        self.moe_config = SimpleNamespace()
        self._fused_output_is_reduced = False
        self.transform_rows = None

    def _maybe_reduce_routed_output_before_transform(self, output, reduced):
        return output, False

    def _maybe_reduce_shared_expert_output(self, shared, reduced):
        return shared

    def _maybe_apply_routed_scale_to_output(self, shared, output):
        return shared, output * 3

    def apply_routed_output_transform(self, output):
        self.transform_rows = output.shape[0]
        return output + 1

    def _maybe_reduce_final_output(self, output, trunc, reduced):
        return output


def test_finish_scatters_after_the_output_transform():
    rows = torch.tensor([0, 6, 2, 0])
    latent = torch.randn(4, HIDDEN)
    shared = torch.randn(7, HIDDEN)
    compaction = _DPCompaction(rows, 7, torch.tensor([4, 4]), _compact_padding(rows))
    combined = _Combined(latent, None, None, compaction=compaction)
    rec = _FinishRecorder(combined)
    out = NemotronShortcutMoERunner._finish_impl(rec, shared)
    assert rec.transform_rows == 4
    expected = shared.clone()
    expected[[0, 6, 2]] += latent[:3] * 3 + 1
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    assert rec._combined == [None]


# ------------------------------------------------------ dense projections
class _Linear(nn.Module):
    """A vLLM-style linear: returns (output, bias)."""

    def __init__(self, prefix: str, n_in: int, n_out: int):
        super().__init__()
        self.prefix = prefix
        self.bias = None
        self.output_size_per_partition = n_out
        self.weight = nn.Parameter(
            torch.randn(n_out, n_in, device=DEVICE), requires_grad=False
        )

    def forward(self, x):
        return x @ self.weight.t(), None


@pytest.fixture
def linear():
    layer = _Linear("test_mtp_read_rows.proj", HIDDEN, 5)
    reference = _Linear("unused", HIDDEN, 5)
    reference.weight = layer.weight
    mtp_rows.wrap(layer)
    yield layer, reference
    mtp_rows.set_rows(None)


def test_projection_runs_on_the_read_rows_when_at_most_half_are_read(linear, counters):
    layer, reference = linear
    x = torch.randn(9, HIDDEN, device=DEVICE)
    rows = torch.tensor([0, 4, 0, 0], device=DEVICE)
    mtp_rows.set_rows(rows)
    out, bias = layer(x)
    assert bias is None and out.shape == (9, 5)
    # Each read row as the projection of the read rows gives it.
    expected = reference(x[torch.tensor([0, 4], device=DEVICE)])[0]
    torch.testing.assert_close(out[[0, 4]], expected, atol=0, rtol=0)
    unread = torch.ones(9, dtype=torch.bool, device=DEVICE)
    unread[[0, 4]] = False
    assert out[unread].eq(0).all()
    assert counters == {"mtp_read_rows.linear_rows.eager": 1}


def test_projection_runs_on_every_row_otherwise(linear, counters):
    layer, reference = linear
    x = torch.randn(7, HIDDEN, device=DEVICE)
    for rows in (
        None,
        torch.tensor([1, 2, 3, 0], device=DEVICE),
        torch.zeros(0, dtype=torch.int64, device=DEVICE),
    ):
        mtp_rows.set_rows(rows)
        torch.testing.assert_close(layer(x)[0], reference(x)[0], atol=0, rtol=0)
    assert counters == {"mtp_read_rows.linear_all.eager": 3}


def test_projection_fake_keeps_the_row_count(linear):
    layer, _ = linear
    mtp_rows.set_rows(torch.tensor([0, 1]))
    x = torch.randn(9, HIDDEN)
    out = mtp_rows._linear_fake(x, layer.prefix)
    assert out.shape == (9, 5) and out.dtype == x.dtype


def test_predictor_passes_the_rows_only_when_enabled():
    calls = []
    runner = SimpleNamespace(set_dp_read_rows=lambda r: calls.append(("dp", r)))
    experts = SimpleNamespace(set_read_rows=lambda r: calls.append(("tp", r)))
    moe = SimpleNamespace(experts=experts, runner=runner)
    model = SimpleNamespace(
        layers={"0": SimpleNamespace(block=SimpleNamespace(moe=moe))},
        _read_rows_dp=False,
    )
    rows = torch.tensor([1, 2])
    try:
        NemotronShortcutMultiTokenPredictor.set_prefill_read_rows(model, rows)
        assert calls == [("tp", rows)] and mtp_rows.compact_rows(4) is None
        model._read_rows_dp = True
        calls.clear()
        NemotronShortcutMultiTokenPredictor.set_prefill_read_rows(model, rows)
        assert calls == [("tp", rows), ("dp", rows)]
        assert mtp_rows.compact_rows(4) is rows
        assert mtp_rows.compact_rows(3) is None
    finally:
        mtp_rows.set_rows(None)

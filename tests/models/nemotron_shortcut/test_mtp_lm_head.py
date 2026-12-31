# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The vocab-sharded greedy draft head picks the token the stock path picks:
`greedy_argmax` over the full row (NaN as -inf, lowest token id on ties).

The DP and TP protocols run with one thread per rank and an in-process
all-gather, on CPU (torch reductions) and, when present, on CUDA (the Triton
kernels). The head's GEMM is exact here (small dyadic inputs, float64
accumulation), so every logit is the same at every shape and any difference
comes from the protocol: padding, gather layout, shard offsets, tie breaks.
Whether the engine's FP8 GEMM computes each logit the same way at the sharded
shape is measured in the engine with VLLM_NS_MTP_VOCAB_SHARD_CHECK=1.

With TRITON_INTERPRET=1 (and triton installed), the Triton kernels also run
on CPU through the interpreter.
"""

import ast
import importlib.util
import inspect
import os
import threading
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from vllm.model_executor.layers import logits_processor as logits_processor_module
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.models.nemotron_shortcut.nvidia import mtp_lm_head as mlh
from vllm.v1.worker.gpu.sample import greedy_argmax as greedy_argmax_module

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
HIDDEN = 16


def ref_tokens(logits: torch.Tensor) -> torch.Tensor:
    """greedy_argmax's contract: NaN counts as -inf, first index on ties."""
    values = logits.float().masked_fill(logits.isnan(), float("-inf"))
    return values.argmax(dim=-1)


def ref_pairs(logits: torch.Tensor, offset: int) -> torch.Tensor:
    values = logits.float().masked_fill(logits.isnan(), float("-inf"))
    out = torch.zeros(logits.shape[0], 4, dtype=torch.float32, device=logits.device)
    index = values.argmax(dim=-1)
    out[:, 0] = values.gather(-1, index[:, None]).squeeze(-1)
    out[:, 1] = (index + offset).float()
    return out


# -- an exact stand-in for the head ---------------------------------------------


class _ExactLinear:
    """x @ W^T accumulated in float64, then rounded to x's dtype: on small
    dyadic inputs every logit is exact, whatever the shape."""

    def apply(self, layer, x, bias=None):
        w = layer.weight
        w = w if layer.transposed else w.t()  # -> [hidden, vocab]
        out = (x.double() @ w.double()).to(x.dtype)
        return out if bias is None else out + bias


class _Head(torch.nn.Module):
    def __init__(
        self,
        weight: torch.Tensor,  # [rows of this partition, hidden]
        *,
        tp_size: int,
        start: int,
        num_org: int,
        transposed: bool,
        per_row_scale: bool = False,
    ):
        super().__init__()
        rows = weight.shape[0]
        # ModelOpt FP8 keeps the weight as a [hidden, vocab] transposed view.
        w = weight.t() if transposed else weight
        self.weight = torch.nn.Parameter(w, requires_grad=False)
        scale = torch.ones(rows if per_row_scale else (), device=weight.device)
        self.weight_scale = torch.nn.Parameter(scale, requires_grad=False)
        self.transposed = transposed
        self.tp_size = tp_size
        self.num_embeddings_per_partition = rows
        self.quant_method = _ExactLinear()
        self.shard_indices = SimpleNamespace(
            org_vocab_start_index=start,
            num_org_elements=num_org,
            num_org_vocab_padding=rows - num_org,
            num_added_elements=0,
        )


def _dyadic(*shape, device, dtype, lo=-2, hi=3, generator=None):
    # Small integers: exact in bf16, exact sums, and many tied logits.
    return torch.randint(lo, hi, shape, generator=generator).to(device, dtype)


# -- in-process collectives, one thread per rank -------------------------------

_local = threading.local()


class _Shared:
    def __init__(self, world: int):
        self.world = world
        self.slots: list[torch.Tensor | None] = [None] * world
        self.barrier = threading.Barrier(world, timeout=60)
        self.calls = [0] * world


class _Group:
    def __init__(self, shared: _Shared, rank: int):
        self.shared = shared
        self.world_size = shared.world
        self.rank_in_group = rank

    def all_gather(self, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        shared = self.shared
        shared.calls[self.rank_in_group] += 1
        shared.slots[self.rank_in_group] = x.clone()
        shared.barrier.wait()
        out = torch.cat(shared.slots, dim=dim)  # rank order, as NCCL
        shared.barrier.wait()
        return out


def _run_ranks(world: int, fn) -> tuple[list, list[int]]:
    shared = _Shared(world)
    results: list = [None] * world
    errors: list = []

    def body(rank: int):
        _local.group = _Group(shared, rank)
        try:
            results[rank] = fn(rank)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
            shared.barrier.abort()

    threads = [threading.Thread(target=body, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return results, shared.calls


@pytest.fixture(autouse=True)
def _patched(monkeypatch):
    monkeypatch.setattr(mlh, "get_dp_group", lambda: _local.group)
    monkeypatch.setattr(mlh, "sp_all_gather", lambda x: _local.group.all_gather(x, 0))
    monkeypatch.setattr(mlh, "should_skip_dp_coordination", lambda: False)
    # The stock path's argmax, platform-independent on CPU.
    real = greedy_argmax_module.greedy_argmax
    monkeypatch.setattr(
        mlh, "greedy_argmax", lambda x: real(x) if x.is_cuda else ref_tokens(x)
    )
    monkeypatch.setattr(mlh, "CHECK", False)


def _processor(vocab: int, tp: bool) -> LogitsProcessor:
    # No model config: the head runs in the hidden states' dtype.
    no_config = SimpleNamespace(model_config=None)
    with mock.patch.object(
        logits_processor_module, "get_current_vllm_config", lambda: no_config
    ):
        lp = LogitsProcessor(vocab)
    if tp:
        # The stock TP gather, through the in-process group.
        lp._gather_logits = lambda logits: _local.group.all_gather(logits, dim=-1)
    return lp


# -- shard bounds ----------------------------------------------------------------


@pytest.mark.parametrize("vocab", [1, 15, 1000, 1024, 262272, 262273])
@pytest.mark.parametrize("shards", [1, 2, 3, 4, 8])
def test_vocab_shard_bounds(vocab, shards):
    bounds = mlh.vocab_shard_bounds(vocab, shards)
    assert len(bounds) == shards
    assert bounds[0][0] == 0 and bounds[-1][1] == vocab
    for (s0, e0), (s1, _) in zip(bounds, bounds[1:]):
        assert e0 == s1  # contiguous and ascending
    for start, end in bounds:
        assert start <= end
        assert start % mlh._SHARD_ALIGN == 0 or start == vocab
    if vocab == 262272:
        assert all(e - s == 262272 // shards for s, e in bounds) or shards == 3


# -- the per-shard reduction and the cross-shard selection (torch paths) ---------


def _tied_logits(rows, n, dtype, device, seed=0):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(rows, n, generator=g).to(dtype)
    for r in range(rows):
        kind = r % 5
        if kind == 0:  # two equal maxima, first must win
            i, j = sorted(torch.randperm(n, generator=g)[:2].tolist())
            logits[r, i] = logits[r, j] = 100
        elif kind == 1:  # NaN counts as -inf
            logits[r, torch.randperm(n, generator=g)[: n // 3]] = float("nan")
        elif kind == 2:  # no finite value: token 0 of the shard
            logits[r] = float("-inf")
        elif kind == 3:  # all NaN
            logits[r] = float("nan")
    return logits.to(device)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("n", [7, 4096, 5003, 65568])
def test_local_argmax_pairs(device, dtype, n):
    logits = _tied_logits(10, n, dtype, device)
    for offset in (0, 65568, 196704):
        got = mlh.local_argmax_pairs(logits, offset)
        assert torch.equal(got, ref_pairs(logits, offset))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shards", [1, 2, 4, 8])
def test_select_tokens(device, shards):
    g = torch.Generator().manual_seed(1)
    rows = 64
    # Values from a tiny set, so rows tie across shards.
    values = torch.randint(-2, 2, (shards, rows), generator=g).float()
    values[:, ::7] = float("-inf")
    starts = torch.arange(shards).float()[:, None] * 1000
    tokens = starts + torch.randint(0, 1000, (shards, rows), generator=g).float()
    gathered = torch.zeros(shards, rows, 4)
    gathered[..., 0], gathered[..., 1] = values, tokens
    best = values.max(dim=0).values
    expected = torch.where(values == best, tokens, torch.inf).min(dim=0).values.long()
    got = mlh.select_tokens(gathered.to(device))
    assert torch.equal(got.cpu(), expected)
    # A strided view, as the DP path selects this rank's rows.
    wide = torch.zeros(shards, 3, rows, 4)
    wide[:, 1] = gathered
    assert torch.equal(mlh.select_tokens(wide.to(device)[:, 1]).cpu(), expected)


# -- the DP protocol ---------------------------------------------------------------


def _full_head(vocab, padded, device, dtype, seed=0, nan_token=None):
    g = torch.Generator().manual_seed(seed)
    weight = _dyadic(padded, HIDDEN, device="cpu", dtype=dtype, generator=g)
    # Padding rows would beat every real token if they were not excluded.
    weight[vocab:] = 8
    if nan_token is not None:
        weight[nan_token, 0] = float("nan")
    return weight.to(device)


def _run_dp(
    device,
    dtype,
    rows_per_rank,
    bound,
    *,
    vocab=1000,
    padded=1024,
    transposed=True,
    uniform=False,
    nan_token=None,
    per_row_scale=False,
    check=False,
):
    world = len(rows_per_rank)
    weight = _full_head(vocab, padded, device, dtype, nan_token=nan_token)
    g = torch.Generator().manual_seed(2)
    hidden = [
        _dyadic(r, HIDDEN, device=device, dtype=dtype, generator=g)
        for r in rows_per_rank
    ]
    if rows_per_rank[0] > 1:
        hidden[0][1] = float("nan")  # a NaN row: every logit NaN -> token 0
    head = _Head(
        weight,
        tp_size=1,
        start=0,
        num_org=vocab,
        transposed=transposed,
        per_row_scale=per_row_scale,
    )
    lp = _processor(vocab, tp=False)
    sharded = [mlh.VocabShardedGreedyHead("dp", vocab) for _ in range(world)]
    if check:
        for s in sharded:
            s._check_stats = torch.zeros(4, dtype=torch.int64, device=device)

    def rank_fn(rank):
        s = sharded[rank]
        s.set_rows_bound(None if uniform else bound, capturing=uniform)
        return s.top_tokens(head, lp, hidden[rank])

    results, calls = _run_ranks(world, rank_fn)
    full = [lp(head, h) for h in hidden]
    return results, calls, full, sharded


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("transposed", [True, False])
@pytest.mark.parametrize(
    "rows_per_rank",
    [[3, 0, 5, 1], [5, 5, 5, 5], [1, 1, 1], [2, 7], [1, 0, 0, 0]],
)
def test_dp_matches_stock(device, dtype, transposed, rows_per_rank):
    bound = max(rows_per_rank)
    results, calls, full, _ = _run_dp(
        device, dtype, rows_per_rank, bound, transposed=transposed, nan_token=17
    )
    assert len(set(calls)) == 1 and calls[0] == 2  # hidden rows, then pairs
    for tokens, logits in zip(results, full):
        assert tokens.dtype == torch.int64
        assert torch.equal(tokens.cpu(), ref_tokens(logits).cpu())


@pytest.mark.parametrize("device", DEVICES)
def test_dp_uniform_rows_while_capturing(device):
    rows = [4, 4, 4, 4]
    results, calls, full, _ = _run_dp(device, torch.bfloat16, rows, None, uniform=True)
    assert calls == [2] * 4
    for tokens, logits in zip(results, full):
        assert torch.equal(tokens.cpu(), ref_tokens(logits).cpu())


@pytest.mark.parametrize("device", DEVICES)
def test_dp_overflow_rows(device):
    # A padded dummy batch can exceed the DP-agreed bound: the first `bound`
    # rows are exact, the rest get token 0 (nobody reads them).
    rows, bound = [2, 6, 1, 3], 3
    results, calls, full, _ = _run_dp(device, torch.bfloat16, rows, bound)
    assert calls == [2] * 4
    for tokens, logits, n in zip(results, full, rows):
        assert tokens.shape == (n,)
        ref = ref_tokens(logits).cpu()
        k = min(n, bound)
        assert torch.equal(tokens.cpu()[:k], ref[:k])
        assert not tokens.cpu()[k:].any()


@pytest.mark.parametrize("device", DEVICES)
def test_dp_zero_bound_exchanges_nothing(device):
    results, calls, _, _ = _run_dp(device, torch.bfloat16, [2, 1], 0)
    assert calls == [0, 0]
    assert all(not t.any() for t in results)


@pytest.mark.parametrize("device", DEVICES)
def test_dp_without_sync_takes_stock_path(device):
    rows = [3, 1, 2, 2]
    world = len(rows)
    weight = _full_head(1000, 1024, device, torch.bfloat16)
    head = _Head(weight, tp_size=1, start=0, num_org=1000, transposed=True)
    lp = _processor(1000, tp=False)
    g = torch.Generator().manual_seed(3)
    hidden = [
        _dyadic(r, HIDDEN, device=device, dtype=torch.bfloat16, generator=g)
        for r in rows
    ]

    def rank_fn(rank):
        s = mlh.VocabShardedGreedyHead("dp", 1000)
        s.set_rows_bound(None)
        return s.top_tokens(head, lp, hidden[rank])

    results, calls = _run_ranks(world, rank_fn)
    assert calls == [0] * world
    for tokens, h in zip(results, hidden):
        assert torch.equal(tokens.cpu(), ref_tokens(lp(head, h)).cpu())


@pytest.mark.parametrize("device", DEVICES)
def test_dp_uncoordinated_takes_stock_path(device, monkeypatch):
    monkeypatch.setattr(mlh, "should_skip_dp_coordination", lambda: True)
    results, calls, full, _ = _run_dp(device, torch.bfloat16, [2, 3], 3)
    assert calls == [0, 0]
    for tokens, logits in zip(results, full):
        assert torch.equal(tokens.cpu(), ref_tokens(logits).cpu())


@pytest.mark.parametrize("device", DEVICES)
def test_dp_per_row_scales_take_stock_path(device):
    # Slicing the weight alone would mis-scale a head with per-row scales.
    results, calls, full, _ = _run_dp(
        device, torch.bfloat16, [2, 3], 3, per_row_scale=True
    )
    assert calls == [0, 0]
    for tokens, logits in zip(results, full):
        assert torch.equal(tokens.cpu(), ref_tokens(logits).cpu())


@pytest.mark.parametrize("device", DEVICES)
def test_dp_check_counts(device, monkeypatch):
    monkeypatch.setattr(mlh, "CHECK", True)
    rows, bound = [3, 1, 4, 6], 4
    _, _, full, sharded = _run_dp(device, torch.bfloat16, rows, bound, check=True)
    total = torch.stack([s._check_stats for s in sharded]).sum(0).tolist()
    n_rows, token_mismatch, bit_mismatch, tie_rows = total
    assert n_rows == sum(min(r, bound) for r in rows)
    assert token_mismatch == 0 and bit_mismatch == 0
    assert tie_rows > 0  # the small-integer head ties often


# -- the TP protocol ---------------------------------------------------------------


def _run_tp(device, dtype, world, rows, *, vocab=1000, transposed=True, check=False):
    per = -(-vocab // world)
    per = -(-per // 64) * 64  # vocab padding per partition, as ParallelLMHead
    padded = per * world
    weight = _full_head(vocab, padded, device, dtype, nan_token=3)
    g = torch.Generator().manual_seed(4)
    hidden = _dyadic(rows, HIDDEN, device=device, dtype=dtype, generator=g)
    if rows > 2:
        hidden[2] = float("nan")
    heads = []
    for r in range(world):
        start = r * per
        num_org = max(0, min(vocab - start, per))
        heads.append(
            _Head(
                weight[start : start + per],
                tp_size=world,
                start=start,
                num_org=num_org,
                transposed=transposed,
            )
        )
    lp = _processor(vocab, tp=True)
    sharded = [mlh.VocabShardedGreedyHead("tp", vocab) for _ in range(world)]
    if check:
        for s in sharded:
            s._check_stats = torch.zeros(4, dtype=torch.int64, device=device)

    def rank_fn(rank):
        return sharded[rank].top_tokens(heads[rank], lp, hidden)

    results, calls = _run_ranks(world, rank_fn)
    full_head = _Head(
        weight[:vocab], tp_size=1, start=0, num_org=vocab, transposed=transposed
    )
    ref = ref_tokens(lp(full_head, hidden)).cpu()
    return results, calls, ref, sharded


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("rows", [1, 4, 33])
def test_tp_matches_stock(device, dtype, world, rows):
    results, calls, ref, _ = _run_tp(device, dtype, world, rows)
    assert calls == [1] * world  # only the pairs
    for tokens in results:
        assert torch.equal(tokens.cpu(), ref)


@pytest.mark.parametrize("device", DEVICES)
def test_tp_check_counts(device, monkeypatch):
    monkeypatch.setattr(mlh, "CHECK", True)
    world, rows = 4, 9
    results, _, ref, sharded = _run_tp(device, torch.bfloat16, world, rows, check=True)
    for s in sharded:
        n_rows, token_mismatch, bit_mismatch, tie_rows = s._check_stats.tolist()
        assert (n_rows, token_mismatch, bit_mismatch) == (rows, 0, 0)
        assert tie_rows > 0


# -- layout gating -----------------------------------------------------------------


def _config(tp=1, dp=1, pp=1, pcp=1, dcp=1, ubatch=False, ft=False, dyn=None, ee=None):
    parallel = SimpleNamespace(
        tensor_parallel_size=tp,
        data_parallel_size=dp,
        pipeline_parallel_size=pp,
        prefill_context_parallel_size=pcp,
        decode_context_parallel_size=dcp,
        use_ubatching=ubatch,
        enable_fault_tolerance=ft,
    )
    spec = SimpleNamespace(
        num_speculative_tokens_per_batch_size=dyn, draft_early_exit=ee
    )
    return SimpleNamespace(parallel_config=parallel, speculative_config=spec)


def _layout_head(tp: int) -> SimpleNamespace:
    return SimpleNamespace(
        tp_size=tp, shard_indices=SimpleNamespace(num_added_elements=0)
    )


@pytest.mark.parametrize(
    "kwargs, mode",
    [
        (dict(tp=4), "tp"),
        (dict(dp=4), "dp"),
        (dict(tp=1, dp=1), None),
        (dict(tp=2, dp=2), None),
        (dict(dp=4, pp=2), None),
        (dict(dp=4, pcp=2), None),
        (dict(tp=4, dcp=2), None),
        (dict(dp=4, ubatch=True), None),
        (dict(dp=4, ft=True), None),
        (dict(dp=4, dyn=[(1, 8, 3)]), None),
        (dict(dp=4, ee=True), None),
        (dict(tp=4, dyn=[(1, 8, 3)]), "tp"),
    ],
)
def test_layout(kwargs, mode):
    tp = kwargs.get("tp", 1)
    head = _layout_head(tp)
    lp = SimpleNamespace(logits_as_input=False, org_vocab_size=262272)
    got, _ = mlh.VocabShardedGreedyHead._layout(_config(**kwargs), head, lp)
    assert got == mode


def test_layout_refusals():
    head = _layout_head(4)
    lp = SimpleNamespace(logits_as_input=False, org_vocab_size=262272)
    cfg = _config(tp=4)
    assert mlh.VocabShardedGreedyHead._layout(cfg, head, lp)[0] == "tp"
    lp.logits_as_input = True
    assert mlh.VocabShardedGreedyHead._layout(cfg, head, lp)[0] is None
    lp.logits_as_input, lp.org_vocab_size = False, 1 << 24
    assert mlh.VocabShardedGreedyHead._layout(cfg, head, lp)[0] is None
    lp.org_vocab_size = 262272
    head.shard_indices.num_added_elements = 16
    assert mlh.VocabShardedGreedyHead._layout(cfg, head, lp)[0] is None
    head.shard_indices.num_added_elements = 0
    head.tp_size = 1
    assert mlh.VocabShardedGreedyHead._layout(cfg, head, lp)[0] is None


def test_create_is_off_by_default(monkeypatch):
    monkeypatch.setattr(mlh, "ENABLED", False)
    head = _layout_head(4)
    lp = SimpleNamespace(logits_as_input=False, org_vocab_size=262272)
    assert mlh.VocabShardedGreedyHead.create(_config(tp=4), head, lp) is None
    monkeypatch.setattr(mlh, "ENABLED", True)
    made = mlh.VocabShardedGreedyHead.create(_config(tp=4), head, lp)
    assert made is not None and made.mode == "tp"


# -- the Triton kernels through the interpreter (TRITON_INTERPRET=1) --------------


def _interpreted_kernels(tmp_path):
    """Re-create the module's Triton kernels with the real triton, so they run
    on CPU tensors under TRITON_INTERPRET=1 even where vllm.triton_utils has
    no GPU and hands out placeholders."""
    pieces = []
    for module, names in (
        (greedy_argmax_module, ["_argmax_partial"]),
        (mlh, ["_argmax_pairs_finish", "_select_tokens_kernel"]),
    ):
        source = inspect.getsource(module)
        tree = ast.parse(source)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                pieces.append("@triton.jit\n" + ast.get_source_segment(source, node))
    path = tmp_path / "interpreted_kernels.py"
    path.write_text(
        "import triton\nimport triton.language as tl\n\n\n" + "\n\n\n".join(pieces)
    )
    spec = importlib.util.spec_from_file_location("interpreted_kernels", path)
    kernels = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kernels)
    return kernels


class _Serialized:
    """The interpreter keeps a launch's grid in a module global, so the fake
    ranks' threads must not launch kernels at the same time."""

    lock = threading.Lock()

    def __init__(self, kernel):
        self._kernel = kernel

    def __getitem__(self, grid):
        launch = self._kernel[grid]

        def run(*args, **kwargs):
            with self.lock:
                return launch(*args, **kwargs)

        return run


@pytest.fixture
def interpreted(monkeypatch, tmp_path):
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("set TRITON_INTERPRET=1 to run the Triton kernels on CPU")
    triton = pytest.importorskip("triton")
    kernels = _interpreted_kernels(tmp_path)
    for name in ("_argmax_partial", "_argmax_pairs_finish", "_select_tokens_kernel"):
        monkeypatch.setattr(mlh, name, _Serialized(getattr(kernels, name)))
    monkeypatch.setattr(mlh, "triton", triton)
    monkeypatch.setattr(mlh, "HAS_TRITON", True)
    monkeypatch.setattr(mlh, "_TRITON_ON_CPU", True)
    return kernels


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("n", [4096, 5003, 65568])
def test_interpreted_local_argmax_pairs(interpreted, dtype, n):
    logits = _tied_logits(10, n, dtype, "cpu", seed=5)
    # A tie across a 4096-column split boundary (within the one split when
    # n == 4096): the earlier column wins.
    logits[4, 100] = logits[4, min(4096 + 7, n - 1)] = 1000
    for offset in (0, 196704):
        got = mlh.local_argmax_pairs(logits, offset)
        assert torch.equal(got, ref_pairs(logits, offset))


def test_interpreted_select_tokens(interpreted):
    g = torch.Generator().manual_seed(6)
    shards, rows = 4, 32
    values = torch.randint(-2, 2, (shards, rows), generator=g).float()
    values[:, ::5] = float("-inf")
    tokens = torch.arange(shards).float()[:, None] * 1000 + torch.randint(
        0, 1000, (shards, rows), generator=g
    ).float()
    gathered = torch.zeros(shards, rows, 4)
    gathered[..., 0], gathered[..., 1] = values, tokens
    best = values.max(dim=0).values
    expected = torch.where(values == best, tokens, torch.inf).min(dim=0).values.long()
    assert torch.equal(mlh.select_tokens(gathered), expected)


def test_interpreted_dp_and_tp(interpreted):
    # The whole protocols with the Triton kernels; the shards are >= 4096 wide
    # so the Triton reduction runs.
    results, calls, full, _ = _run_dp(
        "cpu", torch.bfloat16, [3, 1, 2, 3], 3, vocab=20000, padded=20032
    )
    for tokens, logits in zip(results, full):
        assert torch.equal(tokens, ref_tokens(logits))
    results, calls, ref, _ = _run_tp("cpu", torch.bfloat16, 2, 5, vocab=20000)
    for tokens in results:
        assert torch.equal(tokens, ref)

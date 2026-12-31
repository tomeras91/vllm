# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Greedy draft tokens from a vocab-sharded MTP lm_head.

A greedy drafter only needs the first index of each row's largest logit, but
the stock draft path builds the whole row on every rank:

- with data parallelism (DP > 1, TP = 1) every rank projects its own rows
  through the whole replicated lm_head, so each draft pass reads all of the
  head's weight on every rank;
- with tensor parallelism (TP > 1, DP = 1) each rank projects through its vocab
  shard, then the ranks all-gather the full rows of logits.

With VLLM_NS_MTP_VOCAB_SHARD=1:

- DP: the ranks all-gather their draft rows and each projects all of them
  through 1/DP of the vocabulary, a column view of its own copy of the weight;
- both: each rank reduces every row of its vocab shard to (largest value, first
  index) and the ranks exchange only those pairs. A row's token is the largest
  value over the shards, the lowest token id on ties.

This is the token `greedy_argmax` takes over the full row: NaN counts as -inf
and ties go to the lowest token id, within a shard (the same left tie break
`greedy_argmax` uses) and across shards (shards are contiguous and ascending).
Under TP every logit comes from the GEMM call the stock path makes. Under DP
the head runs the same quantized-linear method on more rows and a column slice
of the weight, so each logit is bit-identical when the GEMM computes every
element the same way at both shapes (no split-K or stream-K, the same scale
epilogue); `VLLM_NS_MTP_VOCAB_SHARD_CHECK=1` measures that in the running engine
by also running the stock path and counting token and logit mismatches.

DP ranks must agree on how many rows they exchange. A CUDA graph holds the
same row count on every rank (graphs are captured in lockstep). An eager draft
pass pads each rank's rows to the DP sync's request bound, which the speculator
passes in through `set_rows_bound` before every proposal; without one (no DP
sync), every rank takes the stock path.
"""

import os

import torch

from vllm.config import VllmConfig
from vllm.distributed import get_dp_group, get_tp_group
from vllm.logger import init_logger
from vllm.models.common.ops.sequence_parallel import sp_all_gather
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.v1.worker.dp_utils import should_skip_dp_coordination
from vllm.v1.worker.gpu.sample.greedy_argmax import _argmax_partial, greedy_argmax

from . import path_counters

logger = init_logger(__name__)

ENABLED = os.environ.get("VLLM_NS_MTP_VOCAB_SHARD", "0") == "1"
CHECK = os.environ.get("VLLM_NS_MTP_VOCAB_SHARD_CHECK", "0") == "1"

# Pairs are exchanged as float32 (value, token id, 0, 0): 16 bytes a row, the
# granularity of the one-shot all-gather. Token ids are exact below 2**24.
_PAIR_WIDTH = 4
_MAX_EXACT_ID = 1 << 24
# Shard boundaries are multiples of this many vocab rows (GEMM N alignment).
_SHARD_ALIGN = 16
# Tests set this to run the Triton kernels on CPU tensors (TRITON_INTERPRET=1).
_TRITON_ON_CPU = False


@triton.jit
def _argmax_pairs_finish(
    PV,
    PI,
    OUT,
    OFFSET,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # The second stage of `greedy_argmax`, keeping the value and shifting the
    # index by the shard's first token id.
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    value = tl.load(PV + row * SPLITS + col, col < SPLITS, float("-inf"))
    part = tl.argmax(value, axis=0)
    token = tl.load(PI + row * SPLITS + part) + OFFSET
    base = OUT + row * 4
    tl.store(base, tl.max(value, axis=0))
    tl.store(base + 1, token.to(tl.float32))
    tl.store(base + 2, 0.0)
    tl.store(base + 3, 0.0)


@triton.jit
def _select_tokens_kernel(G, OUT, STRIDE_P, STRIDE_R, P: tl.constexpr):
    # Largest value over the P shards of one row, lowest token id on ties.
    row = tl.program_id(0)
    best_value = tl.load(G + row * STRIDE_R)
    best_token = tl.load(G + row * STRIDE_R + 1)
    for p in tl.static_range(1, P):
        value = tl.load(G + p * STRIDE_P + row * STRIDE_R)
        token = tl.load(G + p * STRIDE_P + row * STRIDE_R + 1)
        take = (value > best_value) | ((value == best_value) & (token < best_token))
        best_value = tl.where(take, value, best_value)
        best_token = tl.where(take, token, best_token)
    tl.store(OUT + row, best_token.to(tl.int64))


def _use_triton(x: torch.Tensor) -> bool:
    return HAS_TRITON and (x.is_cuda or (_TRITON_ON_CPU and x.device.type == "cpu"))


def local_argmax_pairs(logits: torch.Tensor, offset: int) -> torch.Tensor:
    """(largest value, first index + offset) of each row, as float32 pairs.

    [rows, n] logits -> [rows, 4] float32 (value, token id, 0, 0). NaN counts as
    -inf, and ties go to the lowest index, as in `greedy_argmax`.
    """
    rows, n = logits.shape
    if (
        _use_triton(logits)
        and logits.dtype in (torch.bfloat16, torch.float32)
        and logits.stride(1) == 1
        and n >= 4096
    ):
        out = torch.empty(rows, _PAIR_WIDTH, dtype=torch.float32, device=logits.device)
        if rows == 0:
            return out
        block = 4096
        splits = _cdiv(n, block)
        values = torch.empty((rows, splits), dtype=torch.float32, device=logits.device)
        indices = torch.empty((rows, splits), dtype=torch.int32, device=logits.device)
        _argmax_partial[(rows, splits)](
            logits, values, indices, n, logits.stride(0), splits, block, num_warps=4
        )
        _argmax_pairs_finish[(rows,)](
            values,
            indices,
            out,
            offset,
            splits,
            triton.next_power_of_2(splits),
            num_warps=1,
        )
        return out
    out = torch.zeros(rows, _PAIR_WIDTH, dtype=torch.float32, device=logits.device)
    if rows == 0 or n == 0:
        if rows:
            out[:, 0] = float("-inf")
            out[:, 1] = float(offset)
        return out
    values = logits.float().masked_fill(logits.isnan(), float("-inf"))
    index = values.argmax(dim=-1)
    out[:, 0] = values.gather(-1, index[:, None]).squeeze(-1)
    out[:, 1] = (index + offset).float()
    return out


def select_tokens(gathered: torch.Tensor) -> torch.Tensor:
    """[P, rows, 4] float32 pairs from P vocab shards -> [rows] int64 token ids.

    The largest value wins; among equal values, the lowest token id.
    """
    num_shards, rows, _ = gathered.shape
    out = torch.empty(rows, dtype=torch.int64, device=gathered.device)
    if rows == 0:
        return out
    if _use_triton(gathered) and gathered.stride(2) == 1:
        _select_tokens_kernel[(rows,)](
            gathered,
            out,
            gathered.stride(0),
            gathered.stride(1),
            num_shards,
            num_warps=1,
        )
        return out
    values, tokens = gathered[..., 0], gathered[..., 1]
    best = values.max(dim=0).values
    candidates = torch.where(
        values == best, tokens, torch.full_like(tokens, float("inf"))
    )
    out.copy_(candidates.min(dim=0).values.to(torch.int64))
    return out


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def vocab_shard_bounds(vocab_size: int, num_shards: int) -> list[tuple[int, int]]:
    """Contiguous ascending shards of [0, vocab_size), boundaries aligned."""
    size = _cdiv(_cdiv(vocab_size, num_shards), _SHARD_ALIGN) * _SHARD_ALIGN
    return [
        (min(r * size, vocab_size), min((r + 1) * size, vocab_size))
        for r in range(num_shards)
    ]


class _HeadShard:
    """The lm_head seen through a vocab slice of its weight; every other
    attribute (scales, quant method) is the head's own."""

    def __init__(self, head: torch.nn.Module, weight: torch.Tensor) -> None:
        self._head = head
        self.weight = weight

    def __getattr__(self, name: str):
        return getattr(self._head, name)


class VocabShardedGreedyHead:
    """Greedy draft tokens from a vocab-sharded lm_head; see the module doc.

    `create` returns None when the switch is off or the layout is not one this
    handles (TP > 1 with DP = 1, or DP > 1 with TP = 1); the drafter then keeps
    the stock path.
    """

    @classmethod
    def create(
        cls, vllm_config: VllmConfig, lm_head: torch.nn.Module, logits_processor
    ) -> "VocabShardedGreedyHead | None":
        if not ENABLED:
            return None
        mode, reason = cls._layout(vllm_config, lm_head, logits_processor)
        if mode is None:
            logger.info("NS MTP vocab-sharded greedy head off: %s", reason)
            return None
        logger.info("NS MTP vocab-sharded greedy head on (%s)", mode)
        return cls(mode, logits_processor.org_vocab_size)

    @staticmethod
    def _layout(
        vllm_config: VllmConfig, lm_head: torch.nn.Module, logits_processor
    ) -> tuple[str | None, str]:
        parallel = vllm_config.parallel_config
        spec = vllm_config.speculative_config
        if parallel.pipeline_parallel_size > 1:
            return None, "pipeline parallel"
        if parallel.prefill_context_parallel_size > 1:
            return None, "prefill context parallel"
        if parallel.decode_context_parallel_size > 1:
            return None, "decode context parallel"
        if logits_processor.logits_as_input:
            return None, "logits as input"
        if logits_processor.org_vocab_size >= _MAX_EXACT_ID:
            return None, "vocabulary too large for float32 token ids"
        if lm_head.shard_indices.num_added_elements > 0:
            return None, "added vocabulary"
        tp, dp = parallel.tensor_parallel_size, parallel.data_parallel_size
        if getattr(lm_head, "tp_size", tp) != tp:
            return None, f"lm_head tp_size {lm_head.tp_size} != tp {tp}"
        if tp > 1 and dp == 1:
            return "tp", ""
        if dp > 1 and tp == 1:
            if spec is not None and (
                spec.num_speculative_tokens_per_batch_size is not None
                or spec.draft_early_exit
            ):
                # Ranks could run different numbers of draft passes.
                return None, "per-rank draft lengths"
            if parallel.use_ubatching:
                return None, "microbatching"
            if parallel.enable_fault_tolerance:
                # A lost DP rank would stall the exchange.
                return None, "fault tolerance"
            return "dp", ""
        return None, f"tp={tp} dp={dp}"

    def __init__(self, mode: str, vocab_size: int) -> None:
        self.mode = mode
        self.vocab_size = vocab_size
        # DP: rows every rank exchanges in an eager pass; None means unknown
        # (no DP sync), so the stock path runs. Set by the speculator.
        self._rows_bound: int | None = None
        self._uniform_rows = False
        self._shard: _HeadShard | None = None
        self._shard_key: tuple | None = None
        self._shard_supported: bool | None = None
        self._check_stats: torch.Tensor | None = None
        self._check_calls = 0

    # -- speculator hooks ---------------------------------------------------

    def set_rows_bound(self, rows: int | None, capturing: bool = False) -> None:
        """Before a proposal: the DP sync's request bound, which every DP rank
        pads its eager draft rows to. While capturing, every rank holds the
        same rows, so none are padded."""
        self._rows_bound = rows
        self._uniform_rows = capturing
        if CHECK:
            if self._check_stats is None and torch.cuda.is_available():
                # Outside any capture, so graph replays update this tensor.
                self._check_stats = torch.zeros(
                    4, dtype=torch.int64, device=torch.cuda.current_device()
                )
            if not capturing:
                self._log_check()

    # -- token selection ----------------------------------------------------

    def top_tokens(
        self,
        lm_head: torch.nn.Module,
        logits_processor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        if self.mode == "tp":
            out = self._tp(lm_head, logits_processor, hidden_states)
        elif (
            self._uniform_rows or self._rows_bound is not None
        ) and not should_skip_dp_coordination():
            out = self._dp(lm_head, logits_processor, hidden_states)
            if out is None:
                return self._stock(lm_head, logits_processor, hidden_states)
        else:
            # No DP agreement on the row count (no DP sync, or ranks running
            # uncoordinated): every rank takes the stock path alike.
            path_counters.count("mtp_vocab_shard.dp_unsynced")
            return self._stock(lm_head, logits_processor, hidden_states)
        tokens, logits, columns, valid = out
        if CHECK:
            self._check(
                lm_head, logits_processor, hidden_states, tokens, logits, columns, valid
            )
        return tokens

    @staticmethod
    def _stock(lm_head, logits_processor, hidden_states: torch.Tensor) -> torch.Tensor:
        return greedy_argmax(logits_processor(lm_head, hidden_states))

    @staticmethod
    def _postprocess(logits_processor, logits: torch.Tensor) -> None:
        # The elementwise tail of LogitsProcessor.forward, in place as there.
        if logits_processor.soft_cap is not None:
            logits.div_(logits_processor.soft_cap)
            logits.tanh_().mul_(logits_processor.soft_cap)
        if logits_processor.scale != 1.0:
            logits *= logits_processor.scale

    def _tp(self, lm_head, logits_processor, hidden_states: torch.Tensor):
        # The stock GEMM: this rank's vocab shard for all rows.
        logits = logits_processor._apply_head(lm_head, hidden_states, None)
        self._postprocess(logits_processor, logits)
        # The stock path drops columns past the vocabulary; -inf ones never win
        # (an all -inf row resolves to token 0 either way).
        logits_processor._mask_outside_vocab(logits, lm_head)
        start = lm_head.shard_indices.org_vocab_start_index
        pairs = local_argmax_pairs(logits, start)
        gathered = sp_all_gather(pairs)
        rows = hidden_states.shape[0]
        tokens = select_tokens(gathered.view(-1, rows, _PAIR_WIDTH))
        path_counters.count("mtp_vocab_shard.tp", rows)
        end = start + lm_head.shard_indices.num_org_elements
        return tokens, logits, (start, end), rows

    def _shard_view(self, lm_head, start: int, end: int) -> _HeadShard | None:
        weight = lm_head.weight
        key = (id(lm_head), weight.data_ptr(), tuple(weight.shape), start, end)
        if key == self._shard_key:
            return self._shard
        self._shard_key, self._shard = key, None
        num_rows = lm_head.num_embeddings_per_partition
        dims = [d for d in (0, 1) if weight.shape[d] == num_rows]
        others = [
            name
            for name, t in [*lm_head.named_parameters(), *lm_head.named_buffers()]
            if name != "weight" and t.numel() > 1
        ]
        if weight.dim() != 2 or len(dims) != 1 or others:
            # Per-row scales or an unknown layout: slicing `weight` alone would
            # be wrong. Decided from the model alone, so every rank agrees.
            logger.warning_once(
                "NS MTP vocab-sharded greedy head: lm_head layout %s with "
                "per-row tensors %s is not sliceable; using the stock path.",
                tuple(weight.shape),
                tuple(others),
            )
            return None
        self._shard = _HeadShard(
            lm_head, weight.narrow(dims[0], start, end - start)
        )
        return self._shard

    def _dp(self, lm_head, logits_processor, hidden_states: torch.Tensor):
        group = get_dp_group()
        num_ranks, rank = group.world_size, group.rank_in_group
        start, end = vocab_shard_bounds(self.vocab_size, num_ranks)[rank]
        shard = self._shard_view(lm_head, start, end)
        if shard is None:
            return None
        num_rows, hidden = hidden_states.shape
        rows = num_rows if self._uniform_rows else self._rows_bound
        assert rows is not None
        if rows == 0:
            # No rank has a request (e.g. a dummy profile batch): nothing to
            # exchange on any rank.
            path_counters.count("mtp_vocab_shard.dp_overflow", num_rows)
            tokens = hidden_states.new_zeros(num_rows, dtype=torch.int64)
            return tokens, None, None, 0
        x = hidden_states
        if num_rows != rows:
            # Pad to the agreed count. More rows than agreed happens only for a
            # padded dummy batch, whose drafts nobody reads.
            kind = "dp_pad" if num_rows < rows else "dp_overflow"
            path_counters.count(f"mtp_vocab_shard.{kind}", (num_rows, rows))
            x = hidden_states.new_zeros(rows, hidden)
            n = min(num_rows, rows)
            x[:n] = hidden_states[:n]
        x_all = group.all_gather(x.contiguous(), dim=0)
        logits = logits_processor._apply_head(shard, x_all, None)
        if logits.shape != (num_ranks * rows, end - start):
            # A linear kernel that sized its output from the full head at
            # load time. Every rank runs the same kernel, so every rank stops
            # here, at the start-up profile run.
            raise RuntimeError(
                f"NS MTP vocab-sharded head: the lm_head kernel returned "
                f"{tuple(logits.shape)} for a ({num_ranks * rows}, {end - start}) "
                "shard; run without VLLM_NS_MTP_VOCAB_SHARD."
            )
        self._postprocess(logits_processor, logits)
        pairs = local_argmax_pairs(logits, start)
        gathered = group.all_gather(pairs, dim=0)
        # [source shard, destination rank, row, 4] -> this rank's rows.
        mine = gathered.view(num_ranks, num_ranks, rows, _PAIR_WIDTH)[:, rank]
        tokens = select_tokens(mine)
        path_counters.count("mtp_vocab_shard.dp", (num_ranks, rows))
        valid = min(num_rows, rows)
        if num_rows > rows:
            tokens = torch.cat([tokens, tokens.new_zeros(num_rows - rows)])
        else:
            tokens = tokens[:num_rows]
        own = logits.view(num_ranks, rows, -1)[rank, :valid]
        return tokens, own, (start, end), valid

    # -- shadow check (VLLM_NS_MTP_VOCAB_SHARD_CHECK=1) -----------------------

    def _check(
        self,
        lm_head,
        logits_processor,
        hidden_states: torch.Tensor,
        tokens: torch.Tensor,
        logits: torch.Tensor | None,
        columns: tuple[int, int] | None,
        valid: int,
    ) -> None:
        """Run the stock path on the same rows and count, on the device (so
        CUDA graph replays count too): rows, token mismatches, logit bit
        mismatches over this rank's shard, and rows with a tie at the max.
        Only the first `valid` rows count (the rest are dummy overflow)."""
        stats = self._check_stats
        if stats is None or valid == 0:
            return
        full = logits_processor(lm_head, hidden_states[:valid])
        ref = greedy_argmax(full)
        stats[0] += valid
        stats[1] += (tokens[:valid] != ref).sum()
        if logits is not None and columns is not None:
            start, end = columns
            mine = logits[:valid, : end - start]
            theirs = full[:, start:end]
            int_dtype = torch.int16 if mine.element_size() == 2 else torch.int32
            stats[2] += (mine.view(int_dtype) != theirs.view(int_dtype)).sum()
        values = full.float().masked_fill(full.isnan(), float("-inf"))
        top = values.max(dim=-1, keepdim=True).values
        stats[3] += ((values == top).sum(dim=-1) > 1).sum()

    def _log_check(self) -> None:
        self._check_calls += 1
        n = self._check_calls
        if self._check_stats is None or (n & (n - 1) and n % 32):
            return
        rows, token_mismatch, bit_mismatch, tie_rows = self._check_stats.tolist()
        logger.info(
            "NS MTP vocab shard check (%s): rows=%d token_mismatch=%d "
            "logit_bit_mismatch=%d tie_rows=%d",
            self.mode,
            rows,
            token_mismatch,
            bit_mismatch,
            tie_rows,
        )

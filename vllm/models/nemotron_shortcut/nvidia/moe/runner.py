# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A MoE runner whose routing and expert compute are separate graph nodes.

A Nemotron Shortcut shortcut block routes on its input, then runs its mixer, and
only then needs the routed contribution. `begin_staged`, `run_staged_experts`
and `finish_staged` are three opaque custom ops linked by dependency tensors,
so torch.compile keeps routing before the mixer and the experts after it.

With data parallelism on the all-gather/reduce-scatter transport, the stages
also take that transport off the compute stream. A side stream runs the
routing and the all-gather while the mixer runs, and the reduce-scatter while
the caller's shared experts run; the experts stage and the finish wait for
it. The collectives, kernels and results are those of the synchronous path.
With VLLM_NS_MIXED_OVERLAP=2, piecewise CUDA graph forwards run the transport
and the experts as one side-stream graph beside the mixer (mixed_overlap.py).
"""

from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, NamedTuple, TypeVar

import torch

import vllm.envs as envs
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.forward_context import (
    DPMetadata,
    get_forward_context,
    in_piecewise_cudagraph,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
    MoEPrepareAndFinalizeNaiveDPEPModular,
)
from vllm.model_executor.layers.fused_moe.runner.moe_runner import (
    MoERunner,
    _resolve_layer_name,
    get_layer_from_name,
)
from vllm.models.nemotron_shortcut.nvidia import (
    fc2_hold,
    mixed_overlap,
    path_counters,
)
from vllm.models.nemotron_shortcut.nvidia.moe import ar_merge
from vllm.models.nemotron_shortcut.nvidia.moe.experts import (
    DispatchedTokens,
    combine_tokens,
    dispatch_tokens,
    gather_dispatch,
    quantize_for_dispatch,
    run_experts,
)
from vllm.models.nemotron_shortcut.nvidia.moe.experts import (
    side_window as _open_side_window,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import (
    _USE_LAYERNAME,
    LayerName,
    current_stream,
    direct_register_custom_op,
)
from vllm.v1.worker.ubatching import dbo_current_ubatch_id
from vllm.v1.worker.workspace import forbid_shared_workspace

if TYPE_CHECKING:
    from typing import Literal, TypeAlias, overload

    import vllm.model_executor.layers.fused_moe.modular_kernel as mk

    _LayerNameType: TypeAlias = str | LayerName
else:
    _LayerNameType = LayerName if _USE_LAYERNAME else str

logger = init_logger(__name__)

_T = TypeVar("_T")


@dataclass
class _DPCompaction:
    """A forward whose routed experts run on the read rows only, with DP.

    The all-gather and reduce-scatter move each rank's `sizes` entry of rows:
    the read rows on a rank that compacts, all its rows on one that does not.
    """

    # This rank's read rows (padding included), or None if it keeps all rows.
    rows: torch.Tensor | None
    # This rank's row count before compaction.
    num_tokens: int
    # Rows each DP rank sends to the all-gather (CPU, int32).
    sizes: torch.Tensor
    # The compacted rows that only pad (see `_compact_padding`).
    is_padding: torch.Tensor | None


def _dp_read_row_sizes(
    num_rows: int, num_tokens_across_dp: torch.Tensor
) -> torch.Tensor:
    """Rows each DP rank sends when every rank passed `num_rows` read rows.

    A rank compacts if it reads at most half of its rows; above that, the
    gathers and the scatter cost more than they save. Every rank derives the
    same sizes from the same counts, so the collectives agree."""
    return torch.where(
        2 * num_rows <= num_tokens_across_dp,
        torch.full_like(num_tokens_across_dp, num_rows),
        num_tokens_across_dp,
    )


def _compact_padding(rows: torch.Tensor) -> torch.Tensor:
    """The compacted rows that only pad: every 0 after the first entry (the
    first request's row may be 0; later requests' never are)."""
    lane = torch.arange(rows.numel(), device=rows.device, dtype=rows.dtype)
    return (rows == 0) & (lane > 0)


@contextmanager
def _compacted_forward_context(
    compaction: "_DPCompaction | None",
) -> Generator[None]:
    """The forward context as the compacted rows see it: the collectives' DP
    sizes and the padding mask that routes padding to no expert."""
    if compaction is None:
        yield
        return
    ctx = get_forward_context()
    saved = ctx.dp_metadata, ctx.is_padding
    ctx.dp_metadata = DPMetadata(compaction.sizes)
    if compaction.rows is not None:
        is_padding = compaction.is_padding
        if saved[1] is not None and saved[1].shape[0] >= compaction.num_tokens:
            assert is_padding is not None
            is_padding = is_padding | saved[1].index_select(0, compaction.rows)
        ctx.is_padding = is_padding
    try:
        yield
    finally:
        ctx.dp_metadata, ctx.is_padding = saved


@dataclass
class _Routed:
    """Routed experts' input, kept from `begin_staged` to `run_staged_experts`."""

    hidden_states: torch.Tensor
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    pre_transform_trunc_size: int | None
    post_transform_trunc_size: int | None
    # Set when the side stream dispatched the tokens.
    tokens: DispatchedTokens | None = None
    # Whether the compute stream has yet to wait for that dispatch.
    dispatch_pending: bool = False
    # Keep the compute stream's buffers alive until it waits for the gather.
    quantized: tuple | None = None
    # Set when DP ranks run the routed experts on their read rows only.
    compaction: _DPCompaction | None = None
    # VLLM_NS_MIXED_OVERLAP=2, while a piece is captured: the mixer's split op
    # captures the side graph, whose output it sets here.
    side_graph: bool = False
    side_combined: "_Combined | None" = None


@dataclass
class _Combined:
    """Routed experts' output, kept from `run_staged_experts` to the finish."""

    output: torch.Tensor
    pre_transform_trunc_size: int | None
    post_transform_trunc_size: int | None
    # Set while the side stream reduce-scatters it into `output`: it must live
    # until the compute stream waits for that.
    fused_output: torch.Tensor | None = None
    dispatch_inputs: tuple | None = None
    # VLLM_NS_MOE_AR_MERGE: the flat buffer whose head `output` is; the shared
    # experts' output goes after it, and one all-reduce reduces both.
    merged: torch.Tensor | None = None
    # `output` holds the read rows only; the finish scatters them back.
    compaction: _DPCompaction | None = None
    # Written by a side graph (VLLM_NS_MIXED_OVERLAP=2): the finish waits for it.
    side_graph: bool = False


class StagedDispatch(NamedTuple):
    """`begin_staged`'s result, passed on to the later stages.

    The side stream may still read the routing inputs after `begin_staged`
    returns. Passed to the experts op, which waits for it, they keep inductor
    from reusing their memory before then.
    """

    dependency: torch.Tensor
    hidden_states: torch.Tensor
    router_logits: torch.Tensor


# One per device, shared by all layers, so their collectives keep their order.
_side_streams: dict[torch.device, torch.cuda.Stream] = {}
# VLLM_NS_MIXED_OVERLAP=2: the side graphs' memory pool, one per device. Side
# graphs run one at a time, each joined before the next layer routes, so they
# share it; it is apart from the piecewise pool, whose graphs run beside them.
_side_pools: dict[torch.device, tuple[int, int]] = {}


def _side_stream(device: torch.device) -> torch.cuda.Stream:
    side = _side_streams.get(device)
    if side is None:
        side = _side_streams[device] = torch.cuda.Stream(device)
    return side


def _launch_on_side_stream(
    device: torch.device, done: torch.cuda.Event, launch: Callable[[], _T]
) -> _T:
    """Run `launch` on the side stream and record `done` after it.

    The side stream first waits for the compute stream's work so far (marked
    with `done` too), so it never overtakes a compute-stream read of memory
    freed to it. Tensors both streams use stay referenced until the compute
    stream waits for `done`, which keeps this safe under CUDA graph capture
    (no `record_stream`).
    """
    side = _side_stream(device)
    if side == current_stream():
        result = launch()
        done.record(side)
        return result
    done.record(current_stream())
    side.wait_event(done)
    with torch.cuda.stream(side):
        result = launch()
    done.record(side)
    return result


def _dispatch_quantizes(experts: "mk.FusedMoEExperts") -> bool:
    """Whether the dispatch quantizes the tokens for `experts`: they take
    quantized activations (NVFP4, FP8) and leave quantizing them to the
    prepare step. BF16 experts take the tokens as they are, as do experts that
    quantize their inputs themselves (`expects_unquantized_inputs`)."""
    return (
        experts.quant_config.quant_dtype is not None
        and not experts.expects_unquantized_inputs
    )


def _capturing_graph_piece() -> bool:
    """Whether a piecewise CUDA graph piece is being captured.

    A piece must join every stream it forks before it ends. A full CUDA graph
    is one capture of the whole forward pass, in runtime mode NONE or FULL.
    """
    return torch.cuda.is_current_stream_capturing() and in_piecewise_cudagraph()


class NemotronShortcutMoERunner(MoERunner):
    """`MoERunner` with the forward split into three caller-placed stages.

    Shared experts are not part of the runner: the caller runs them on its
    own input and passes their (unreduced) output to `finish_staged`.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.shared_experts is not None:
            raise ValueError("pass the shared experts output to finish_staged")
        if self.moe_config.is_sequence_parallel:
            raise NotImplementedError("staged MoE does not support sequence parallel")
        self.early_experts = False
        # With early_experts: hold FC2 until the SDSA decode attention (fc2_hold).
        self.hold_fc2 = False
        # (shared MLP,) when the layer runs the merged all-reduce finish
        # (VLLM_NS_MOE_AR_MERGE; set by the layer, a tuple so it is no submodule).
        self.ns_merge_mlp: tuple | None = None
        slots = 2 if self.enable_dbo else 1
        self._routed: list[_Routed | None] = [None] * slots
        self._combined: list[_Combined | None] = [None] * slots
        self._read_rows: torch.Tensor | None = None
        self._dp_read_rows: torch.Tensor | None = None
        # VLLM_NS_MIXED_OVERLAP=2: the mixer split op that launches this
        # layer's side graphs, and the graphs by piecewise batch descriptor.
        self._side_mixer: str | None = None
        self._side_graphs: dict[object, torch.cuda.CUDAGraph] = {}

    def set_read_rows(self, rows: torch.Tensor | None) -> None:
        """Output rows that are read, padding included (None: all). If at most
        half of the rows are read, the routed experts run only on them and the
        other rows get zeros. An MTP draft prefill reads one row per request.
        The routing and the finish still see every row. Only in TP-only
        layouts, where each rank holds the same rows; others ignore it."""
        cfg = self.moe_config
        if self.enable_dbo or cfg.dp_size > 1 or cfg.ep_size > 1 or cfg.pcp_size > 1:
            return
        self._read_rows = rows

    def set_dp_read_rows(self, rows: torch.Tensor | None) -> None:
        """`set_read_rows` with DP on the all-gather/reduce-scatter transport
        (VLLM_NS_MTP_READ_ROWS, mtp_rows.py): the rows are compacted from the
        latent fc1 to the output transform, so the collectives and the experts
        see only them. Every DP rank must pass the same number of rows (0s
        after its own)."""
        self._dp_read_rows = rows

    def _dp_compaction(self, num_tokens: int) -> _DPCompaction | None:
        """This forward's compaction across DP ranks, if any rank compacts."""
        rows = self._dp_read_rows
        dp_metadata = get_forward_context().dp_metadata
        # The early experts' held reduce-scatter runs after this forward's
        # context is gone.
        if rows is None or dp_metadata is None or self.early_experts:
            return None
        across = dp_metadata.num_tokens_across_dp_cpu
        rank = self.moe_config.dp_rank
        assert int(across[rank]) == num_tokens, (across, rank, num_tokens)
        sizes = _dp_read_row_sizes(rows.numel(), across)
        if torch.equal(sizes, across):
            path_counters.count("mtp_read_rows.moe_all_dp", num_tokens)
            return None
        if int(sizes[rank]) == num_tokens:
            # Another rank compacts: only the collectives' sizes change here.
            path_counters.count("mtp_read_rows.moe_peer_dp", num_tokens)
            return _DPCompaction(None, num_tokens, sizes, None)
        path_counters.count("mtp_read_rows.moe_rows_dp", num_tokens)
        return _DPCompaction(rows, num_tokens, sizes, _compact_padding(rows))

    def _op_layer_name(self) -> _LayerNameType:
        # Always the real name: the shared "from_forward_context" counter
        # counts one call per MoE layer.
        return LayerName(self.layer_name) if _USE_LAYERNAME else self.layer_name

    @property
    def _slot(self) -> int:
        return dbo_current_ubatch_id() if self.enable_dbo else 0

    # The side stream's events, reused across forwards: the compute stream
    # waits for each before the next forward records it again.
    @cached_property
    def _dispatch_done(self) -> torch.cuda.Event:
        return torch.cuda.Event()

    @cached_property
    def _combine_done(self) -> torch.cuda.Event:
        return torch.cuda.Event()

    @cached_property
    def _side_fork(self) -> torch.cuda.Event:
        return torch.cuda.Event()

    # Recorded eagerly after each side graph launch; the piece that holds the
    # finish waits for it through an event-wait node (external: a captured
    # wait on an event recorded outside the capture).
    @cached_property
    def _side_joined(self) -> torch.cuda.Event:
        return torch.cuda.Event(external=True)

    def hook_mixer(self, mixer_name: str) -> None:
        """Launch this layer's side graphs from the split op of the mixer named
        `mixer_name` (VLLM_NS_MIXED_OVERLAP=2): the block's first eager op
        after `begin_staged`, which does not read the routed output."""
        self._side_mixer = mixer_name
        mixed_overlap.register(mixer_name, self._launch_side_graph)

    def _side_graph_eligible(self, num_tokens: int) -> bool:
        """Whether a piecewise CUDA graph forward of `num_tokens` tokens runs
        this layer's experts as a side graph (VLLM_NS_MIXED_OVERLAP=2): the
        layer overlaps its experts in full graphs (`early_experts`) over the
        AG/RS transport with a quantizing dispatch, and a mixer launches it."""
        if not (
            mixed_overlap.ENABLED
            and self._side_mixer is not None
            and self.early_experts
            and num_tokens >= mixed_overlap.MIN_TOKENS
            and in_piecewise_cudagraph()
            and self.overlaps_transport
        ):
            return False
        kernel = self._quant_method.moe_kernel
        assert kernel is not None
        return _dispatch_quantizes(kernel.fused_experts)

    def _launch_side_graph(self) -> bool:
        """The mixer split op's hook: capture this layer's side graph if the
        piece before was just captured with it, else launch the graph of this
        batch descriptor, if any. Returns whether it launched one."""
        if not in_piecewise_cudagraph():
            return False
        batch = get_forward_context().batch_descriptor
        assert batch is not None
        routed = self._routed[self._slot]
        if routed is not None and routed.side_graph:
            if batch in self._side_graphs:
                raise RuntimeError(f"{self.layer_name}: side graph captured twice")
            if _open_side_window:
                raise RuntimeError(
                    f"{self.layer_name}: side window of {_open_side_window[0]} "
                    "still open"
                )
            graph, routed.side_combined = self._capture_side_graph(routed)
            self._side_graphs[batch] = graph
            # Creates the event, so the finish's piece captures its wait.
            self._side_joined.record(_side_stream(routed.hidden_states.device))
            _open_side_window.append(self.layer_name)
            path_counters.count("moe_mixed_overlap.graph_captured", batch)
            return False
        graph = self._side_graphs.get(batch)
        if graph is None:
            if self._side_graph_eligible(batch.num_tokens):
                raise RuntimeError(f"{self.layer_name}: no side graph for {batch}")
            return False
        main = current_stream()
        side = _side_stream(main.device)
        self._side_fork.record(main)
        side.wait_event(self._side_fork)
        with torch.cuda.stream(side):
            graph.replay()
        self._side_joined.record(side)
        return True

    def _capture_side_graph(
        self, routed: _Routed
    ) -> tuple[torch.cuda.CUDAGraph, "_Combined"]:
        """Capture the all-gather of `routed`'s quantized tokens, the experts
        and the reduce-scatter (the kernels of the piecewise path:
        `_begin_impl`'s gather, `_run_dispatched_experts`) as one graph on
        the side stream. `routed` keeps its inputs alive until the finish's
        piece is captured, past the wait for the graph."""
        kernel = self._quant_method.moe_kernel
        assert kernel is not None and routed.quantized is not None
        device = routed.hidden_states.device
        pool = _side_pools.get(device)
        if pool is None:
            pool = _side_pools[device] = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        with (
            torch.cuda.stream(_side_stream(device)),
            self._sequence_parallel_context(),
            forbid_shared_workspace(f"{self.layer_name} side graph"),
        ):
            graph.capture_begin(pool=pool)
            try:
                tokens = gather_dispatch(
                    kernel,
                    routed.hidden_states,
                    routed.quantized,
                    routed.topk_weights,
                    routed.topk_ids,
                )
                # Keep the PDL expert kernel from starting before NCCL finishes.
                tokens.topk_ids.new_full((1,), 1)
                fused_output = run_experts(
                    kernel, self.routed_experts, tokens, self.routed_experts.activation
                )
                output = fused_output.new_empty(tokens.output_shape)
                combine_tokens(kernel, tokens, fused_output, output)
            finally:
                graph.capture_end()
        combined = _Combined(
            output,
            routed.pre_transform_trunc_size,
            routed.post_transform_trunc_size,
            dispatch_inputs=(routed,),
            side_graph=True,
        )
        return graph, combined

    @property
    def overlaps_transport(self) -> bool:
        """Whether the dispatch and the combine run on the side stream.

        Only the all-gather/reduce-scatter transport, the one these experts
        use with DP. DBO overlaps it with the other microbatch instead, and
        PCP adds collectives outside the kernel. MoE LoRA is wired through
        `FusedMoEKernel.apply`, which the side-stream path does not call.
        NVFP4 experts quantize on the compute stream and overlap only the
        all-gather (see `_begin_impl`).
        """
        kernel = self._quant_method.moe_kernel
        return (
            current_platform.is_cuda()
            and not self.enable_dbo
            and not self.moe_config.is_lora_enabled
            and self.moe_config.pcp_size == 1
            and kernel is not None
            and isinstance(
                kernel.prepare_finalize, MoEPrepareAndFinalizeNaiveDPEPModular
            )
        )

    def begin_staged(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        fc1_input_fp8: torch.Tensor | None = None,
    ) -> StagedDispatch:
        """Route and dispatch `hidden_states`; returns the later stages' input.
        `fc1_input_fp8`: `hidden_states` already quantized for the routed input
        transform's static FP8 input (resid_quant.py)."""
        if fc1_input_fp8 is None:
            dependency = torch.ops.vllm.nemotron_shortcut_moe_begin(
                hidden_states, router_logits, self._op_layer_name()
            )
        else:
            dependency = torch.ops.vllm.nemotron_shortcut_moe_begin_q(
                hidden_states, fc1_input_fp8, router_logits, self._op_layer_name()
            )
        return StagedDispatch(dependency, hidden_states, router_logits)

    def receive_staged(
        self, dispatch: StagedDispatch, projections: Sequence[torch.Tensor]
    ) -> StagedDispatch:
        """Wait for the dispatch if a piecewise CUDA graph piece is captured.

        Callers place this after `projections` and before the op that ends the
        piece (an attention or GDP op), so the dispatch still overlaps the
        projections. Otherwise the experts stage waits, after the whole mixer.
        """
        dependency = torch.ops.vllm.nemotron_shortcut_moe_receive(
            dispatch.dependency, list(projections), self._op_layer_name()
        )
        return StagedDispatch(
            dependency, dispatch.hidden_states, dispatch.router_logits
        )

    def run_staged_experts(
        self, dispatch: StagedDispatch, current_path_output: torch.Tensor
    ) -> torch.Tensor:
        """Run the routed experts after `current_path_output` is computed."""
        return torch.ops.vllm.nemotron_shortcut_moe_experts(
            dispatch.dependency,
            current_path_output,
            dispatch.hidden_states,
            dispatch.router_logits,
            self._op_layer_name(),
        )

    def finish_staged(
        self,
        dependency: torch.Tensor,
        output_template: torch.Tensor,
        shared_output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Reduce, transform and add the shared output.

        `output_template` gives the result's shape and dtype.
        """
        return torch.ops.vllm.nemotron_shortcut_moe_finish(
            dependency, output_template, shared_output, self._op_layer_name()
        )

    def finish_staged_split(
        self,
        dependency: torch.Tensor,
        output_template: torch.Tensor,
        shared_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`finish_staged` without the final add: returns (reduced shared output,
        transformed routed output); their bf16 sum is `finish_staged`'s result."""
        return torch.ops.vllm.nemotron_shortcut_moe_finish_split(
            dependency, output_template, shared_output, self._op_layer_name()
        )

    def finish_staged_merged(
        self,
        dependency: torch.Tensor,
        output_template: torch.Tensor,
        shared_q: torch.Tensor,
        shared_sf: torch.Tensor,
        split: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """`finish_staged` / `finish_staged_split` given the shared experts' down
        projection input (`NemotronShortcutMLP.down_input`) instead of their
        output: the finish runs the down projection into the merged all-reduce
        buffer (VLLM_NS_MOE_AR_MERGE; moe/ar_merge.py)."""
        if split:
            return torch.ops.vllm.nemotron_shortcut_moe_finish_split_m(
                dependency, output_template, shared_q, shared_sf, self._op_layer_name()
            )
        return torch.ops.vllm.nemotron_shortcut_moe_finish_m(
            dependency, output_template, shared_q, shared_sf, self._op_layer_name()
        )

    def _merge_buffer(
        self, routed: _Routed, x: torch.Tensor, rows: torch.Tensor | None
    ) -> torch.Tensor | None:
        """The merged all-reduce buffer for this call, or None (the stock path)."""
        if self.ns_merge_mlp is None:
            return None
        cfg = self.moe_config
        kernel = self._quant_method.moe_kernel
        experts = None if kernel is None else kernel.fused_experts
        if not (
            rows is None
            and routed.pre_transform_trunc_size is None
            and cfg.tp_size > 1
            and cfg.ep_size == 1
            and cfg.dp_size == 1
            and cfg.pcp_size == 1
            and not cfg.is_sequence_parallel
            and not self.enable_dbo
            and not cfg.is_lora_enabled
            and self.routed_output_transform is not None
            and not getattr(self.routed_output_transform, "reduce_commutative", False)
            and not self._fused_output_is_reduced
            and x.dtype == torch.bfloat16
            and hasattr(experts, "ns_output_override")
        ):
            path_counters.count("moe_ar_merge.ineligible", x.shape[0])
            return None
        (mlp,) = self.ns_merge_mlp
        num_tokens, latent = x.shape
        hidden = mlp.down_proj.output_size_per_partition
        buf = ar_merge.buffer(num_tokens, latent, hidden, x)
        if not ar_merge.oneshot_ok(buf.view(-1, hidden)):
            path_counters.count("moe_ar_merge.not_oneshot", num_tokens)
            return None
        return buf

    def _reduce_merged(
        self,
        combined: _Combined,
        output: torch.Tensor,
        shared_q: torch.Tensor,
        shared_sf: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """(shared output, latent routed output, reduced) as the stock finish
        has them before the routed scale: both reduced by one all-reduce where
        the merge applies (`combined.merged`), else the stock reductions."""
        assert self.ns_merge_mlp is not None
        (mlp,) = self.ns_merge_mlp
        buf = combined.merged
        if buf is not None:
            num_tokens, latent = output.shape
            hidden = mlp.down_proj.output_size_per_partition
            view = ar_merge.shared_view(buf, num_tokens, latent, hidden)
            shared_output = mlp.down(shared_q, shared_sf, out=view)
            if shared_output is view:
                path_counters.count("moe_ar_merge.merged", num_tokens)
                reduced = tensor_model_parallel_all_reduce(buf.view(-1, hidden))
                flat = reduced.view(-1)
                shared = ar_merge.shared_view(flat, num_tokens, latent, hidden)
                routed = ar_merge.latent_view(flat, num_tokens, latent)
                if envs.VLLM_NS_MOE_AR_MERGE_CHECK:
                    self._check_merged(
                        buf, num_tokens, latent, hidden, shared, routed, shared_q, shared_sf
                    )
                return shared, routed, True
            path_counters.count("moe_ar_merge.down_no_out", num_tokens)
        else:
            path_counters.count("moe_ar_merge.stock", output.shape[0])
            shared_output = mlp.down(shared_q, shared_sf)
        output, reduced = self._maybe_reduce_routed_output_before_transform(
            output, self._fused_output_is_reduced
        )
        shared_output = self._maybe_reduce_shared_expert_output(shared_output, reduced)
        return shared_output, output, reduced

    def _check_merged(
        self,
        buf: torch.Tensor,
        num_tokens: int,
        latent: int,
        hidden: int,
        shared: torch.Tensor,
        routed: torch.Tensor,
        shared_q: torch.Tensor,
        shared_sf: torch.Tensor,
    ) -> None:
        """VLLM_NS_MOE_AR_MERGE_CHECK (outside CUDA graph capture): the stock
        shared down projection (its own output tensor) and the stock two
        all-reduces of the same partials, compared byte for byte."""
        if torch.cuda.is_current_stream_capturing():
            return
        assert self.ns_merge_mlp is not None
        (mlp,) = self.ns_merge_mlp
        partial = ar_merge.shared_view(buf, num_tokens, latent, hidden)
        ref_partial = mlp.down(shared_q, shared_sf)
        ref_routed = tensor_model_parallel_all_reduce(
            ar_merge.latent_view(buf, num_tokens, latent).clone()
        )
        ref_shared = tensor_model_parallel_all_reduce(ref_partial)

        def same(a: torch.Tensor, b: torch.Tensor) -> bool:
            return torch.equal(a.view(torch.int16), b.view(torch.int16))

        checks = {
            "gemm": same(ref_partial, partial),
            "routed": same(ref_routed, routed),
            "shared": same(ref_shared, shared),
        }
        for name, ok in checks.items():
            path_counters.count(
                f"moe_ar_merge.check_{name}_" + ("equal" if ok else "differ"),
                num_tokens,
            )
        if not all(checks.values()):
            logger.warning(
                "%s: merged MoE all-reduce path differs from the stock one: %s "
                "(max |diff| gemm %s, routed %s, shared %s)",
                self.layer_name,
                checks,
                (ref_partial.float() - partial.float()).abs().max().item(),
                (ref_routed.float() - routed.float()).abs().max().item(),
                (ref_shared.float() - shared.float()).abs().max().item(),
            )

    def _begin_impl(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        fc1_input_fp8: torch.Tensor | None = None,
    ) -> torch.Tensor:
        slot = self._slot
        if self._routed[slot] is not None or self._combined[slot] is not None:
            raise RuntimeError(f"{self.layer_name}: a staged forward is pending")
        if self.overlaps_transport:
            logger.info_once(
                "Nemotron Shortcut MoE: all-gather and reduce-scatter run on a "
                "side stream, overlapped with the mixer and the shared experts"
            )
            kernel = self._quant_method.moe_kernel
            assert kernel is not None
            early = (
                self.early_experts
                and torch.cuda.is_current_stream_capturing()
                and not in_piecewise_cudagraph()
            )
            quantizing = _dispatch_quantizes(kernel.fused_experts)
            compaction = self._dp_compaction(hidden_states.shape[0])
            if fc1_input_fp8 is not None:
                # The FP8 routed read (VLLM_NS_FC1_FP8_DP) needs the
                # synchronous route: only the quantizing dispatch below routes
                # on this stream. Otherwise use the bf16 read.
                path_counters.count(
                    "moe_fc1_fp8_dp." + ("taken" if quantizing else "fallback"),
                    hidden_states.shape[0],
                )
                if not quantizing:
                    fc1_input_fp8 = None
            # A side graph's collectives take the full DP sizes: never compact.
            side_graph = (
                quantizing
                and compaction is None
                and _capturing_graph_piece()
                and self._side_graph_eligible(hidden_states.shape[0])
            )
            if quantizing:
                # With the entire NVFP4 dispatch on the side stream, CUDA
                # graph capture hit an illegal memory access. Keep routing
                # and quantization together so only the gather crosses streams.
                routed = self._route(
                    hidden_states,
                    router_logits,
                    dispatch=False,
                    fc1_input_fp8=fc1_input_fp8,
                    compaction=compaction,
                )
                quantized = quantize_for_dispatch(kernel, routed.hidden_states)
                routed.quantized = quantized
                # Else the mixer's split op captures the rest (_launch_side_graph).
                routed.side_graph = side_graph
                if not side_graph:

                    def gather() -> DispatchedTokens:
                        # The DP chunk sizes the collective takes.
                        with (
                            _compacted_forward_context(compaction),
                            self._sequence_parallel_context(),
                        ):
                            return gather_dispatch(
                                kernel,
                                routed.hidden_states,
                                quantized,
                                routed.topk_weights,
                                routed.topk_ids,
                            )

                    routed.tokens = _launch_on_side_stream(
                        hidden_states.device, self._dispatch_done, gather
                    )
            else:
                if early:
                    # Inductor can reuse both inputs before the combine joins.
                    hidden_states = hidden_states.clone()
                    router_logits = router_logits.clone()
                routed = _launch_on_side_stream(
                    hidden_states.device,
                    self._dispatch_done,
                    lambda: self._route(
                        hidden_states, router_logits, True, compaction=compaction
                    ),
                )
            if early:
                assert routed.tokens is not None
                side = _side_streams[hidden_states.device]
                with torch.cuda.stream(side), self._sequence_parallel_context():
                    # Keep the PDL expert kernel from starting before NCCL finishes.
                    routed.tokens.topk_ids.new_full((1,), 1)
                    if self.hold_fc2:
                        combined = self._run_held_experts(routed, routed.tokens, side)
                    else:
                        combined = self._run_dispatched_experts(routed, routed.tokens)
                routed.tokens = None
                combined.dispatch_inputs = (routed, hidden_states, router_logits)
                self._combined[slot] = combined
            elif not side_graph:
                routed.dispatch_pending = True
        else:
            routed = self._route(
                hidden_states,
                router_logits,
                dispatch=False,
                fc1_input_fp8=fc1_input_fp8,
            )
        self._routed[slot] = routed
        return hidden_states.new_empty(0)

    def _prequantized_input_transform(
        self, block_input: torch.Tensor, fc1_input_fp8: torch.Tensor
    ) -> torch.Tensor:
        """The routed input transform (latent fc1, static FP8) on an input the
        caller already quantized with the transform's input scale."""
        from vllm.model_executor.layers.fusion.quant_activation import (
            QuantizedActivation,
        )
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kFp8StaticTensorSym,
        )

        transform = self.routed_input_transform
        assert transform is not None
        qa = QuantizedActivation(
            data=fc1_input_fp8,
            scale=transform.input_scale,
            orig_dtype=block_input.dtype,
            orig_shape=block_input.shape,
            quant_key=kFp8StaticTensorSym,
        )
        result = transform(qa)
        return result[0] if isinstance(result, tuple) else result

    def _route(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        dispatch: bool,
        fc1_input_fp8: torch.Tensor | None = None,
        compaction: _DPCompaction | None = None,
    ) -> _Routed:
        if compaction is not None and compaction.rows is not None:
            # From the latent fc1 on, the read rows only.
            rows = compaction.rows
            hidden_states = hidden_states.index_select(0, rows)
            router_logits = router_logits.index_select(0, rows)
            if fc1_input_fp8 is not None:
                fc1_input_fp8 = fc1_input_fp8.index_select(0, rows)
        block_input = hidden_states
        if fc1_input_fp8 is None:
            hidden_states, _ = self.apply_routed_input_transform(hidden_states)
        else:
            hidden_states = self._prequantized_input_transform(
                block_input, fc1_input_fp8
            )
        # The block input sizes the final output: the transform returns to it.
        hidden_states, pre_trunc, post_trunc = self._maybe_pad_hidden_states(
            block_input, hidden_states
        )
        self.routed_experts._ensure_moe_quant_config_init()
        with (
            _compacted_forward_context(compaction),
            self._sequence_parallel_context(),
        ):
            hidden_states, router_logits, hidden_states_scale = self._maybe_dispatch(
                hidden_states, router_logits
            )
            # Only the PCP gather pre-quantizes, and only for monolithic kernels.
            assert hidden_states_scale is None
            topk_weights, topk_ids = self.router.select_experts(
                hidden_states=hidden_states,
                router_logits=router_logits,
                topk_indices_dtype=self._quant_method.topk_indices_dtype,
            )
            tokens = None
            if dispatch:
                kernel = self._quant_method.moe_kernel
                assert kernel is not None
                tokens = dispatch_tokens(
                    kernel, self.routed_experts, hidden_states, topk_weights, topk_ids
                )
        return _Routed(
            hidden_states,
            topk_weights,
            topk_ids,
            pre_trunc,
            post_trunc,
            tokens,
            compaction=compaction,
        )

    def _receive_impl(self) -> None:
        routed = self._routed[self._slot]
        if routed is None:
            raise RuntimeError(f"{self.layer_name}: begin_staged was not called")
        if routed.dispatch_pending and _capturing_graph_piece():
            current_stream().wait_event(self._dispatch_done)
            routed.dispatch_pending = False

    def _experts_impl(self, dependency: torch.Tensor) -> torch.Tensor:
        slot = self._slot
        routed = self._routed[slot]
        if routed is None:
            raise RuntimeError(f"{self.layer_name}: begin_staged was not called")
        self._routed[slot] = None
        if self._combined[slot] is not None:
            if self.hold_fc2:
                fc2_hold.flush(dependency.device)
            return torch.empty_like(dependency)
        if routed.side_graph:
            if routed.side_combined is None:
                raise RuntimeError(
                    f"{self.layer_name}: no side graph captured (mixer split op "
                    f"{self._side_mixer} did not run)"
                )
            # The combined output holds `routed` until the finish: no cycle.
            self._combined[slot], routed.side_combined = routed.side_combined, None
            return torch.empty_like(dependency)
        # The reduce-scatter's sizes are those of the all-gather.
        with (
            _compacted_forward_context(routed.compaction),
            self._sequence_parallel_context(),
        ):
            if routed.tokens is None:
                combined = self._run_experts(routed)
            else:
                combined = self._run_dispatched_experts(routed, routed.tokens)
        combined.compaction = routed.compaction
        self._combined[slot] = combined
        return torch.empty_like(dependency)

    def _run_experts(self, routed: _Routed) -> _Combined:
        x, weights, ids = routed.hidden_states, routed.topk_weights, routed.topk_ids
        num_tokens, rows = x.shape[0], self._read_rows
        # Above half the rows, the gathers and the scatter cost more than they save.
        if rows is not None and 2 * rows.numel() <= num_tokens:
            path_counters.count("mtp_routed_experts.read_rows", num_tokens)
            x, weights, ids = (t.index_select(0, rows) for t in (x, weights, ids))
        else:
            if rows is not None:
                path_counters.count("mtp_routed_experts.all_rows", num_tokens)
            rows = None
        merged = self._merge_buffer(routed, x, rows)
        experts = None
        if merged is not None:
            # The routed experts write their output into the merged buffer's head.
            experts = self._quant_method.moe_kernel.fused_experts
            experts.ns_output_override = ar_merge.latent_view(
                merged, num_tokens, x.shape[1]
            )
            experts.ns_override_used = False
        try:
            output = self.routed_experts.forward_modular(
                x=x, topk_weights=weights, topk_ids=ids
            )
        finally:
            if experts is not None:
                experts.ns_output_override = None
        if isinstance(output, UnfinalizedMoEOutput):
            raise NotImplementedError("staged MoE needs a finalized output")
        output = self._maybe_combine(None, output)
        assert isinstance(output, torch.Tensor)
        if experts is not None:
            assert merged is not None
            if experts.ns_override_used:
                output = ar_merge.latent_view(merged, num_tokens, x.shape[1])
            else:
                path_counters.count("moe_ar_merge.override_unused", num_tokens)
                merged = None
        if rows is not None:
            output = _scatter_rows(output, rows, num_tokens)
        return _Combined(
            output,
            routed.pre_transform_trunc_size,
            routed.post_transform_trunc_size,
            merged=merged,
        )

    def _run_dispatched_experts(
        self, routed: _Routed, tokens: DispatchedTokens
    ) -> _Combined:
        if routed.dispatch_pending:
            current_stream().wait_event(self._dispatch_done)
        kernel = self._quant_method.moe_kernel
        assert kernel is not None
        fused_output = run_experts(
            kernel, self.routed_experts, tokens, self.routed_experts.activation
        )
        output = fused_output.new_empty(tokens.output_shape)
        # The caller's shared experts overlap the reduce-scatter.
        _launch_on_side_stream(
            output.device,
            self._combine_done,
            lambda: combine_tokens(kernel, tokens, fused_output, output),
        )
        return _Combined(
            output,
            routed.pre_transform_trunc_size,
            routed.post_transform_trunc_size,
            fused_output,
        )

    def _run_held_experts(
        self, routed: _Routed, tokens: DispatchedTokens, side: torch.cuda.Stream
    ) -> _Combined:
        """`_run_dispatched_experts` on the side stream (the caller's current
        stream), with FC2 and the reduce-scatter left to `fc2_hold`'s release."""
        kernel = self._quant_method.moe_kernel
        assert kernel is not None
        with fc2_hold.deferred_gemm2() as gemm2:
            fused_output = run_experts(
                kernel, self.routed_experts, tokens, self.routed_experts.activation
            )
        output = fused_output.new_empty(tokens.output_shape)

        def release(event: torch.cuda.Event | None) -> None:
            if event is not None:
                side.wait_event(event)
            with torch.cuda.stream(side), self._sequence_parallel_context():
                if event is not None:
                    # Keep FC2's PDL launch from overtaking the wait.
                    tokens.topk_ids.new_full((1,), 1)
                for launch, args, kwargs in gemm2:
                    launch(*args, **kwargs)
                combine_tokens(kernel, tokens, fused_output, output)
            self._combine_done.record(side)

        if gemm2:
            fc2_hold.hold(output.device, release)
        else:
            # No tokens: nothing to hold.
            release(None)
        return _Combined(
            output,
            routed.pre_transform_trunc_size,
            routed.post_transform_trunc_size,
            fused_output,
        )

    if TYPE_CHECKING:

        @overload
        def _finish_impl(
            self, shared_output: torch.Tensor | None, split: Literal[False] = False
        ) -> torch.Tensor: ...

        @overload
        def _finish_impl(
            self, shared_output: torch.Tensor | None, split: Literal[True]
        ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def _finish_impl(
        self,
        shared_output: torch.Tensor | None,
        split: bool = False,
        shared_q: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """`shared_q`: the shared down projection's input instead of
        `shared_output` (VLLM_NS_MOE_AR_MERGE)."""
        slot = self._slot
        combined = self._combined[slot]
        if combined is None:
            raise RuntimeError(f"{self.layer_name}: run_staged_experts was not called")
        self._combined[slot] = None
        if combined.fused_output is not None:
            current_stream().wait_event(self._combine_done)
        if combined.side_graph:
            # After the shared experts, which the side graph overlaps too.
            current_stream().wait_event(self._side_joined)
            _open_side_window.remove(self.layer_name)
        if shared_q is not None:
            # The shared down projection runs here; merged all-reduce or stock.
            output = combined.output
            if combined.pre_transform_trunc_size is not None:
                output = output[..., : combined.pre_transform_trunc_size]
                combined.merged = None
            shared_output, output, reduced = self._reduce_merged(
                combined, output, *shared_q
            )
        else:
            # The same steps as MoERunner.forward after its custom op.
            output = combined.output
            if combined.pre_transform_trunc_size is not None:
                output = output[..., : combined.pre_transform_trunc_size]
            output, reduced = self._maybe_reduce_routed_output_before_transform(
                output, self._fused_output_is_reduced
            )
            shared_output = self._maybe_reduce_shared_expert_output(
                shared_output, reduced
            )
        shared_output, output = self._maybe_apply_routed_scale_to_output(
            shared_output, output
        )
        output = self.apply_routed_output_transform(output)
        compaction = combined.compaction
        if compaction is not None and compaction.rows is not None:
            # After the output transform: unread rows get no routed output.
            output = _scatter_rows(output, compaction.rows, compaction.num_tokens)
        if split:
            # Both parts are final (no all-reduce of their sum follows); the
            # caller adds them.
            cfg = self.moe_config
            assert shared_output is not None
            assert (
                reduced
                or cfg.is_sequence_parallel
                or cfg.skip_final_all_reduce
                or (cfg.tp_size == 1 and cfg.ep_size == 1)
            ), "the split MoE output needs reduced parts"
            t = combined.post_transform_trunc_size
            if t is not None:
                shared_output = shared_output[..., :t].contiguous()
                output = output[..., :t].contiguous()
            return shared_output, output
        if shared_output is not None:
            output = shared_output + output
        return self._maybe_reduce_final_output(
            output, combined.post_transform_trunc_size, reduced
        )


def _scatter_rows(
    compact: torch.Tensor, rows: torch.Tensor, num_tokens: int
) -> torch.Tensor:
    """Row `rows[i]` of a zeroed `num_tokens`-row tensor gets `compact[i]`.

    Rows are distinct but for padding, which is 0 and may follow a real 0 in
    the first entry. Each later 0 writes a scratch row instead, so no row is
    written twice (no host sync to find the padding)."""
    lane = torch.arange(rows.numel(), device=rows.device, dtype=rows.dtype)
    dst = torch.where((rows == 0) & (lane > 0), num_tokens + lane, rows)
    output = compact.new_zeros((num_tokens + rows.numel(), *compact.shape[1:]))
    return output.index_copy_(0, dst, compact)[:num_tokens]


def _runner(layer_name: _LayerNameType) -> NemotronShortcutMoERunner:
    runner = get_layer_from_name(_resolve_layer_name(layer_name))
    assert isinstance(runner, NemotronShortcutMoERunner)
    return runner


def _begin(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    layer_name: _LayerNameType,
) -> torch.Tensor:
    return _runner(layer_name)._begin_impl(hidden_states, router_logits)


def _begin_fake(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    layer_name: _LayerNameType,
) -> torch.Tensor:
    return hidden_states.new_empty(0)


def _receive(
    dependency: torch.Tensor,
    projections: list[torch.Tensor],
    layer_name: _LayerNameType,
) -> torch.Tensor:
    # `projections` is only an ordering input.
    _runner(layer_name)._receive_impl()
    return torch.empty_like(dependency)


def _receive_fake(
    dependency: torch.Tensor,
    projections: list[torch.Tensor],
    layer_name: _LayerNameType,
) -> torch.Tensor:
    return torch.empty_like(dependency)


def _experts(
    dependency: torch.Tensor,
    current_path_output: torch.Tensor,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    layer_name: _LayerNameType,
) -> torch.Tensor:
    # Only `dependency` is read: `current_path_output` orders the op after the
    # mixer, and the routing inputs stay alive while the side stream reads them.
    return _runner(layer_name)._experts_impl(dependency)


def _experts_fake(
    dependency: torch.Tensor,
    current_path_output: torch.Tensor,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    layer_name: _LayerNameType,
) -> torch.Tensor:
    return torch.empty_like(dependency)


def _begin_q(
    hidden_states: torch.Tensor,
    fc1_input_fp8: torch.Tensor,
    router_logits: torch.Tensor,
    layer_name: _LayerNameType,
) -> torch.Tensor:
    return _runner(layer_name)._begin_impl(hidden_states, router_logits, fc1_input_fp8)


def _begin_q_fake(
    hidden_states: torch.Tensor,
    fc1_input_fp8: torch.Tensor,
    router_logits: torch.Tensor,
    layer_name: _LayerNameType,
) -> torch.Tensor:
    return hidden_states.new_empty(0)


def _finish(
    dependency: torch.Tensor,
    output_template: torch.Tensor,
    shared_output: torch.Tensor | None,
    layer_name: _LayerNameType,
) -> torch.Tensor:
    output = _runner(layer_name)._finish_impl(shared_output)
    # The fake returns the template's dtype; keep the real op to it.
    return output.to(output_template.dtype)


def _finish_fake(
    dependency: torch.Tensor,
    output_template: torch.Tensor,
    shared_output: torch.Tensor | None,
    layer_name: _LayerNameType,
) -> torch.Tensor:
    return torch.empty_like(output_template)


def _finish_split(
    dependency: torch.Tensor,
    output_template: torch.Tensor,
    shared_output: torch.Tensor,
    layer_name: _LayerNameType,
) -> tuple[torch.Tensor, torch.Tensor]:
    shared, output = _runner(layer_name)._finish_impl(shared_output, split=True)
    shared = shared.to(output_template.dtype)
    # Not reduced here (TP 1), `shared` is `shared_output` or a view of it, and
    # a custom op may not return its input's memory.
    if (
        shared.untyped_storage().data_ptr()
        == shared_output.untyped_storage().data_ptr()
    ):
        shared = shared.clone()
    return shared, output.to(output_template.dtype)


def _finish_split_fake(
    dependency: torch.Tensor,
    output_template: torch.Tensor,
    shared_output: torch.Tensor,
    layer_name: _LayerNameType,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(output_template), torch.empty_like(output_template)


def _finish_m(
    dependency: torch.Tensor,
    output_template: torch.Tensor,
    shared_q: torch.Tensor,
    shared_sf: torch.Tensor,
    layer_name: _LayerNameType,
) -> torch.Tensor:
    output = _runner(layer_name)._finish_impl(None, shared_q=(shared_q, shared_sf))
    return output.to(output_template.dtype)


def _finish_m_fake(
    dependency: torch.Tensor,
    output_template: torch.Tensor,
    shared_q: torch.Tensor,
    shared_sf: torch.Tensor,
    layer_name: _LayerNameType,
) -> torch.Tensor:
    return torch.empty_like(output_template)


def _finish_split_m(
    dependency: torch.Tensor,
    output_template: torch.Tensor,
    shared_q: torch.Tensor,
    shared_sf: torch.Tensor,
    layer_name: _LayerNameType,
) -> tuple[torch.Tensor, torch.Tensor]:
    shared, output = _runner(layer_name)._finish_impl(
        None, split=True, shared_q=(shared_q, shared_sf)
    )
    # Both are fresh all-reduce outputs (or views of one), never an input's memory.
    return shared.to(output_template.dtype), output.to(output_template.dtype)


def _finish_split_m_fake(
    dependency: torch.Tensor,
    output_template: torch.Tensor,
    shared_q: torch.Tensor,
    shared_sf: torch.Tensor,
    layer_name: _LayerNameType,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(output_template), torch.empty_like(output_template)


direct_register_custom_op(
    op_name="nemotron_shortcut_moe_begin",
    op_func=_begin,
    fake_impl=_begin_fake,
)
direct_register_custom_op(
    op_name="nemotron_shortcut_moe_receive",
    op_func=_receive,
    fake_impl=_receive_fake,
)
direct_register_custom_op(
    op_name="nemotron_shortcut_moe_experts",
    op_func=_experts,
    fake_impl=_experts_fake,
)
direct_register_custom_op(
    op_name="nemotron_shortcut_moe_finish",
    op_func=_finish,
    fake_impl=_finish_fake,
)
direct_register_custom_op(
    op_name="nemotron_shortcut_moe_begin_q",
    op_func=_begin_q,
    fake_impl=_begin_q_fake,
)
direct_register_custom_op(
    op_name="nemotron_shortcut_moe_finish_split",
    op_func=_finish_split,
    fake_impl=_finish_split_fake,
)
direct_register_custom_op(
    op_name="nemotron_shortcut_moe_finish_m",
    op_func=_finish_m,
    fake_impl=_finish_m_fake,
)
direct_register_custom_op(
    op_name="nemotron_shortcut_moe_finish_split_m",
    op_func=_finish_split_m,
    fake_impl=_finish_split_m_fake,
)

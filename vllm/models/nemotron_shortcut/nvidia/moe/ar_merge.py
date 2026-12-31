# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One all-reduce for a TP MoE layer's two partial outputs (VLLM_NS_MOE_AR_MERGE).

Under tensor parallelism the staged MoE reduces two partial sums per layer: the
routed experts' latent output [T, L], before its nonlinear output transform,
and the shared experts' output [T, H]. Both are BF16 and both take FlashInfer's
one-shot MNNVL all-reduce, which reduces every element on its own: each rank
sums the world's values of that element in FP32, in rank order 0..world-1, and
rounds once (`reduceOneshotDeterministic`). Where the merge applies, the two
partials are laid out back to back in one flat buffer (the routed experts and
the shared down projection write into it directly), the buffer is viewed as
rows of H and one call of the same kernel reduces it. Every element gets the
same sum as before, so the result is bit-identical, with one kernel launch and
one cross-rank handshake fewer per layer. The tail of the last row is padding
that nobody reads.

The merge is taken only where that argument holds: a TP-only layer, BF16
partials, and a reduction that runs on FlashInfer's MNNVL workspace within its
one-shot size (`oneshot_ok`, checked per shape). The two separate reductions
are smaller than the merged one, so they are one-shot too.
"""

import math

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_ONESHOT: dict[tuple, bool] = {}


def rows(num_tokens: int, latent: int, hidden: int) -> int:
    """Rows of `hidden` that hold `num_tokens` rows of `latent` + `hidden`."""
    return math.ceil(num_tokens * (latent + hidden) / hidden)


def buffer(num_tokens: int, latent: int, hidden: int, like: torch.Tensor):
    """The flat merged buffer: [rows * hidden] in `like`'s dtype and device."""
    n = rows(num_tokens, latent, hidden) * hidden
    return torch.empty(n, dtype=like.dtype, device=like.device)


def latent_view(buf: torch.Tensor, num_tokens: int, latent: int) -> torch.Tensor:
    return buf[: num_tokens * latent].view(num_tokens, latent)


def shared_view(
    buf: torch.Tensor, num_tokens: int, latent: int, hidden: int
) -> torch.Tensor:
    start = num_tokens * latent
    return buf[start : start + num_tokens * hidden].view(num_tokens, hidden)


def _decide(t: torch.Tensor) -> tuple[bool, str]:
    try:
        from flashinfer.comm.trtllm_mnnvl_ar import MNNVL_ONE_SHOT_THRESHOLD

        from vllm.distributed.parallel_state import get_tp_group
    except ImportError as e:
        return False, f"import: {e}"
    comm = get_tp_group().device_communicator
    fi = getattr(comm, "fi_ar_comm", None)
    if fi is None or fi.disabled:
        return False, "no FlashInfer all-reduce"
    # The paths CudaCommunicator.all_reduce tries before FlashInfer's.
    qr = getattr(comm, "qr_comm", None)
    if qr is not None and not qr.disabled and qr.should_quick_allreduce(t):
        return False, "quick all-reduce first"
    pcie = getattr(comm, "fi_pcie_ipc_ar_comm", None)
    if pcie is not None and pcie.should_use(t):
        return False, "PCIe IPC all-reduce first"
    if not fi.should_use_fi_ar(t):
        return False, "FlashInfer all-reduce declines the merged shape"
    workspace = fi._get_workspace(t.shape[1], t.dtype)
    if type(workspace).__name__ != "MNNVLAllReduceFusionWorkspace":
        return False, f"workspace {type(workspace).__name__}, not MNNVL"
    # MNNVLAllreduceFusionStrategy.select_strategy's AUTO rule.
    size = t.shape[0] * t.shape[1] * comm.world_size * t.element_size()
    if size > MNNVL_ONE_SHOT_THRESHOLD:
        return False, f"{size} B over the one-shot threshold"
    return True, "one-shot MNNVL"


def oneshot_ok(t: torch.Tensor) -> bool:
    """Whether tensor_model_parallel_all_reduce(t) runs FlashInfer's one-shot
    MNNVL kernel. Cached per shape and dtype (host-only checks)."""
    key = (tuple(t.shape), t.dtype)
    ok = _ONESHOT.get(key)
    if ok is None:
        ok, why = _decide(t)
        _ONESHOT[key] = ok
        logger.info(
            "Nemotron Shortcut MoE all-reduce merge for %s rows of %s: %s (%s)",
            t.shape[0],
            t.shape[1],
            "on" if ok else "off",
            why,
        )
    return ok

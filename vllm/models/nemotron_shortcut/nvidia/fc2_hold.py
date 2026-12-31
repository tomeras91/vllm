# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hold an SDSA layer's routed-expert FC2 until its decode attention starts.

Opt-in for A/B runs: VLLM_NS_HOLD_FC2=ready|done (default 0, off).

With the expert overlap (`NemotronShortcutMoERunner.early_experts`, captured
full CUDA graphs only), an SDSA layer's routed experts run on the side stream
beside its mixer. Their FC2 is launched right behind FC1 (PDL) and, as a
persistent grid of one CTA per SM, takes the SMs before the decode attention
is ready: the attention then waits for FC2's CTAs to retire.

With the hold, the runner launches FC1 at once but defers FC2 and the
reduce-scatter. The SDSA decode launcher (`nvfp4_native.decode`) releases them
on the side stream behind an event recorded on the compute stream:

- ``ready``: after the slots kernel, which the attention follows with PDL. The
  side stream waits for the slots kernel to finish and runs a one-element fill
  before FC2, so FC2's own PDL launch cannot overtake that wait: FC2 is
  launched after the attention and takes the SMs the attention leaves.
- ``done``: after the attention: FC2 starts when the attention has finished.

The GEMM2 launch is intercepted inside FlashInfer's fused MoE call; with the
fused finalize nothing after GEMM2 in that call depends on it. A hold the
attention did not release (another attention path) is launched when the
experts stage runs, as the default order would have it. Kernels, buffers and
results are those of the default order; only the cross-stream order changes.
Counted with path_counters (`moe_fc2_hold.*`).
"""

import contextlib
import os
from collections.abc import Callable, Iterator

import torch

from vllm.models.nemotron_shortcut.nvidia import path_counters

MODE = os.environ.get("VLLM_NS_HOLD_FC2", "0").strip().lower()
if MODE not in ("0", "ready", "done"):
    raise ValueError(f"VLLM_NS_HOLD_FC2 must be 0, ready or done, not {MODE!r}")
ENABLED = MODE != "0"

# Per device index: the release of the pending hold, and the event marking the
# compute stream's point it waits for ("ready" only).
_pending: dict[int, Callable[[torch.cuda.Event | None], None]] = {}
_marks: dict[int, torch.cuda.Event] = {}
_events: dict[int, torch.cuda.Event] = {}


@contextlib.contextmanager
def deferred_gemm2() -> Iterator[list]:
    """Within the context, FlashInfer's CuTe-DSL MoE records its GEMM2 launch
    (fused finalize) in the yielded list instead of issuing it."""
    from flashinfer.fused_moe.cute_dsl import _routed_nvfp4 as pre
    from flashinfer.fused_moe.cute_dsl import fused_moe as fm
    from flashinfer.fused_moe.cute_dsl.blackwell import moe_swap_ab as sab

    calls: list = []

    def defer(fn):
        def deferred(*args, **kwargs):
            if not kwargs.get("use_fused_finalize", False):
                raise RuntimeError("the FC2 hold needs the fused finalize")
            calls.append((fn, args, kwargs))

        return deferred

    # The pre-FC2 routing-weights path (_routed_nvfp4) binds GEMM2 at import.
    plain = fm.blockscaled_contiguous_grouped_gemm_finalize_fusion
    swap = sab.launch_finalize_gemm
    routed = pre.grouped_gemm
    fm.blockscaled_contiguous_grouped_gemm_finalize_fusion = defer(plain)
    sab.launch_finalize_gemm = defer(swap)
    pre.grouped_gemm = defer(routed)
    try:
        yield calls
    finally:
        fm.blockscaled_contiguous_grouped_gemm_finalize_fusion = plain
        sab.launch_finalize_gemm = swap
        pre.grouped_gemm = routed


def hold(device: torch.device, release: Callable[[torch.cuda.Event | None], None]):
    """Register `release` (launches FC2 and the reduce-scatter on the side
    stream, after waiting for the event it is given, if any)."""
    if device.index in _pending:
        raise RuntimeError("an FC2 hold is already pending on this device")
    _pending[device.index] = release
    _marks.pop(device.index, None)
    path_counters.count("moe_fc2_hold.deferred")


def _event(index: int) -> torch.cuda.Event:
    event = _events.get(index)
    if event is None:
        event = _events[index] = torch.cuda.Event()
    return event


def after_slots(device: torch.device) -> None:
    """Called by the SDSA decode launcher after its slots kernel."""
    if MODE == "ready" and device.index in _pending:
        event = _event(device.index)
        event.record(torch.cuda.current_stream(device))
        _marks[device.index] = event


def after_attention(device: torch.device, rows: int) -> None:
    """Called by the SDSA decode launcher after its attention kernel."""
    release = _pending.pop(device.index, None)
    if release is None:
        return
    event = _marks.pop(device.index, None)
    if event is None:
        event = _event(device.index)
        event.record(torch.cuda.current_stream(device))
    release(event)
    path_counters.count(f"moe_fc2_hold.{MODE}", detail=f"rows={rows}")


def flush(device: torch.device) -> None:
    """Launch a hold the attention did not release, with no extra wait."""
    release = _pending.pop(device.index, None)
    _marks.pop(device.index, None)
    if release is not None:
        release(None)
        path_counters.count("moe_fc2_hold.flushed")

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mixed-step expert overlap as side-stream CUDA graphs (VLLM_NS_MIXED_OVERLAP=2).

In a piecewise CUDA graph forward (mixed prefill + decode steps), a shortcut
block's routed experts and their DP transport (all-gather, experts,
reduce-scatter) run as one CUDA graph per MoE layer and graph size on the MoE
side stream, beside the block's mixer. The graph is launched from the mixer's
own split op (GDP, SDSA indexer), the first eager point after the routing
piece, so the overlap adds no graph pieces: the MoE runner registers itself
here under the mixer op's layer name, and the op calls `launch` first. The
runner (moe/runner.py) captures the graph, launches it and joins it.

Only for piecewise graph sizes of at least VLLM_NS_MIXED_OVERLAP_MIN_TOKENS
tokens (default 1024); other forwards keep the stock path.
"""

import os
from collections.abc import Callable

from vllm.forward_context import get_forward_context
from vllm.models.nemotron_shortcut.nvidia import path_counters

ENABLED = os.environ.get("VLLM_NS_MIXED_OVERLAP", "0").strip() == "2"
MIN_TOKENS = int(os.environ.get("VLLM_NS_MIXED_OVERLAP_MIN_TOKENS", "1024"))

_launchers: dict[str, Callable[[], bool]] = {}
# Path counters: (forward context, graph tokens, launches) of the current
# forward, tallied when the next forward launches its first graph.
_tally: list = [None, 0, 0]


def register(mixer_name: str, launch: Callable[[], bool]) -> None:
    """`launch` runs first in the split op of the mixer named `mixer_name` and
    returns whether it launched a side graph."""
    _launchers[mixer_name] = launch


def launch(mixer_name: str) -> None:
    if not ENABLED:
        return
    launcher = _launchers.get(mixer_name)
    if launcher is not None and launcher() and path_counters.ENABLED:
        _count_launch()


def _count_launch() -> None:
    path_counters.count("moe_mixed_overlap.graph")
    ctx = get_forward_context()
    if _tally[0] is not ctx:
        if _tally[0] is not None:
            path_counters.count(
                f"moe_mixed_overlap.per_forward.{_tally[1]}x{_tally[2]}"
            )
        batch = ctx.batch_descriptor
        _tally[:] = [ctx, batch.num_tokens if batch is not None else -1, 0]
    _tally[2] += 1

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in counters of which code path a guarded call took, for A/B runs.

Off unless VLLM_NS_PATH_COUNTERS=1: `count` then returns at once. When on, each
call adds one to `<name>.<mode>`, where mode is "capture" while a CUDA graph is
being captured (a captured graph repeats that path on every replay) and "eager"
otherwise, and logs all counters at powers of two and every 65536 counts:

    NS path counters: {'gdp_verify.rowsplit.eager': 4, ...}

A count while capturing also logs its `detail` (for example the token count of
the graph), so the log shows which graph sizes took which path.
"""

import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

ENABLED = os.environ.get("VLLM_NS_PATH_COUNTERS", "0") == "1"
STATS: dict[str, int] = {}
_LOG_EVERY = 1 << 16


def count(name: str, detail: object = None) -> None:
    if not ENABLED:
        return
    # is_initialized: never create a CUDA context (e.g. in the scheduler).
    capturing = torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing()
    key = f"{name}.{'capture' if capturing else 'eager'}"
    n = STATS[key] = STATS.get(key, 0) + 1
    if capturing and detail is not None:
        logger.info("NS path counters: captured %s (%s)", name, detail)
    if n % _LOG_EVERY == 0 or (n < _LOG_EVERY and n & (n - 1) == 0):
        logger.info("NS path counters: %s", dict(sorted(STATS.items())))

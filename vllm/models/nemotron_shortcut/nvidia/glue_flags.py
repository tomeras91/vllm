# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode glue changes, each behind its own variable. VLLM_NS_FC1_FP8_DP is on
by default (=0 turns it off); the others are off by default (the default path is
unchanged when their variable is unset).

* VLLM_NS_SDSA_EARLY_Q_QUANT=1: the SDSA core's static FP8 query quant runs
  before the indexer op instead of after it. The indexer op is a graph
  splitting op, so the quant otherwise lands after the indexer's Top-K, where it
  competes for SMs with the routed experts on the side stream. Same op, same
  scale, same bytes: only its position in the step changes.
* VLLM_NS_FC1_FP8_DP (default 1): the boundary kernel also emits the MoE routed read as
  static FP8 for the latent fc1 under data parallelism, where the all-gather
  transport quantizes on the compute stream (the route itself is synchronous
  there). The bytes are the ones the separate QuantFP8 kernel writes.
* VLLM_NS_RESID_MAXNREG=<n>: register cap for the wide-residual boundary
  kernels whose grid would take more than one wave at the kernel's natural
  occupancy (two CTAs per SM at 128 registers). The cap only changes ptxas's
  register allocation (same TTGIR), so the arithmetic is unchanged.
* VLLM_NS_LMHEAD_FP8_BACKEND=<cublas|cutlass|cudnn|cute-dsl|auto>: the
  FlashInfer bmm_fp8 backend of the FP8 LM head. Backends accumulate in a
  different order (not bit-identical; same input and output precision).
"""

import os

import torch


def _flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default) == "1"


SDSA_EARLY_Q_QUANT = _flag("VLLM_NS_SDSA_EARLY_Q_QUANT")
FC1_FP8_DP = _flag("VLLM_NS_FC1_FP8_DP", "1")
RESID_MAXNREG = int(os.environ.get("VLLM_NS_RESID_MAXNREG", "0") or 0)
LMHEAD_FP8_BACKEND = os.environ.get("VLLM_NS_LMHEAD_FP8_BACKEND", "") or None

# CTAs per SM the boundary kernels reach without a cap (128 registers x 256
# threads): grids above this many CTAs per SM take a second wave.
_NATURAL_CTAS_PER_SM = 2

_sm_count: dict[int, int] = {}


def num_sms(device: torch.device) -> int:
    index = device.index if device.index is not None else torch.cuda.current_device()
    n = _sm_count.get(index)
    if n is None:
        n = _sm_count[index] = torch.cuda.get_device_properties(
            index
        ).multi_processor_count
    return n


def resid_maxnreg(grid: int, device: torch.device) -> int | None:
    """The register cap for a boundary-kernel launch of `grid` CTAs, or None
    (no cap) when the flag is off or the grid fits in one wave as it is."""
    if RESID_MAXNREG <= 0 or device.type != "cuda":
        return None
    if grid <= _NATURAL_CTAS_PER_SM * num_sms(device):
        return None
    return RESID_MAXNREG

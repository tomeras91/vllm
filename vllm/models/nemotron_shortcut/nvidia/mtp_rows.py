# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_NS_MTP_READ_ROWS=1: the MTP draft prefill's work after attention runs
on the rows it reads.

A draft prefill reads one output row per request but runs every row of the
batch through its attention output projection and its MoE. With the flag, the
dense projections there (`wrap`) and the routed experts from the latent fc1 on
(`NemotronShortcutMoERunner.set_dp_read_rows`) run on the read rows; the other
rows get zeros. Attention and the KV and indexer-K writes run before, on every
row.

The wrapped projections are opaque ops that keep the batch's row count, so the
traced graph keeps its shapes. A call compacts iff at most half of its rows are
read, the routed experts' rule. The rule depends only on the row counts, so a
captured graph replays the decision it captured.
"""

from collections.abc import Callable

import torch
from torch import nn

import vllm.envs as envs
from vllm.utils.torch_utils import direct_register_custom_op

from . import path_counters
from .moe.runner import _scatter_rows

ENABLED = envs.VLLM_NS_MTP_READ_ROWS

# Prefix -> (layer, its class's own forward).
_layers: dict[str, tuple[nn.Module, Callable]] = {}
_classes: dict[type, type] = {}
_rows: list[torch.Tensor | None] = [None]


def set_rows(rows: torch.Tensor | None) -> None:
    """The draft prefill's read rows, padding (0s after the first) included."""
    _rows[0] = rows


def compact_rows(num_tokens: int) -> torch.Tensor | None:
    """The rows a `num_tokens`-row call runs on, or None (all of them)."""
    rows = _rows[0]
    return rows if rows is not None and 0 < 2 * rows.numel() <= num_tokens else None


def _linear(x: torch.Tensor, name: str) -> torch.Tensor:
    layer, forward = _layers[name]
    num_tokens = x.shape[0]
    rows = compact_rows(num_tokens)
    if rows is None:
        path_counters.count("mtp_read_rows.linear_all", num_tokens)
        return forward(layer, x)[0]
    path_counters.count("mtp_read_rows.linear_rows", num_tokens)
    return _scatter_rows(forward(layer, x.index_select(0, rows))[0], rows, num_tokens)


def _linear_fake(x: torch.Tensor, name: str) -> torch.Tensor:
    return x.new_empty((x.shape[0], _layers[name][0].output_size_per_partition))


direct_register_custom_op(
    op_name="nemotron_shortcut_mtp_rows_linear",
    op_func=_linear,
    fake_impl=_linear_fake,
)


def _forward(self: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, None]:
    return torch.ops.vllm.nemotron_shortcut_mtp_rows_linear(x, self.prefix), None


def wrap(layer: nn.Module) -> None:
    """Run `layer`, a vLLM linear without bias, on the read rows. Its class
    becomes a subclass whose forward is the op; parameters stay as they are."""
    assert getattr(layer, "bias", None) is None, layer.prefix
    cls = type(layer)
    _layers[layer.prefix] = (layer, cls.forward)
    sub = _classes.get(cls)
    if sub is None:
        sub = _classes[cls] = type(
            f"ReadRows{cls.__name__}", (cls,), {"forward": _forward}
        )
    layer.__class__ = sub

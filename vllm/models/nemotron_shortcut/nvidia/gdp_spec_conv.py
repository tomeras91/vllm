# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The GDP MTP verify's conv update with every load issued up front.

A drop-in for `causal_conv1d_update` as the verify calls it (width 4, SiLU, no
bias, conv state in the dim-first layout, `num_accepted_tokens` and
`query_start_loc` given). `_causal_conv1d_update_kernel` runs a runtime token
loop that reloads x after each output store; here the window's x rows, the
state history and the weights are loaded before the first store, the token
loop is unrolled on registers, and each channel's rolled state row is written
with one vector store. Per element the arithmetic is the same: bf16 tap
products summed in fp32 from zero in tap order, SiLU as acc / (1 + exp(-acc)),
so the outputs and the conv state are bit-identical.
"""

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

BLOCK_N = 256


@triton.jit
def _spec_conv_kernel(
    x_ptr,
    w_ptr,
    cs_ptr,
    cidx_ptr,
    nacc_ptr,
    qsl_ptr,
    dim,
    num_cache_lines,
    s_x_tok,
    s_w_dim: tl.constexpr,
    s_w_width: tl.constexpr,
    s_cs_seq: tl.constexpr,
    s_cs_dim: tl.constexpr,
    s_ci: tl.constexpr,
    null_block_id: tl.constexpr,
    T: tl.constexpr,
    SLP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PDL: tl.constexpr,
):
    idx_seq = tl.program_id(0)
    idx_feats = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_w = idx_feats < dim
    # The weights are constants: read before waiting on the producer.
    w_base = w_ptr + idx_feats * s_w_dim
    w_col0 = tl.load(w_base, mask_w, other=0.0)
    w_col1 = tl.load(w_base + s_w_width, mask_w, other=0.0)
    w_col2 = tl.load(w_base + 2 * s_w_width, mask_w, other=0.0)
    w_col3 = tl.load(w_base + 3 * s_w_width, mask_w, other=0.0)
    if PDL:
        tl.extra.cuda.gdc_wait()
    coord = tl.load(cidx_ptr + idx_seq * s_ci).to(tl.int64)
    q0 = tl.load(qsl_ptr + idx_seq).to(tl.int64)
    q1 = tl.load(qsl_ptr + idx_seq + 1).to(tl.int64)
    off = tl.load(nacc_ptr + idx_seq).to(tl.int64) - 1
    seqlen = q1 - q0
    if (coord != null_block_id) & (seqlen > 0):
        x_base = x_ptr + q0 * s_x_tok + idx_feats
        row = cs_ptr + coord * s_cs_seq + idx_feats * s_cs_dim
        col0 = tl.load(row + off, mask_w, 0.0)
        col1 = tl.load(row + off + 1, mask_w, 0.0)
        col2 = tl.load(row + off + 2, mask_w, 0.0)
        # The reference reads the rolled state's history under this mask too.
        live = coord < num_cache_lines
        h0 = tl.where(live, col1, 0.0)
        h1 = tl.where(live, col2, 0.0)
        x0 = tl.load(x_base, mask_w & (seqlen > 0))
        if T > 1:
            x1 = tl.load(x_base + s_x_tok, mask_w & (seqlen > 1))
        if T > 2:
            x2 = tl.load(x_base + 2 * s_x_tok, mask_w & (seqlen > 2))
        if T > 3:
            x3 = tl.load(x_base + 3 * s_x_tok, mask_w & (seqlen > 3))
        if T > 4:
            x4 = tl.load(x_base + 4 * s_x_tok, mask_w & (seqlen > 4))
        if T > 5:
            x5 = tl.load(x_base + 5 * s_x_tok, mask_w & (seqlen > 5))
        if T > 6:
            x6 = tl.load(x_base + 6 * s_x_tok, mask_w & (seqlen > 6))
        if T > 7:
            x7 = tl.load(x_base + 7 * s_x_tok, mask_w & (seqlen > 7))
        # Outputs in place on x: each element is read and written by one thread.
        c0 = col0
        c1 = col1
        c2 = col2
        for t in tl.static_range(T):
            if t == 0:
                xt = x0
            elif t == 1:
                xt = x1
            elif t == 2:
                xt = x2
            elif t == 3:
                xt = x3
            elif t == 4:
                xt = x4
            elif t == 5:
                xt = x5
            elif t == 6:
                xt = x6
            else:
                xt = x7
            acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
            acc += c0 * w_col0
            acc += c1 * w_col1
            acc += c2 * w_col2
            acc += xt * w_col3
            c0 = c1
            c1 = c2
            c2 = xt
            acc = acc / (1 + tl.exp(-acc))
            tl.store(x_base + t * s_x_tok, acc, mask=mask_w & (t < seqlen))
        # The rolled state row [old[o + 1], old[o + 2], x_0 .. x_{seqlen - 1}]
        # as one [BLOCK_N, SLP] tile, a channel's entries in one thread; the
        # entries past T + 2 are filler that is not stored.
        r01 = tl.join(h0, h1)
        if T == 2:
            r = tl.join(r01, tl.join(x0, x1))
        elif T == 3:
            r = tl.join(
                tl.join(r01, tl.join(x0, x1)), tl.join(tl.join(x2, x2), tl.join(x2, x2))
            )
        elif T == 4:
            r = tl.join(tl.join(r01, tl.join(x0, x1)), tl.join(tl.join(x2, x3), r01))
        elif T == 5:
            r = tl.join(
                tl.join(r01, tl.join(x0, x1)), tl.join(tl.join(x2, x3), tl.join(x4, x4))
            )
        elif T == 6:
            r = tl.join(
                tl.join(r01, tl.join(x0, x1)), tl.join(tl.join(x2, x3), tl.join(x4, x5))
            )
        elif T == 7:
            r = tl.join(
                tl.join(
                    tl.join(r01, tl.join(x0, x1)),
                    tl.join(tl.join(x2, x3), tl.join(x4, x5)),
                ),
                tl.join(
                    tl.join(tl.join(x6, x6), tl.join(x6, x6)),
                    tl.join(tl.join(x6, x6), tl.join(x6, x6)),
                ),
            )
        else:
            r = tl.join(
                tl.join(
                    tl.join(r01, tl.join(x0, x1)),
                    tl.join(tl.join(x2, x3), tl.join(x4, x5)),
                ),
                tl.join(
                    tl.join(tl.join(x6, x7), tl.join(x7, x7)),
                    tl.join(tl.join(x7, x7), tl.join(x7, x7)),
                ),
            )
        # join nests each new axis last, so entry e sits at e's bits reversed.
        if SLP == 4:
            r = tl.permute(r, (0, 2, 1))
        elif SLP == 8:
            r = tl.permute(r, (0, 3, 2, 1))
        else:
            r = tl.permute(r, (0, 4, 3, 2, 1))
        r = tl.reshape(r, (BLOCK_N, SLP))
        ii = tl.arange(0, SLP)[None, :]
        dst = row[:, None] + ii
        if seqlen == T:
            tl.store(dst, r, mask=mask_w[:, None] & (ii < T + 2))
        else:
            tl.store(dst, r, mask=mask_w[:, None] & (ii < seqlen + 2))
    # After the stores, so waiting dependents don't starve a multi-wave grid.
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()


def spec_conv_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    conv_state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    query_start_loc: torch.Tensor,
    max_query_len: int,
) -> bool:
    """`causal_conv1d_update(x, conv_state, weight, None, "silu",
    conv_state_indices, num_accepted_tokens, query_start_loc, max_query_len)`
    in place on `x` [tokens, dim], bit for bit; False (nothing launched) for a
    call outside the shapes this kernel takes."""
    T = max_query_len
    dim, batch = x.size(-1), conv_state_indices.size(0)
    if not (
        current_platform.is_cuda()
        and x.dim() == 2
        and x.stride(1) == 1
        and x.dtype == conv_state.dtype == weight.dtype == torch.bfloat16
        and weight.shape == (dim, 4)
        and conv_state.dim() == 3
        and conv_state.size(1) == dim
        # Rows may be longer than the window: only the first T + 2 are rolled.
        and conv_state.size(2) >= T + 2
        and conv_state.stride(1) == conv_state.size(2)
        and conv_state.stride(2) == 1
        and 2 <= T <= 8
        and conv_state_indices.dim() == 1
        and batch > 0
        # The metadata is read at unit stride.
        and num_accepted_tokens.is_contiguous()
        and num_accepted_tokens.size(0) >= batch
        and query_start_loc.is_contiguous()
        and query_start_loc.size(0) > batch
    ):
        return False
    pdl = current_platform.is_arch_support_pdl()
    _spec_conv_kernel[(batch, triton.cdiv(dim, BLOCK_N))](
        x,
        weight,
        conv_state,
        conv_state_indices,
        num_accepted_tokens,
        query_start_loc,
        dim,
        conv_state.size(0),
        x.stride(0),
        *weight.stride(),
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state_indices.stride(0),
        NULL_BLOCK_ID,
        T=T,
        SLP=triton.next_power_of_2(T + 2),
        BLOCK_N=BLOCK_N,
        PDL=pdl,
        launch_pdl=pdl,
        num_warps=4,
    )
    return True

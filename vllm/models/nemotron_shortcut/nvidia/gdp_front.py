# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDP prefill front end in one kernel.

Otherwise a GDP layer's prefill branch runs three kernels before the chunked
prefill kernel:
`_causal_conv1d_fwd_kernel` (conv1d + SiLU over the in_proj rows, writes a
[T, conv_dim] bf16 buffer and the conv-state window), `_splitnorm_kernel`
(re-reads that buffer: value rows copied, key / query rows L2-normalised) and
`_gdp_gates_kernel` (g and beta from a / b). This kernel does all three in
one launch: each CTA reads a [BT, 128] tile of the conv input once (+ a 3-row
halo from the previous tokens or the conv state), stages it in shared memory,
convolves, and writes value / key / query straight to the tensors the prefill
kernel reads; one extra CTA column computes the gates. The [T, conv_dim]
intermediate is never written or re-read.

Bit-identity (checked bitwise against the three kernels by the tests):
* conv: per channel, the conv kernel's statement order: bf16 tap products
  summed in fp32 from +0.0 in tap order (x[t-3] w0, x[t-2] w1, x[t-1] w2,
  x[t] w3), SiLU as acc / (1 + exp(-acc)) in fp32, rounded to bf16;
* key / query: split-norm's l2norm on the bf16-rounded conv output, with the
  same expression DAG and the same register layout along the row (8 contiguous
  bf16 per thread, 16 lanes, one warp per row), so every row has the same
  reduction tree; value rows are the bf16 conv output itself;
* gates: _gdp_gates_kernel's per-element libdevice expressions (same compile
  options: fp fusion on, reflect-ftz off), elementwise;
* conv state: the chunk-0 program of each (sequence, 128-channel tile) reads
  the old window for its halo and then writes positions 0..2 exactly as the
  conv kernel's chunk-0 program does (incl. the short-row shift), after a CTA
  barrier.
Programs are (sequence, BT-token chunk) x (gates | 128-channel tile); a CTA finds
its sequence by a scan over query_start_loc (rows <= MAX_SEQS, else the caller
keeps the three kernels).
"""

from __future__ import annotations

import functools
import os
from collections import deque

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

logger = init_logger(__name__)

# The tile: BT tokens per program (a power of 2, at least 16) and its warps.
# VLLM_NS_GDP_FRONT_TILE=<BT>x<WARPS> (e.g. 128x8) overrides them; every tile
# computes each token the same way, so the outputs are bitwise the same.
BT = 64
WARPS = 4
# the row-stream variants' default tile
ROWS_BT = 64
ROWS_WARPS = 4
MAX_SEQS = 64

# The kernel is defined where vLLM has Triton, so that the module imports
# without it. Nothing in the GDP prefill runs without Triton: the conv,
# split-norm and gates kernels this one replaces are Triton kernels too. With
# Triton present, an import or definition error here raises.
if HAS_TRITON:
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.language.extra import libdevice
    from triton.experimental.gluon.language.nvidia.ampere import async_copy

    @gluon.jit
    def _gdc():
        # griddepcontrol.wait, then launch_dependents (as gdp_splitnorm.py)
        gl.inline_asm_elementwise(
            "griddepcontrol.wait; // $0",
            "=r",
            [],
            dtype=gl.int32,
            is_pure=False,
            pack=1,
        )
        gl.inline_asm_elementwise(
            "griddepcontrol.launch_dependents; // $0",
            "=r",
            [],
            dtype=gl.int32,
            is_pure=False,
            pack=1,
        )

    @gluon.jit
    def _front_gates(
        a_ptr,
        s_a,
        b_ptr,
        s_b,
        dtb_ptr,
        nea_ptr,
        g_ptr,
        beta_ptr,
        T,
        row0,
        rowmap_ptr,
        H: gl.constexpr,
        NBH: gl.constexpr,
        HP: gl.constexpr,
        NBP: gl.constexpr,
        GS: gl.constexpr,
        LG: gl.constexpr,
        ROWMAP: gl.constexpr,
    ):
        rows = row0 + gl.arange(0, GS, layout=gl.SliceLayout(1, LG))
        r2 = gl.expand_dims(rows, 1).to(gl.int64)
        rm = gl.expand_dims(rows < T, 1)
        # the output rows: the rows themselves, or their phase-order rows
        if ROWMAP:
            w2 = gl.expand_dims(
                gl.load(rowmap_ptr + rows, mask=rows < T, other=0), 1
            ).to(gl.int64)
        else:
            w2 = r2
        # g = exp(-exp(A_log) * softplus(float(a) + dt_bias)), per element as
        # _gdp_gates_kernel computes it
        h = gl.expand_dims(gl.arange(0, HP, layout=gl.SliceLayout(0, LG)), 0)
        m = rm & (h < H)
        a = gl.load(a_ptr + r2 * s_a + h, mask=m, other=0.0).to(gl.float32)
        x = libdevice.add_rn(a, gl.load(dtb_ptr + h, mask=m, other=0.0))
        sp = gl.where(x > 20.0, x, libdevice.log1p(libdevice.exp(x)))
        decay = libdevice.mul_rn(gl.load(nea_ptr + h, mask=m, other=0.0), sp)
        gl.store(g_ptr + w2 * H + h, libdevice.exp(decay), mask=m)
        # beta = float(bf16(sigmoid(b)))
        j = gl.expand_dims(gl.arange(0, NBP, layout=gl.SliceLayout(0, LG)), 0)
        mb = rm & (j < NBH)
        bv = gl.load(b_ptr + r2 * s_b + j, mask=mb, other=0.0).to(gl.float32)
        sig = gl.div_rn(1.0, 1.0 + libdevice.exp(-bv))
        gl.store(beta_ptr + w2 * NBH + j, sig.to(gl.bfloat16).to(gl.float32), mask=mb)

    @gluon.jit
    def _front_conv(x0, x1, x2, x3, w0, w1, w2, w3):
        # the conv kernel's per-channel statement order
        acc = gl.zeros_like(x0.to(gl.float32)) + (x0 * w0).to(gl.float32)
        acc = acc + (x1 * w1).to(gl.float32)
        acc = acc + (x2 * w2).to(gl.float32)
        acc = acc + (x3 * w3).to(gl.float32)
        acc = acc / (1 + gl.exp(-acc))
        return acc.to(gl.bfloat16)

    @gluon.jit
    def _front_weights(w_ptr, c0, cols):
        wp = w_ptr + (c0 + cols) * 4
        w0 = gl.expand_dims(gl.load(wp), 0)
        w1 = gl.expand_dims(gl.load(wp + 1), 0)
        w2 = gl.expand_dims(gl.load(wp + 2), 0)
        w3 = gl.expand_dims(gl.load(wp + 3), 0)
        return w0, w1, w2, w3

    @gluon.jit
    def _add_chunks(x, y):
        return x + y

    # Slicing off speculative rows changes gate and metadata alignment.
    # Preserve the alignment hints for the wide convolution and state loads.
    @gluon.jit(
        do_not_specialize=["T", "nseq", "s_cidx", "s_a", "s_b"],
        do_not_specialize_on_alignment=[
            "a_ptr",
            "b_ptr",
            "cidx_ptr",
            "hinit_ptr",
            "qsl_ptr",
            "rowmap_ptr",
        ],
    )
    def _front_kernel(
        x_ptr,
        s_x,
        w_ptr,
        cs_ptr,
        s_cs_seq,
        s_cs_dim,
        s_cs_tok,
        num_cache_lines,
        cidx_ptr,
        s_cidx,
        hinit_ptr,
        qsl_ptr,
        nseq,
        v_ptr,
        k_ptr,
        q_ptr,
        a_ptr,
        s_a,
        b_ptr,
        s_b,
        dtb_ptr,
        nea_ptr,
        g_ptr,
        beta_ptr,
        T,
        eps,
        rowmap_ptr,
        NV: gl.constexpr,
        NK: gl.constexpr,
        NQ: gl.constexpr,
        H: gl.constexpr,
        NBH: gl.constexpr,
        HP: gl.constexpr,
        NBP: gl.constexpr,
        BT: gl.constexpr,
        SUB: gl.constexpr,
        L: gl.constexpr,
        LH: gl.constexpr,
        LG: gl.constexpr,
        GS: gl.constexpr,
        NULL_ID: gl.constexpr,
        GATES: gl.constexpr,
        ASYNC_COPY: gl.constexpr,
        PDL: gl.constexpr,
        ROWMAP: gl.constexpr,
        MAX_SEQS: gl.constexpr,
    ):
        if PDL:
            _gdc()
        pid = gl.program_id(0)
        cid = gl.program_id(1)
        if cid == 0:
            # gates of rows [pid * BT, pid * BT + BT) of the flat token range
            if GATES:
                # Keep one copy of the libdevice-heavy gate code.
                for gs in range(BT // GS):
                    _front_gates(
                        a_ptr,
                        s_a,
                        b_ptr,
                        s_b,
                        dtb_ptr,
                        nea_ptr,
                        g_ptr,
                        beta_ptr,
                        T,
                        pid * BT + gs * GS,
                        rowmap_ptr,
                        H,
                        NBH,
                        HP,
                        NBP,
                        GS,
                        LG,
                        ROWMAP,
                    )
        else:
            # A warp scans two sequences per lane. Empty intervals never match.
            layout: gl.constexpr = gl.BlockedLayout([2], [32], [gl.num_warps()], [0])
            rows = gl.arange(0, MAX_SEQS, layout=layout)
            lo = gl.load(qsl_ptr + rows, mask=rows < nseq, other=0)
            hi = gl.load(qsl_ptr + rows + 1, mask=rows < nseq, other=0)
            counts = gl.cdiv(hi - lo, BT)
            end = gl.associative_scan(counts, 0, _add_chunks)
            start = end - counts
            hit = (start <= pid) & (pid < end)
            seq = gl.sum(gl.where(hit, rows + 1, 0), 0) - 1
            chunk = pid - gl.sum(gl.where(hit, start, 0), 0)
            if seq >= 0:
                coord = gl.load(cidx_ptr + seq * s_cidx).to(gl.int64)
                if coord != NULL_ID:
                    s_start = gl.load(qsl_ptr + seq)
                    seqlen = gl.load(qsl_ptr + seq + 1) - s_start
                    t_off = chunk * BT
                    c0 = (cid - 1) * 128
                    SH: gl.constexpr = gl.SwizzledSharedLayout(
                        vec=1, per_phase=1, max_phase=1, order=[1, 0]
                    )
                    # rows [BT - 4, BT): tokens t_off - 4 .. t_off - 1 (halo);
                    # rows [BT, 2 BT): tokens t_off .. t_off + BT - 1
                    xs_smem = gl.allocate_shared_memory(gl.bfloat16, [2 * BT, 128], SH)
                    rm = gl.arange(0, BT, layout=gl.SliceLayout(1, L))
                    cols = gl.arange(0, 128, layout=gl.SliceLayout(0, L))
                    c2 = gl.expand_dims(cols, 0)
                    tok = gl.expand_dims(t_off + rm, 1)
                    # Overlap the aligned tile load with the halo and weights.
                    if ASYNC_COPY:
                        async_copy.async_load(
                            xs_smem.slice(BT, BT, dim=0),
                            x_ptr + (s_start + tok).to(gl.int64) * s_x + c0 + c2,
                            mask=(tok < seqlen) & (c2 < 128),
                        )
                        async_copy.commit_group()
                        w0, w1, w2, w3 = _front_weights(w_ptr, c0, cols)
                    # halo / conv-state tiles: [4, 128] in LH
                    hr = gl.expand_dims(
                        gl.arange(0, 4, layout=gl.SliceLayout(1, LH)), 1
                    )
                    hc = gl.expand_dims(
                        gl.arange(0, 128, layout=gl.SliceLayout(0, LH)), 0
                    )
                    cs_base = (
                        cs_ptr + coord * s_cs_seq + (c0 + hc).to(gl.int64) * s_cs_dim
                    )
                    if chunk == 0:
                        hinit = gl.load(hinit_ptr + seq).to(gl.int1)
                        # prior tokens -3 .. -1 = conv-state positions 0 .. 2
                        hmask = (hr >= 1) & (hc < 128) & hinit
                        halo = gl.load(
                            cs_base + (hr - 1) * s_cs_tok, mask=hmask, other=0.0
                        )
                        # the new window (positions 0 .. 2), as the conv
                        # kernel's chunk-0 program builds it
                        src = hr - (3 - seqlen)
                        xmask = (src >= 0) & (src < seqlen) & (hc < 128)
                        newx = gl.load(
                            x_ptr + (s_start + src).to(gl.int64) * s_x + c0 + hc,
                            mask=xmask,
                            other=0.0,
                        )
                        omask = (
                            (coord < num_cache_lines)
                            & ((hr + seqlen) < 3)
                            & (hc < 128)
                            & hinit
                        )
                        old = gl.load(
                            cs_base + (hr + seqlen) * s_cs_tok, mask=omask, other=0.0
                        )
                        neww = gl.where(omask, old, newx)
                    else:
                        hmask = (hr >= 1) & (hc < 128)
                        halo = gl.load(
                            x_ptr
                            + (s_start + t_off - 4 + hr).to(gl.int64) * s_x
                            + c0
                            + hc,
                            mask=hmask,
                            other=0.0,
                        )
                        neww = halo
                    xs_smem.slice(BT - 4, 4, dim=0).store(halo)
                    if ASYNC_COPY:
                        # Each thread waits for its copies. The barrier
                        # below makes the tile visible to all warps.
                        async_copy.wait_group(0)
                    else:
                        main = gl.load(
                            x_ptr + (s_start + tok).to(gl.int64) * s_x + c0 + c2,
                            mask=(tok < seqlen) & (c2 < 128),
                            other=0.0,
                        )
                        xs_smem.slice(BT, BT, dim=0).store(main)
                    gl.barrier()
                    if chunk == 0:
                        gl.store(
                            cs_base + hr * s_cs_tok, neww, mask=(hr < 3) & (hc < 128)
                        )
                    if not ASYNC_COPY:
                        w0, w1, w2, w3 = _front_weights(w_ptr, c0, cols)
                    rs = gl.arange(0, SUB, layout=gl.SliceLayout(1, L))
                    # shifted row windows: smem gathers (16-byte ld.shared; a
                    # slice must start at a multiple of its length)
                    zc = gl.expand_dims(cols * 0, 0)
                    if c0 < NV * 64:
                        for sb in gl.static_range(BT // SUB):
                            y = _front_conv(
                                xs_smem.gather(
                                    gl.expand_dims(BT + sb * SUB - 3 + rs, 1) + zc, 0
                                ),
                                xs_smem.gather(
                                    gl.expand_dims(BT + sb * SUB - 2 + rs, 1) + zc, 0
                                ),
                                xs_smem.gather(
                                    gl.expand_dims(BT + sb * SUB - 1 + rs, 1) + zc, 0
                                ),
                                xs_smem.gather(
                                    gl.expand_dims(BT + sb * SUB + rs, 1) + zc, 0
                                ),
                                w0,
                                w1,
                                w2,
                                w3,
                            )
                            tr = gl.expand_dims(t_off + sb * SUB + rs, 1)
                            if ROWMAP:
                                vrow = gl.load(
                                    rowmap_ptr + s_start + tr,
                                    mask=tr < seqlen,
                                    other=0,
                                ).to(gl.int64)
                            else:
                                vrow = (s_start + tr).to(gl.int64)
                            gl.store(
                                v_ptr + vrow * (NV * 64) + c0 + c2,
                                y,
                                mask=(tr < seqlen) & (c2 < 128),
                            )
                    else:
                        is_k = c0 < NV * 64 + NK * 128
                        for sb in gl.static_range(BT // SUB):
                            y = _front_conv(
                                xs_smem.gather(
                                    gl.expand_dims(BT + sb * SUB - 3 + rs, 1) + zc, 0
                                ),
                                xs_smem.gather(
                                    gl.expand_dims(BT + sb * SUB - 2 + rs, 1) + zc, 0
                                ),
                                xs_smem.gather(
                                    gl.expand_dims(BT + sb * SUB - 1 + rs, 1) + zc, 0
                                ),
                                xs_smem.gather(
                                    gl.expand_dims(BT + sb * SUB + rs, 1) + zc, 0
                                ),
                                w0,
                                w1,
                                w2,
                                w3,
                            )
                            tr = gl.expand_dims(t_off + sb * SUB + rs, 1)
                            xmask = tr < seqlen
                            # split-norm's l2norm (gdp_splitnorm.py), same DAG
                            xs = y.to(gl.float32)
                            square = xs * xs
                            square_sum = gl.expand_dims(
                                gl.sum(gl.where(xmask, square, 0.0), 1), 1
                            )
                            # gl.rsqrt as split-norm's build emits it (rsqrt.approx.ftz;
                            # this kernel is built reflect-ftz off for the gates)
                            rsq = gl.inline_asm_elementwise(
                                "rsqrt.approx.ftz.f32 $0, $1;",
                                "=f,f",
                                [square_sum + eps],
                                dtype=gl.float32,
                                is_pure=True,
                                pack=1,
                            )
                            yn = (xs * rsq).to(gl.bfloat16)
                            if ROWMAP:
                                orow = gl.load(
                                    rowmap_ptr + s_start + tr, mask=xmask, other=0
                                ).to(gl.int64)
                            else:
                                orow = (s_start + tr).to(gl.int64)
                            if is_k:
                                gl.store(
                                    k_ptr + orow * (NK * 128) + (c0 - NV * 64) + c2,
                                    yn,
                                    mask=xmask & (c2 < 128),
                                )
                            else:
                                gl.store(
                                    q_ptr
                                    + orow * (NQ * 128)
                                    + (c0 - NV * 64 - NK * 128)
                                    + c2,
                                    yn,
                                    mask=xmask & (c2 < 128),
                                )


    # -----------------------------------------------------------------------
    # The row-stream variant (VLLM_NS_GDP_FRONT_ROWS / VLLM_NS_GDP_FRONT_FP32CONV).
    # The base kernel gathers the conv's 4 shifted row windows from shared
    # memory for every output row. Here a CTA's BT rows are S = 2 * WARPS row
    # streams of RB consecutive rows (stream s: rows s * RB .. s * RB + RB - 1;
    # one row per half-warp, 8 channels per lane, as split-norm's layout L), and
    # each stream walks its rows keeping the 3 previous rows in registers: one
    # shared-memory row load per output row instead of 4 gathers. The per-row
    # statements are the base kernel's (`_front_conv`, split-norm's DAG), so
    # without FP32CONV the outputs are bitwise the base kernel's. FP32CONV takes
    # the conv's products in fp32 (FFMA on x unpacked once) instead of rounding
    # each bf16 product to bf16: inputs, weights and outputs keep their dtypes.
    # -----------------------------------------------------------------------
    @gluon.jit
    def _rows_load(
        smem,
        x_ptr,
        s_x,
        s_start,
        t0,
        seqlen,
        c0,
        J0: gl.constexpr,
        J: gl.constexpr,
        STRIDE: gl.constexpr,
        S: gl.constexpr,
        L: gl.constexpr,
        LO_CHECK: gl.constexpr,
    ):
        # smem row j * S + s = x row t0 + s * STRIDE + j of the sequence (128
        # channels from c0), J0 <= j < J, s < S; zero outside [0, seqlen)
        # (cp.async zero-fill). Rows j * S .. j * S + S - 1 then slice as one
        # [S, 128] row set (a slice starts at a multiple of its length). One
        # base address per thread; block j adds j rows to it.
        s2 = gl.expand_dims(gl.arange(0, S, layout=gl.SliceLayout(1, L)), 1)
        c2 = gl.expand_dims(gl.arange(0, 128, layout=gl.SliceLayout(0, L)), 0)
        tt = t0 + s2 * STRIDE
        base = x_ptr + (s_start + tt).to(gl.int64) * s_x + c0 + c2
        cmask = c2 < 128
        for j in gl.static_range(J0, J):
            if LO_CHECK:
                m = (tt + j >= 0) & (tt + j < seqlen) & cmask
            else:
                m = (tt + j < seqlen) & cmask
            async_copy.async_load(smem.slice(j * S, S, dim=0), base + j * s_x, mask=m)

    def _silu_asm(n: int) -> str:
        """PTX of `_silu` for n packed elements (n even): outputs $0.., acc
        $n... t = acc * -log2e, 1 + e and acc * rcp are packed fp32x2 ops
        (lane-wise the same IEEE operations as their scalar forms). The fast
        path runs unless some b = 1 + e of the group exceeds 2^126; then the
        group takes div.full itself."""
        h = n // 2
        L = ["{", ".reg .pred p;", ".reg .f32 k, one;", ".reg .b64 kk, oo;"]
        L += [f".reg .b64 a{j}, t{j}, e{j}, b{j}, r{j}, y{j};" for j in range(h)]
        L += [f".reg .f32 ts{i}, es{i}, bs{i}, rs{i};" for i in range(n)]
        L += ["mov.b32 k, 0fBFB8AA3B;", "mov.b32 one, 0f3F800000;",
              "mov.b64 kk, {k, k};", "mov.b64 oo, {one, one};"]
        L += [f"mov.b64 a{j}, {{${n + 2 * j}, ${n + 2 * j + 1}}};" for j in range(h)]
        L += [f"mul.rn.f32x2 t{j}, a{j}, kk;" for j in range(h)]
        L += [f"mov.b64 {{ts{2 * j}, ts{2 * j + 1}}}, t{j};" for j in range(h)]
        L += [f"ex2.approx.ftz.f32 es{i}, ts{i};" for i in range(n)]
        L += [f"mov.b64 e{j}, {{es{2 * j}, es{2 * j + 1}}};" for j in range(h)]
        L += [f"add.rn.f32x2 b{j}, e{j}, oo;" for j in range(h)]
        L += [f"mov.b64 {{bs{2 * j}, bs{2 * j + 1}}}, b{j};" for j in range(h)]
        # the group's largest b (3-input max; NaN operands are ignored, as a
        # compare with NaN is false)
        vals = [f"bs{i}" for i in range(n)]
        L += [".reg .f32 m<%d>;" % n]
        mi = 0
        while len(vals) > 1:
            take = vals[:3] if len(vals) >= 3 else vals[:2]
            vals = vals[len(take):]
            L += [f"max.f32 m{mi}, {', '.join(take)};"]
            vals.append(f"m{mi}")
            mi += 1
        L += [f"setp.gt.f32 p, {vals[0]}, 0f7E800000;"]
        L += ["@p bra SILU_SLOW_${:uid};"]
        L += [f"rcp.approx.ftz.f32 rs{i}, bs{i};" for i in range(n)]
        L += [f"mov.b64 r{j}, {{rs{2 * j}, rs{2 * j + 1}}};" for j in range(h)]
        L += [f"mul.rn.f32x2 y{j}, a{j}, r{j};" for j in range(h)]
        L += [f"mov.b64 {{${2 * j}, ${2 * j + 1}}}, y{j};" for j in range(h)]
        L += ["bra SILU_DONE_${:uid};", "SILU_SLOW_${:uid}:"]
        L += [f"div.full.f32 ${i}, ${n + i}, bs{i};" for i in range(n)]
        L += ["SILU_DONE_${:uid}:", "}"]
        return "\n".join(L)

    _SILU_PACK = 8
    _SILU_ASM = gl.constexpr(_silu_asm(_SILU_PACK))
    _SILU_CONSTRAINTS = gl.constexpr(",".join(["=f"] * _SILU_PACK + ["f"] * _SILU_PACK))

    @gluon.jit
    def _silu(acc):
        # acc / (1 + exp(-acc)) bitwise as `_front_conv` computes it:
        # - gl.exp is ex2.approx.f32(-acc * log2e) with a denormal-range
        #   fix-up; here ex2 flushes to zero below 2^-126, and whenever that
        #   result is denormal 1 + e rounds to 1 either way.
        # - div.full.f32 is a * rcp(b), with a and b scaled by 1/4 first when
        #   b > 2^126. Here b = 1 + e >= 1, and a group of 8 takes div.full
        #   itself only when one of its b exceeds 2^126 (acc < -87), so the
        #   common case skips the scaling's compare-and-multiply per element.
        return gl.inline_asm_elementwise(
            _SILU_ASM,
            _SILU_CONSTRAINTS,
            [acc],
            dtype=gl.float32,
            is_pure=True,
            pack=8,
        )

    @gluon.jit
    def _bf16_round(y):
        # y rounded to bf16 and back to fp32 (`.to(bf16).to(fp32)`), two
        # elements per convert: cvt.rn.bf16x2 puts its first source in the
        # high half
        return gl.inline_asm_elementwise(
            """{
            .reg .b32 h;
            cvt.rn.bf16x2.f32 h, $3, $2;
            shl.b32 $0, h, 16;
            and.b32 $1, h, 0xffff0000;
            }""",
            "=f,=f,f,f",
            [y],
            dtype=gl.float32,
            is_pure=True,
            pack=2,
        )

    @gluon.jit
    def _mul_x2(a, b):
        # a * b, two lanes per packed fp32x2 multiply (lane-wise mul.rn.f32;
        # never contracted into an FMA)
        return gl.inline_asm_elementwise(
            """{
            .reg .b64 x, y, z;
            mov.b64 x, {$2, $3};
            mov.b64 y, {$4, $5};
            mul.rn.f32x2 z, x, y;
            mov.b64 {$0, $1}, z;
            }""",
            "=f,=f,f,f,f,f",
            [a, b],
            dtype=gl.float32,
            is_pure=True,
            pack=2,
        )

    @gluon.jit
    def _add0_bf16(p):
        # 0 + p.to(fp32) in one mixed-precision add (as `zeros + p.to(fp32)`:
        # exact, with -0 becoming +0)
        return gl.inline_asm_elementwise(
            "add.rn.f32.bf16 $0, $1, 0f00000000;",
            "=f,h",
            [p],
            dtype=gl.float32,
            is_pure=True,
            pack=1,
        )

    @gluon.jit
    def _rows_conv16(x0, x1, x2, x3, w0, w1, w2, w3):
        # `_front_conv`: bf16 products rounded to bf16, added in fp32
        acc = _add0_bf16(x0 * w0)
        acc = acc + (x1 * w1).to(gl.float32)
        acc = acc + (x2 * w2).to(gl.float32)
        acc = acc + (x3 * w3).to(gl.float32)
        return _silu(acc)

    @gluon.jit
    def _rows_conv32(x0, x1, x2, x3, w0, w1, w2, w3):
        # fp32 products, accumulated in the base kernel's order (FFMA)
        acc = x0 * w0
        acc = x1 * w1 + acc
        acc = x2 * w2 + acc
        acc = x3 * w3 + acc
        return _silu(acc)

    @gluon.jit
    def _rows_out(
        y,
        tr,
        obase,
        ostride,
        s_start,
        seqlen,
        cmask,
        optr,
        rowmap_ptr,
        eps,
        IS_V: gl.constexpr,
        ROWMAP: gl.constexpr,
    ):
        # y: the fp32 SiLU output of rows tr (one per stream). Without ROWMAP
        # the destination is obase (stream rows' addresses) + i * ostride; with
        # it, optr + rowmap[row] * ostride.
        xmask = tr < seqlen
        if ROWMAP:
            orow = gl.load(rowmap_ptr + s_start + tr, mask=xmask, other=0).to(gl.int64)
            dst = optr + orow * ostride
        else:
            dst = obase
        if IS_V:
            gl.store(dst, y.to(gl.bfloat16), mask=xmask & cmask)
        else:
            # split-norm's l2norm (gdp_splitnorm.py), same DAG as the base
            # kernel. Rows past seqlen are not stored, so their sums need no
            # mask.
            xs = _bf16_round(y)
            square = _mul_x2(xs, xs)
            square_sum = gl.expand_dims(gl.sum(square, 1), 1)
            rsq = gl.inline_asm_elementwise(
                "rsqrt.approx.ftz.f32 $0, $1;",
                "=f,f",
                [square_sum + eps],
                dtype=gl.float32,
                is_pure=True,
                pack=1,
            )
            xs_b, rsq_b = gl.broadcast(xs, rsq)
            yn = _mul_x2(xs_b, rsq_b).to(gl.bfloat16)
            gl.store(dst, yn, mask=xmask & cmask)

    @gluon.jit
    def _rows_walk(
        main_smem,
        xm3,
        xm2,
        xm1,
        w0,
        w1,
        w2,
        w3,
        t_off,
        r2,
        s_start,
        seqlen,
        c0,
        c2,
        v_ptr,
        k_ptr,
        q_ptr,
        rowmap_ptr,
        eps,
        L: gl.constexpr,
        RB: gl.constexpr,
        S: gl.constexpr,
        IS_V: gl.constexpr,
        FP32CONV: gl.constexpr,
        NV: gl.constexpr,
        NK: gl.constexpr,
        NQ: gl.constexpr,
        ROWMAP: gl.constexpr,
    ):
        # destination: column block of v, k or q and its row stride
        if IS_V:
            optr = v_ptr + c0 + c2
            ostride: gl.constexpr = NV * 64
        else:
            is_k = c0 < NV * 64 + NK * 128
            optr = gl.where(is_k, k_ptr + (c0 - NV * 64), q_ptr + (c0 - NV * 64 - NK * 128)) + c2
            ostride = gl.where(is_k, NK * 128, NQ * 128)
        tr0 = t_off + r2 * RB
        obase = optr + (s_start + tr0).to(gl.int64) * ostride
        cmask = c2 < 128
        # each stream's rows in order, the last 3 rows kept in registers
        for i in gl.static_range(RB):
            xc = main_smem.slice(i * S, S, dim=0).load(L)
            if FP32CONV:
                xc = xc.to(gl.float32)
                y = _rows_conv32(xm3, xm2, xm1, xc, w0, w1, w2, w3)
            else:
                y = _rows_conv16(xm3, xm2, xm1, xc, w0, w1, w2, w3)
            _rows_out(
                y,
                tr0 + i,
                obase + i * ostride,
                ostride,
                s_start,
                seqlen,
                cmask,
                optr,
                rowmap_ptr,
                eps,
                IS_V,
                ROWMAP,
            )
            xm3 = xm2
            xm2 = xm1
            xm1 = xc

    @gluon.jit(
        do_not_specialize=["T", "nseq", "s_cidx", "s_a", "s_b"],
        do_not_specialize_on_alignment=[
            "a_ptr",
            "b_ptr",
            "cidx_ptr",
            "hinit_ptr",
            "qsl_ptr",
            "rowmap_ptr",
        ],
    )
    def _front_rows_kernel(
        x_ptr,
        s_x,
        w_ptr,
        cs_ptr,
        s_cs_seq,
        s_cs_dim,
        s_cs_tok,
        num_cache_lines,
        cidx_ptr,
        s_cidx,
        hinit_ptr,
        qsl_ptr,
        nseq,
        v_ptr,
        k_ptr,
        q_ptr,
        a_ptr,
        s_a,
        b_ptr,
        s_b,
        dtb_ptr,
        nea_ptr,
        g_ptr,
        beta_ptr,
        T,
        eps,
        rowmap_ptr,
        NV: gl.constexpr,
        NK: gl.constexpr,
        NQ: gl.constexpr,
        H: gl.constexpr,
        NBH: gl.constexpr,
        HP: gl.constexpr,
        NBP: gl.constexpr,
        BT: gl.constexpr,
        RB: gl.constexpr,
        L: gl.constexpr,
        LH: gl.constexpr,
        LG: gl.constexpr,
        GS: gl.constexpr,
        NULL_ID: gl.constexpr,
        FP32CONV: gl.constexpr,
        PDL: gl.constexpr,
        ROWMAP: gl.constexpr,
        MAX_SEQS: gl.constexpr,
    ):
        S: gl.constexpr = BT // RB
        if PDL:
            _gdc()
        pid = gl.program_id(0)
        cid = gl.program_id(1)
        if cid == 0:
            # gates of rows [pid * BT, pid * BT + BT), as the base kernel
            for gs in range(BT // GS):
                _front_gates(
                    a_ptr,
                    s_a,
                    b_ptr,
                    s_b,
                    dtb_ptr,
                    nea_ptr,
                    g_ptr,
                    beta_ptr,
                    T,
                    pid * BT + gs * GS,
                    rowmap_ptr,
                    H,
                    NBH,
                    HP,
                    NBP,
                    GS,
                    LG,
                    ROWMAP,
                )
        else:
            layout: gl.constexpr = gl.BlockedLayout([2], [32], [gl.num_warps()], [0])
            rows = gl.arange(0, MAX_SEQS, layout=layout)
            lo = gl.load(qsl_ptr + rows, mask=rows < nseq, other=0)
            hi = gl.load(qsl_ptr + rows + 1, mask=rows < nseq, other=0)
            counts = gl.cdiv(hi - lo, BT)
            end = gl.associative_scan(counts, 0, _add_chunks)
            start = end - counts
            hit = (start <= pid) & (pid < end)
            seq = gl.sum(gl.where(hit, rows + 1, 0), 0) - 1
            chunk = pid - gl.sum(gl.where(hit, start, 0), 0)
            if seq >= 0:
                coord = gl.load(cidx_ptr + seq * s_cidx).to(gl.int64)
                if coord != NULL_ID:
                    s_start = gl.load(qsl_ptr + seq)
                    seqlen = gl.load(qsl_ptr + seq + 1) - s_start
                    t_off = chunk * BT
                    c0 = (cid - 1) * 128
                    SH: gl.constexpr = gl.SwizzledSharedLayout(
                        vec=1, per_phase=1, max_phase=1, order=[1, 0]
                    )
                    # main row i * S + s = token t_off + s * RB + i; halo row
                    # j * S + s = token t_off + s * RB - 4 + j (j = 1..3 read)
                    main_smem = gl.allocate_shared_memory(gl.bfloat16, [RB * S, 128], SH)
                    halo_smem = gl.allocate_shared_memory(gl.bfloat16, [4 * S, 128], SH)
                    _rows_load(main_smem, x_ptr, s_x, s_start, t_off, seqlen, c0, 0, RB, RB, S, L, False)
                    _rows_load(halo_smem, x_ptr, s_x, s_start, t_off - 4, seqlen, c0, 1, 4, RB, S, L, True)
                    async_copy.commit_group()
                    cols = gl.arange(0, 128, layout=gl.SliceLayout(0, L))
                    c2 = gl.expand_dims(cols, 0)
                    r2 = gl.expand_dims(gl.arange(0, S, layout=gl.SliceLayout(1, L)), 1)
                    w0, w1, w2, w3 = _front_weights(w_ptr, c0, cols)
                    hinit = gl.load(hinit_ptr + seq).to(gl.int1)
                    cs_base = cs_ptr + coord * s_cs_seq + (c0 + c2).to(gl.int64) * s_cs_dim
                    # stream 0 of chunk 0: tokens -3 .. -1 = conv-state
                    # positions 0 .. 2 (zero without initial state)
                    first = (r2 == 0) & (chunk == 0)
                    fmask = first & hinit & (c2 < 128)
                    cs0 = gl.load(cs_base, mask=fmask, other=0.0)
                    cs1 = gl.load(cs_base + s_cs_tok, mask=fmask, other=0.0)
                    cs2 = gl.load(cs_base + 2 * s_cs_tok, mask=fmask, other=0.0)
                    if chunk == 0:
                        # the new window (positions 0 .. 2), as the base
                        # kernel builds and stores it
                        hr = gl.expand_dims(gl.arange(0, 4, layout=gl.SliceLayout(1, LH)), 1)
                        hc = gl.expand_dims(gl.arange(0, 128, layout=gl.SliceLayout(0, LH)), 0)
                        hbase = cs_ptr + coord * s_cs_seq + (c0 + hc).to(gl.int64) * s_cs_dim
                        src = hr - (3 - seqlen)
                        xmask = (src >= 0) & (src < seqlen) & (hc < 128)
                        newx = gl.load(
                            x_ptr + (s_start + src).to(gl.int64) * s_x + c0 + hc,
                            mask=xmask,
                            other=0.0,
                        )
                        omask = (
                            (coord < num_cache_lines)
                            & ((hr + seqlen) < 3)
                            & (hc < 128)
                            & hinit
                        )
                        old = gl.load(hbase + (hr + seqlen) * s_cs_tok, mask=omask, other=0.0)
                        neww = gl.where(omask, old, newx)
                        # every conv-state read of this CTA is done
                        gl.barrier()
                        gl.store(hbase + hr * s_cs_tok, neww, mask=(hr < 3) & (hc < 128))
                    # Each thread waits for its copies; the barrier makes the
                    # tiles visible to all warps.
                    async_copy.wait_group(0)
                    gl.barrier()
                    xm3 = gl.where(first, cs0, halo_smem.slice(S, S, dim=0).load(L))
                    xm2 = gl.where(first, cs1, halo_smem.slice(2 * S, S, dim=0).load(L))
                    xm1 = gl.where(first, cs2, halo_smem.slice(3 * S, S, dim=0).load(L))
                    if FP32CONV:
                        w0 = w0.to(gl.float32)
                        w1 = w1.to(gl.float32)
                        w2 = w2.to(gl.float32)
                        w3 = w3.to(gl.float32)
                        xm3 = xm3.to(gl.float32)
                        xm2 = xm2.to(gl.float32)
                        xm1 = xm1.to(gl.float32)
                    if c0 < NV * 64:
                        _rows_walk(
                            main_smem, xm3, xm2, xm1, w0, w1, w2, w3, t_off, r2,
                            s_start, seqlen, c0, c2, v_ptr, k_ptr, q_ptr, rowmap_ptr,
                            eps, L, RB, S, True, FP32CONV, NV, NK, NQ, ROWMAP,
                        )
                    else:
                        _rows_walk(
                            main_smem, xm3, xm2, xm1, w0, w1, w2, w3, t_off, r2,
                            s_start, seqlen, c0, c2, v_ptr, k_ptr, q_ptr, rowmap_ptr,
                            eps, L, RB, S, False, FP32CONV, NV, NK, NQ, ROWMAP,
                        )


def layouts(warps: int, bt: int):
    """(L, LH, LG, SUB): L = split-norm's row layout (8 bf16 per thread, 16 lanes
    along the 128-wide row, warps along the rows); LH the [4, 128] halo tile; LG
    the gates tile; SUB rows per compute step (two rows per thread)."""
    L = gl.BlockedLayout([1, 8], [2, 16], [warps, 1], [1, 0])
    if warps == 4:
        LH = gl.BlockedLayout([1, 4], [1, 32], [4, 1], [1, 0])
    else:
        LH = gl.BlockedLayout([1, 2], [1, 32], [4, 2], [1, 0])
    LG = gl.BlockedLayout([1, 4], [1, 32], [warps, 1], [1, 0])
    return L, LH, LG, 4 * warps


VARIANTS = ("base", "rows", "rows_fp32")


@functools.cache
def variant() -> str:
    """The kernel variant. Default "base" (the gather kernel);
    VLLM_NS_GDP_FRONT_ROWS=1 -> "rows" (row streams, bitwise the base
    kernel's outputs); VLLM_NS_GDP_FRONT_FP32CONV=1 -> "rows_fp32" (row
    streams with the conv's products in fp32: not bitwise, opt-in only)."""
    if os.environ.get("VLLM_NS_GDP_FRONT_FP32CONV", "0") == "1":
        v = "rows_fp32"
    elif os.environ.get("VLLM_NS_GDP_FRONT_ROWS", "0") == "1":
        v = "rows"
    else:
        v = "base"
    STATS["variant"] = v
    logger.info("GDP front-end fusion variant: %s", v)
    return v


# ---------------------------------------------------------------------------
# Host side.
# ---------------------------------------------------------------------------
STATS: dict = {}
_LOG_EVERY = 1 << 16
# Interleaved KV cache groups have distinct, step-local count tensors.
_TILES: deque[tuple[torch.Tensor, int, int]] = deque(maxlen=8)


def _count(kind: str) -> None:
    n = STATS[kind] = STATS.get(kind, 0) + 1
    if n % _LOG_EVERY == 0 or (n < _LOG_EVERY and n & (n - 1) == 0):
        logger.info("GDP front-end fusion counters: %s", dict(STATS))


def _tiles(nums8: torch.Tensor, bt: int) -> int:
    """Sum over rows of cdiv(len, bt), from the conv metadata's per-row 8-token
    chunk counts (CPU): cdiv(cdiv(len, 8), bt / 8) == cdiv(len, bt)."""
    for counts, tile_size, tiles in reversed(_TILES):
        if counts is nums8 and tile_size == bt:
            return tiles
    g = bt // 8
    tiles = int(((nums8 + (g - 1)) // g).sum())
    _TILES.append((nums8, bt, tiles))
    return tiles


def tile(spec: str | None = None, default: tuple[int, int] = (BT, WARPS)) -> tuple[int, int]:
    """(BT, WARPS) from `spec` or VLLM_NS_GDP_FRONT_TILE ("<BT>x<WARPS>"), else
    `default`. BT is a power of 2 from 16 to 256 and a multiple of SUB
    (4 * WARPS); WARPS is 4 or 8. The base kernel's x tile takes 2 * BT * 256
    bytes of shared memory, the row-stream kernel's (BT + 8 * WARPS) * 256."""
    if spec is None:
        spec = os.environ.get("VLLM_NS_GDP_FRONT_TILE", "")
    spec = spec.strip().lower()
    if not spec:
        return default
    bt_s, sep, warps_s = spec.partition("x")
    try:
        bt, warps = int(bt_s), int(warps_s)
    except ValueError:
        bt = warps = 0
    if not (
        sep
        and warps in (4, 8)
        and 16 <= bt <= 256
        and bt & (bt - 1) == 0
        and bt % (4 * warps) == 0
    ):
        raise ValueError(
            f"VLLM_NS_GDP_FRONT_TILE must be <BT>x<WARPS> with WARPS 4 or 8 and BT "
            f"a power of 2 in [16, 256], a multiple of 4 * WARPS; got {spec!r}"
        )
    return bt, warps


@functools.cache
def config():
    """Tile geometry, layouts and main tile load policy."""
    use_async_copy = current_platform.get_device_capability() in ((10, 0), (10, 3))
    bt, warps = tile(default=(BT, WARPS) if variant() == "base" else (ROWS_BT, ROWS_WARPS))
    # Every call takes this tile: the counters name it once.
    STATS["tile"] = f"{bt}x{warps}"
    logger.info("GDP front-end fusion tile: BT=%d, %d warps", bt, warps)
    return bt, warps, *layouts(warps, bt), use_async_copy


def front(
    x: torch.Tensor,
    w: torch.Tensor,
    conv_state: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    nums8: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    neg_exp_a: torch.Tensor,
    nv: int,
    nk: int,
    nq: int,
    num_householder: int,
    eps: float = 1e-6,
    pdl: bool = True,
    phase_rows: torch.Tensor | None = None,
    num_phase_rows: int = 0,
    kernel_variant: str | None = None,
):
    """(value [T, nv, 64], key [T, nk, 128], query [T, nq, 128], g [T, H],
    beta [T, num_householder, H]) as causal_conv1d_fn (SiLU, conv_state updated
    in place) -> split_heads_l2norm -> gdp_gates produce them, in one launch; or
    None (nothing launched, state untouched) when the operands do not qualify.

    With `phase_rows`, write each token directly to its row in the two-phase
    checkpoint layout. The padding between phases stays unwritten.

    `kernel_variant` (one of VARIANTS) overrides `variant()` for this call (A/B
    instruments). The row-stream variants need the asynchronous tile copy
    (sm_100 / sm_103) and a 16-element row stride; elsewhere the base kernel
    runs (counted as `rows_fallback`)."""
    T = x.size(0)
    D = nv * 64 + (nk + nq) * 128
    H = a.size(1) if a.dim() == 2 else -1
    nseq = query_start_loc.numel() - 1
    if not (
        T > 0
        and 1 <= nseq <= MAX_SEQS
        and x.dim() == 2
        and x.size(1) == D
        and x.stride(1) == 1
        and x.stride(0) % 8 == 0
        and x.data_ptr() % 16 == 0
        and x.dtype == torch.bfloat16
        and w.dtype == torch.bfloat16
        and tuple(w.shape) == (D, 4)
        and w.is_contiguous()
        and conv_state.dtype == torch.bfloat16
        and conv_state.dim() == 3
        and conv_state.size(1) == D
        and conv_state.size(2) >= 3
        and cache_indices.dtype == torch.int32
        and cache_indices.dim() == 1
        and cache_indices.numel() >= nseq
        and has_initial_state.dtype == torch.bool
        and has_initial_state.is_contiguous()
        and has_initial_state.numel() >= nseq
        and query_start_loc.dtype == torch.int32
        and query_start_loc.is_contiguous()
        and nums8.device.type == "cpu"
        and nums8.numel() == nseq
        and nv % 2 == 0
        # the gates as gdp_gates takes them
        and a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and a.size(0) == T
        and b.dim() == 2
        and b.size(0) == T
        and a.stride(1) == 1
        and b.stride(1) == 1
        and b.size(1) == num_householder * H
        and dt_bias.dtype == torch.float32
        and neg_exp_a.dtype == torch.float32
        and dt_bias.is_contiguous()
        and neg_exp_a.is_contiguous()
        and dt_bias.numel() == H
        and neg_exp_a.numel() == H
        and (
            phase_rows is None
            or (
                phase_rows.dtype == torch.int32
                and phase_rows.is_contiguous()
                and phase_rows.numel() == T
                and phase_rows.device == x.device
                and num_phase_rows >= T
            )
        )
    ):
        _count("declined")
        return None
    bt, warps, L, LH, LG, SUB, use_async_copy = config()
    tiles = _tiles(nums8, bt)
    if tiles < -(-T // bt):
        _count("declined_tiles")
        return None
    nbh = num_householder * H
    s_x, s_a, s_b = x.stride(0), a.stride(0), b.stride(0)
    s_seq, s_dim, s_tok = conv_state.stride()
    ncl = conv_state.size(0)

    rows = T if phase_rows is None else num_phase_rows
    kv = variant() if kernel_variant is None else kernel_variant
    if kv != "base" and not (use_async_copy and s_x % 16 == 0):
        _count("rows_fallback")
        kv = "base"

    def launch_rows():
        v = x.new_empty((rows, nv, 64))
        k = x.new_empty((rows, nk, 128))
        q = x.new_empty((rows, nq, 128))
        g = torch.empty((rows, H), dtype=torch.float32, device=x.device)
        beta = torch.empty(
            (rows, num_householder, H), dtype=torch.float32, device=x.device
        )
        _front_rows_kernel[(tiles, 1 + D // 128)](
            x,
            s_x,
            w,
            conv_state,
            s_seq,
            s_dim,
            s_tok,
            ncl,
            cache_indices,
            cache_indices.stride(0),
            has_initial_state,
            query_start_loc,
            nseq,
            v,
            k,
            q,
            a,
            s_a,
            b,
            s_b,
            dt_bias,
            neg_exp_a,
            g,
            beta,
            T,
            eps,
            query_start_loc if phase_rows is None else phase_rows,
            **rows_constexprs(
                kv, bt, warps, nv, nk, nq, H, nbh, pdl, phase_rows is not None
            ),
            num_warps=warps,
            enable_fp_fusion=True,
            enable_reflect_ftz=False,
            launch_pdl=pdl,
        )
        return v, k, q, g, beta

    def launch():
        v = x.new_empty((rows, nv, 64))
        k = x.new_empty((rows, nk, 128))
        q = x.new_empty((rows, nq, 128))
        g = torch.empty((rows, H), dtype=torch.float32, device=x.device)
        beta = torch.empty(
            (rows, num_householder, H), dtype=torch.float32, device=x.device
        )
        _front_kernel[(tiles, 1 + D // 128)](
            x,
            s_x,
            w,
            conv_state,
            s_seq,
            s_dim,
            s_tok,
            ncl,
            cache_indices,
            cache_indices.stride(0),
            has_initial_state,
            query_start_loc,
            nseq,
            v,
            k,
            q,
            a,
            s_a,
            b,
            s_b,
            dt_bias,
            neg_exp_a,
            g,
            beta,
            T,
            eps,
            # Any int32 pointer where there is no row map: never read.
            query_start_loc if phase_rows is None else phase_rows,
            NV=nv,
            NK=nk,
            NQ=nq,
            H=H,
            NBH=nbh,
            HP=1 << (H - 1).bit_length(),
            NBP=1 << (nbh - 1).bit_length(),
            BT=bt,
            SUB=SUB,
            L=L,
            LH=LH,
            LG=LG,
            GS=8,
            NULL_ID=NULL_BLOCK_ID,
            GATES=True,
            # Triton can prove cp.async alignment for strides divisible by 16.
            ASYNC_COPY=use_async_copy and s_x % 16 == 0,
            PDL=pdl,
            ROWMAP=phase_rows is not None,
            MAX_SEQS=MAX_SEQS,
            num_warps=warps,
            enable_fp_fusion=True,
            enable_reflect_ftz=False,
            launch_pdl=pdl,
        )
        return v, k, q, g, beta

    _count(
        ("calls" if phase_rows is None else "calls_phase_order")
        + ("" if kv == "base" else "_" + kv)
    )
    # A kernel that does not build here raises (Triton compiles it at its
    # first launch, before anything runs).
    return launch() if kv == "base" else launch_rows()


@functools.cache
def rows_constexprs(
    kv: str,
    bt: int,
    warps: int,
    nv: int,
    nk: int,
    nq: int,
    H: int,
    nbh: int,
    pdl: bool,
    rowmap: bool,
) -> dict:
    """The row-stream kernel's compile-time arguments for variant `kv`.

    Cached: the launcher then sees the same layout objects on every call, as the
    base kernel's (from `config()`); building them per call cost host time on
    every launch. Callers unpack the dict and never modify it."""
    L, LH, LG, _ = layouts(warps, bt)
    return dict(
        NV=nv,
        NK=nk,
        NQ=nq,
        H=H,
        NBH=nbh,
        HP=1 << (H - 1).bit_length(),
        NBP=1 << (nbh - 1).bit_length(),
        BT=bt,
        RB=bt // (2 * warps),
        L=L,
        LH=LH,
        LG=LG,
        GS=8,
        NULL_ID=NULL_BLOCK_ID,
        FP32CONV=kv == "rows_fp32",
        PDL=pdl,
        ROWMAP=rowmap,
        MAX_SEQS=MAX_SEQS,
    )


def compile_args(mode: str, bt: int, warps: int, rowmap: bool = False):
    """(kernel, constexprs) of a [T, 28160] engine call (40 heads, 3 Householder
    steps) in variant `mode`, for offline compile tests."""
    nv, nk, nq, H, nh = 120, 120, 40, 40, 3
    if mode == "base":
        L, LH, LG, SUB = layouts(warps, bt)
        return _front_kernel, dict(
            NV=nv,
            NK=nk,
            NQ=nq,
            H=H,
            NBH=nh * H,
            HP=1 << (H - 1).bit_length(),
            NBP=1 << (nh * H - 1).bit_length(),
            BT=bt,
            SUB=SUB,
            L=L,
            LH=LH,
            LG=LG,
            GS=8,
            NULL_ID=NULL_BLOCK_ID,
            GATES=True,
            ASYNC_COPY=True,
            PDL=True,
            ROWMAP=rowmap,
            MAX_SEQS=MAX_SEQS,
        )
    return _front_rows_kernel, dict(
        rows_constexprs(mode, bt, warps, nv, nk, nq, H, nh * H, True, rowmap)
    )


_PDL: list = [None]


def platform_pdl() -> bool:
    """The conv kernel's own launch_pdl (current_platform.is_arch_support_pdl())."""
    if _PDL[0] is None:
        _PDL[0] = bool(current_platform.is_arch_support_pdl())
    return _PDL[0]

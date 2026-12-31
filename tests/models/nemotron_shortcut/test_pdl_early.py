# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_NS_PDL_EARLY: the Nemotron Shortcut kernels launched with programmatic
dependent launch trigger their dependents right after their own
griddepcontrol.wait. That is scheduling only, so every kernel's output must be
byte-identical with and without it, eagerly and in a CUDA graph whose kernels
read each other's outputs; and the counters must show the early paths ran.

GPU only (Blackwell for the PDL kernels). The suites of the kernels themselves
(test_resid_quant.py, test_gdp_kernels.py -k cuda_recurrence,
sdsa/test_sdsa_backend.py -k nvfp4_native) also run with VLLM_NS_PDL_EARLY=1.
"""

import os

import pytest
import torch
import triton
import triton.language as tl

from vllm.models.nemotron_shortcut.nvidia import path_counters
from vllm.models.nemotron_shortcut.nvidia import resid_fast as rf
from vllm.models.nemotron_shortcut.nvidia import resid_quant as rq

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="needs a Blackwell GPU",
)


def _set_early(on: bool) -> None:
    os.environ["VLLM_NS_PDL_EARLY"] = "1" if on else "0"
    rf.pdl_early.cache_clear()


def _flat(out) -> list[torch.Tensor]:
    if isinstance(out, torch.Tensor):
        return [out]
    flat = []
    for o in out:
        flat += _flat(o)
    return flat


def _off_on(fn) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """fn()'s output tensors (cloned) without and with early triggers."""
    res = []
    try:
        for on in (False, True):
            _set_early(on)
            torch.cuda.synchronize()
            res.append([t.clone() for t in _flat(fn())])
            torch.cuda.synchronize()
    finally:
        _set_early(False)
    return res[0], res[1]


def _same(a: list[torch.Tensor], b: list[torch.Tensor]) -> bool:
    return len(a) == len(b) and all(
        x.shape == y.shape
        and torch.equal(
            x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)
        )
        for x, y in zip(a, b)
    )


@pytest.fixture
def counters(monkeypatch):
    monkeypatch.setattr(path_counters, "ENABLED", True)
    monkeypatch.setattr(path_counters, "STATS", {})
    return path_counters.STATS


def _counted(stats, name: str) -> int:
    return stats.get(f"pdl_early.{name}.eager", 0) + stats.get(
        f"pdl_early.{name}.capture", 0
    )


# ---------------------------------------------------------------- per kernel


@pytest.mark.parametrize("T", [1, 5, 6, 128])
def test_resid_early_is_bit_identical(T, counters):
    from tests.models.nemotron_shortcut import test_resid_quant as trq

    for kind in trq.KINDS:
        inp = trq._inputs(T, seed=T * 13 + len(kind))
        off, on = _off_on(
            lambda: [v for v in trq.run_fused(kind, inp).values() if v is not None]
        )
        assert _same(off, on), kind
    assert _counted(counters, "resid_q") >= len(trq.KINDS)


@pytest.mark.parametrize("T", [1, 5, 129, 1024])
@pytest.mark.parametrize("H", [1792, 7168])
def test_relu2_early_is_bit_identical(T, H, counters):
    g = torch.Generator(device="cuda").manual_seed(T + H)
    x = (torch.randn(T, H, generator=g, device="cuda") * 6).to(torch.bfloat16)
    gs = torch.tensor(448.0 * 6 / 200.0, device="cuda")
    off, on = _off_on(lambda: rq.relu2_quant(x, gs))
    assert _same(off, on)
    assert _counted(counters, "relu2_q2") == 1


@pytest.mark.parametrize("T", [1, 5, 6, 129])
@pytest.mark.parametrize("width", [640, 2560])
def test_gnorm_early_is_bit_identical(T, width, counters):
    g = torch.Generator(device="cuda").manual_seed(T + width)
    x = (torch.randn(T, width, generator=g, device="cuda") * 3).to(torch.bfloat16)
    z = (torch.randn(T, width, generator=g, device="cuda") * 2).to(torch.bfloat16)
    w = (1 + 0.2 * torch.randn(width, generator=g, device="cuda")).to(torch.bfloat16)
    gs = torch.tensor(448.0 * 6 / 12.0, device="cuda")
    off, on = _off_on(lambda: rq.gated_norm_quant(x, z, w, gs, 1e-5))
    assert _same(off, on)
    assert _counted(counters, "gnorm_q2") == 1


@pytest.mark.parametrize("width,batch,heads", [(5, 1, 10), (4, 1, 10), (4, 36, 10)])
def test_gdp_recur_early_is_bit_identical(width, batch, heads, counters):
    from vllm.models.nemotron_shortcut.nvidia import gdp_recur

    if not gdp_recur.supported(3, 128, 64):
        pytest.skip("CUDA recurrence unsupported here")
    torch.manual_seed(width * 100 + batch)
    dev, bf = "cuda", torch.bfloat16
    q = torch.randn(batch, width, heads, 128, device=dev, dtype=bf)
    k = torch.randn(batch, width, 3, heads, 128, device=dev, dtype=bf)
    v = torch.randn(batch, width, 3, heads, 64, device=dev, dtype=bf)
    a = torch.randn(batch, width, heads, device=dev, dtype=bf)
    b = torch.randn(batch, width, 3, heads, device=dev, dtype=bf)
    A_log = (torch.randn(heads, device=dev) * 0.5).float()
    dt_bias = (torch.randn(heads, device=dev) * 0.5).float()
    original = torch.randn(batch * (width + 1) + 1, heads, 64, 128, device=dev)
    read = torch.arange(1, batch + 1, device=dev, dtype=torch.int32)
    slots = torch.arange(
        batch + 1, batch * (width + 1) + 1, device=dev, dtype=torch.int32
    ).reshape(batch, width)

    def run():
        pool = original.clone()
        out = torch.zeros(batch, width, heads, 64, device=dev, dtype=bf)
        gdp_recur.gdp_recur_mtp_cuda(
            q, k, v, pool, read, A_log, a, dt_bias, b,
            output=out, ssm_state_indices=slots,
        )  # fmt: skip
        return out, pool

    off, on = _off_on(run)
    assert _same(off, on)
    assert _counted(counters, "gdp_recur") == 1


@pytest.mark.parametrize("heads,rows", [(8, 5), (8, 40), (32, 3)])
@torch.inference_mode()
def test_sdsa_decode_early_is_bit_identical(heads, rows, counters, monkeypatch):
    from vllm import _custom_ops as ops
    from vllm.models.nemotron_shortcut.nvidia.sdsa import backend, nvfp4_native
    from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import PAGE
    from vllm.utils.torch_utils import (
        nvfp4_kv_cache_full_dim,
        nvfp4_split_data_scale,
    )

    # The Triton decode's early trigger. The KF kernel (on by default) would take
    # the 32-head calls without lengths or LSE: see the test below.
    monkeypatch.setattr(nvfp4_native, "_KF", False)
    head = backend.SDSA_CORE_HEAD_SIZE
    q_scale, k_scale, v_scale = 0.03, 0.05, 0.02
    torch.manual_seed(rows)
    top_k, pages = 2048, 128
    cache = torch.zeros(
        pages, 2, PAGE, nvfp4_kv_cache_full_dim(head), dtype=torch.uint8, device="cuda"
    )
    key, value = torch.randn(2, pages * PAGE, 1, head, device="cuda").bfloat16()
    key_cache, value_cache = cache.transpose(1, 2).chunk(2, dim=-2)
    ops.reshape_and_cache_flash(
        key, value, key_cache, value_cache,
        torch.arange(pages * PAGE, device="cuda"), "nvfp4",
        torch.tensor(k_scale, device="cuda"), torch.tensor(v_scale, device="cuda"),
    )  # fmt: skip
    (keys, key_scales), (values, value_scales) = (
        nvfp4_split_data_scale(side) for side in cache.chunk(2, dim=1)
    )
    block_table = torch.randperm(pages, dtype=torch.int32, device="cuda").view(2, -1)
    requests = torch.randint(0, 2, (rows,), dtype=torch.int32, device="cuda")
    counts = torch.randint(1, top_k + 1, (rows,), dtype=torch.int32, device="cuda")
    positions = torch.rand(rows, pages // 2 * PAGE, device="cuda").argsort(1)
    positions = positions[:, :top_k].int()
    listed = torch.arange(top_k, device="cuda") < counts[:, None]
    lists = positions.masked_fill(~listed, -1)
    query = (torch.randn(rows, heads, head, device="cuda") * 2 / q_scale).to(
        torch.float8_e4m3fn
    )
    bmm1, bmm2 = head**-0.5 * q_scale * k_scale * 6, v_scale * 6
    scratch = (
        torch.empty(rows * top_k, dtype=torch.int32, device="cuda"),
        torch.empty(64 << 20, dtype=torch.uint8, device="cuda"),
    )

    def run():
        out = torch.zeros(rows, heads, head, dtype=torch.bfloat16, device="cuda")
        nvfp4_native.decode(
            query, (keys, values), (key_scales, value_scales), lists, requests,
            block_table, bmm1, bmm2, out, scratch,
        )  # fmt: skip
        return out

    off, on = _off_on(run)
    assert _same(off, on)
    assert _counted(counters, "sdsa_decode") == 1


@triton.jit
def _late_copy_kernel(src, dst, n, delay_ns, ROUNDS: tl.constexpr, BLOCK: tl.constexpr):
    """A programmatic dependent launch that lets its dependents launch at once,
    then writes `dst` only after sleeping: a dependent that read `dst` before
    this grid completed would see the old bytes."""
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    t = tl.zeros([BLOCK], tl.int32) + delay_ns
    for _ in tl.static_range(ROUNDS):
        t = tl.inline_asm_elementwise(
            "nanosleep.u32 $1; mov.b32 $0, $1;", "=r,r", [t],
            dtype=tl.int32, is_pure=False, pack=1,
        )  # fmt: skip
    m = offs < n
    x = tl.load(src + offs, mask=m)
    tl.store(dst + offs, x + (t * 0).to(x.dtype), mask=m)


@triton.jit
def _no_wait_copy_kernel(src, dst, n, BLOCK: tl.constexpr):
    """A programmatic dependent that reads without griddepcontrol.wait (the
    hazard under test; only for the sensitivity record)."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(dst + offs, tl.load(src + offs, mask=m), mask=m)


@pytest.mark.parametrize("rows", [24, 64])
@torch.inference_mode()
def test_kf_sdsa_decode_after_early_trigger(rows, counters, monkeypatch):
    """KF SDSA decode with early triggers before it. The KF kernel takes the
    32-head calls without lengths or LSE. Its attention kernel is a plain
    launch (it never waits on griddepcontrol), so it may start only after the
    kernel before it has completed, even when that kernel triggers its
    dependents at once; its combine is a programmatic dependent of the
    attention kernel and waits before it reads. Here the kernel before it
    triggers at once and writes the query late: the output must be byte-identical
    to the output for the query written in advance, with VLLM_NS_PDL_EARLY off
    and on, eagerly and in a CUDA graph, and every call must take the KF kernel."""
    from vllm import _custom_ops as ops
    from vllm.models.nemotron_shortcut.nvidia.sdsa import backend, kf_sdsa, nvfp4_native
    from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import PAGE
    from vllm.utils.torch_utils import (
        nvfp4_kv_cache_full_dim,
        nvfp4_split_data_scale,
    )

    if kf_sdsa._lib() is None:
        pytest.skip("no KF SDSA library")
    monkeypatch.setattr(nvfp4_native, "_KF", True)
    heads, head = 32, backend.SDSA_CORE_HEAD_SIZE
    q_scale, k_scale, v_scale = 0.03, 0.05, 0.02
    torch.manual_seed(rows)
    top_k, pages = 2048, 128
    cache = torch.zeros(
        pages, 2, PAGE, nvfp4_kv_cache_full_dim(head), dtype=torch.uint8, device="cuda"
    )
    key, value = torch.randn(2, pages * PAGE, 1, head, device="cuda").bfloat16()
    key_cache, value_cache = cache.transpose(1, 2).chunk(2, dim=-2)
    ops.reshape_and_cache_flash(
        key, value, key_cache, value_cache,
        torch.arange(pages * PAGE, device="cuda"), "nvfp4",
        torch.tensor(k_scale, device="cuda"), torch.tensor(v_scale, device="cuda"),
    )  # fmt: skip
    (keys, key_scales), (values, value_scales) = (
        nvfp4_split_data_scale(side) for side in cache.chunk(2, dim=1)
    )
    block_table = torch.randperm(pages, dtype=torch.int32, device="cuda").view(2, -1)
    requests = torch.randint(0, 2, (rows,), dtype=torch.int32, device="cuda")
    counts = torch.randint(1, top_k + 1, (rows,), dtype=torch.int32, device="cuda")
    positions = torch.rand(rows, pages // 2 * PAGE, device="cuda").argsort(1)
    positions = positions[:, :top_k].int()
    listed = torch.arange(top_k, device="cuda") < counts[:, None]
    lists = positions.masked_fill(~listed, -1)
    q_src = (torch.randn(rows, heads, head, device="cuda") * 2 / q_scale).to(
        torch.float8_e4m3fn
    )
    query = torch.empty_like(q_src)
    bmm1, bmm2 = head**-0.5 * q_scale * k_scale * 6, v_scale * 6
    scratch = (
        torch.empty(rows * top_k, dtype=torch.int32, device="cuda"),
        torch.empty(64 << 20, dtype=torch.uint8, device="cuda"),
    )
    n, block = query.numel(), 1024
    grid = (triton.cdiv(n, block),)

    def decode(q):
        out = torch.zeros(rows, heads, head, dtype=torch.bfloat16, device="cuda")
        nvfp4_native.decode(
            q, (keys, values), (key_scales, value_scales), lists, requests,
            block_table, bmm1, bmm2, out, scratch,
        )  # fmt: skip
        return out

    def run():
        query.view(torch.uint8).zero_()
        _late_copy_kernel[grid](
            q_src.view(torch.uint8), query.view(torch.uint8), n, 20000,
            ROUNDS=16, BLOCK=block, launch_pdl=True,
        )  # fmt: skip
        return decode(query)

    _set_early(False)
    expected = [decode(q_src).clone()]
    torch.cuda.synchronize()
    off, on = _off_on(run)
    assert _same(off, expected)
    assert _same(on, expected)
    try:
        for early in (False, True):
            _set_early(early)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                got = run()
            for _ in range(3):
                query.view(torch.uint8).fill_(0x38)  # 1.0, overwritten by the replay
                graph.replay()
                torch.cuda.synchronize()
                assert _same([got], expected), early
    finally:
        _set_early(False)
    kf = {k: v for k, v in counters.items() if k.startswith("sdsa_decode.kf")}
    assert kf.get("sdsa_decode.kf.eager", 0) == 3, counters
    assert kf.get("sdsa_decode.kf.capture", 0) == 2, counters
    assert not any(k.startswith("sdsa_decode.triton") for k in counters), counters
    # The record of the test's sensitivity: a programmatic dependent that reads
    # without waiting sees the late writer's old bytes.
    seen = torch.empty_like(query)
    query.view(torch.uint8).zero_()
    _late_copy_kernel[grid](
        q_src.view(torch.uint8), query.view(torch.uint8), n, 20000,
        ROUNDS=16, BLOCK=block, launch_pdl=True,
    )  # fmt: skip
    _no_wait_copy_kernel[grid](
        query.view(torch.uint8), seen.view(torch.uint8), n, BLOCK=block,
        launch_pdl=True,
    )  # fmt: skip
    torch.cuda.synchronize()
    stale = int((seen.view(torch.uint8) != q_src.view(torch.uint8)).sum())
    print(f"[pdl-kf] rows={rows}: a no-wait dependent saw {stale} of {n} bytes stale")


# ---------------------------------------------------------------- chain in a graph

CHAIN_H = 5120  # a multiple of 2560, so the gated norm reads [2T, 2560] (PDL)
CHAIN_KIND = (True, 2, rq.A_BF16_FP8, rf.B_FP8X3, 512)  # simple>scsdsa


def _chain_params(seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def rn(*shape, dtype=torch.float32, scale=1.0):
        return (torch.randn(*shape, generator=g, device="cuda") * scale).to(dtype)

    return dict(
        ret1=rn(3), gain1=rn(3), la=rn(3), lb=rn(3),
        na=(1.0 + 0.1 * rn(CHAIN_H)).to(torch.bfloat16),
        nb=(1.0 + 0.1 * rn(CHAIN_H)).to(torch.bfloat16),
        sb=[torch.tensor(v, device="cuda") for v in (0.02, 0.03, 0.05)],
        s8=torch.tensor(9.0 / 448.0, device="cuda"),
        gs=torch.tensor(448.0 * 6 / 200.0, device="cuda"),
        w=(1 + 0.2 * rn(2560)).to(torch.bfloat16),
    )  # fmt: skip


def _chain(x, u1, p, steps: int):
    """`steps` boundaries: each reads the previous one's streams and BF16
    output; between them the relu2 and gated-norm quants read that output."""
    store, nread, a_mode, b_mode, r0 = CHAIN_KIND
    outs = []
    T = x.shape[0]
    for _ in range(steps):
        o = rq.resid_fused_q(
            x, u1, p["ret1"], p["gain1"], None, None, None, None,
            p["la"], p["na"], p["lb"], p["nb"], *p["sb"], p["s8"], None,
            store, nread, a_mode, b_mode, 1e-5, 1e-5, 0.1, r0,
            rf.default_bpat(nread, b_mode),
        )  # fmt: skip
        streams, out_a = o[0], o[1]
        q, sf = rq.relu2_quant(out_a, p["gs"])
        gx = out_a.view(2 * T, 2560)
        gq, gsf = rq.gated_norm_quant(gx, gx, p["w"], p["gs"], 1e-5)
        outs += [o[2], o[5], o[6], o[7], q, sf, gq, gsf]
        x, u1 = streams, out_a
    return outs + [x]


@pytest.mark.parametrize("T", [5, 6])
def test_chain_graph_replay_equals_eager(T, counters):
    steps = 12
    p = _chain_params(T)
    x_in = torch.empty(T, 3 * CHAIN_H, device="cuda")
    u1_in = torch.empty(T, CHAIN_H, device="cuda", dtype=torch.bfloat16)

    def fill(seed):
        g = torch.Generator(device="cuda").manual_seed(seed)
        x_in.copy_(torch.randn(T, 3 * CHAIN_H, generator=g, device="cuda") * 4)
        u1_in.copy_(torch.randn(T, CHAIN_H, generator=g, device="cuda") * 2)

    seeds = list(range(100, 108))
    # The reference: eager, late triggers.
    _set_early(False)
    expected = []
    for s in seeds:
        fill(s)
        expected.append([t.clone() for t in _chain(x_in, u1_in, p, steps)])
    torch.cuda.synchronize()
    try:
        _set_early(True)
        _chain(x_in, u1_in, p, steps)  # compile the early variants
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = _chain(x_in, u1_in, p, steps)
        for rep in range(3):
            for s, exp in zip(seeds, expected):
                fill(s)
                graph.replay()
                torch.cuda.synchronize()
                assert _same(got, exp), (rep, s)
    finally:
        _set_early(False)
    for name in ("resid_q", "relu2_q2", "gnorm_q2"):
        assert counters.get(f"pdl_early.{name}.capture", 0) == steps, name

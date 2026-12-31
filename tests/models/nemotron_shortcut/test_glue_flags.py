# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in decode glue changes (vllm/models/nemotron_shortcut/nvidia/glue_flags.py).

* The boundary kernels' register cap (VLLM_NS_RESID_MAXNREG) must write the same
  bytes as the uncapped launch at every kind and row count, multi-wave grids
  included.
* The early SDSA query quant (VLLM_NS_SDSA_EARLY_Q_QUANT) runs the core's own
  static FP8 quant on the same strided query view: the compiled QuantFP8 must
  write the bytes of the reference Inductor kernel, wherever it sits.
* The FP8 LM head backend (VLLM_NS_LMHEAD_FP8_BACKEND) changes the GEMM's
  accumulation order only: each backend stays within FP8 GEMM tolerance of an
  FP32 reference of the same FP8 inputs.

CPU checks always; GPU checks on a GPU.
"""

import inspect

import pytest
import torch

from vllm.models.nemotron_shortcut.nvidia import glue_flags as glue
from vllm.models.nemotron_shortcut.nvidia import resid_fast as rf
from vllm.models.nemotron_shortcut.nvidia import resid_quant as rq

from . import test_resid_quant as trq

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

# ----------------------------------------------------------------------------- CPU


_FLAGS = (
    "VLLM_NS_SDSA_EARLY_Q_QUANT",
    "VLLM_NS_FC1_FP8_DP",
    "VLLM_NS_RESID_MAXNREG",
    "VLLM_NS_LMHEAD_FP8_BACKEND",
)


def test_flag_defaults(monkeypatch):
    # Unset variables: the FP8 routed read under DP is on; every other change
    # leaves its default path as it was. The compile key sees the same values.
    import importlib

    from vllm import envs

    for name in _FLAGS:
        monkeypatch.delenv(name, raising=False)
    try:
        importlib.reload(glue)
        assert glue.SDSA_EARLY_Q_QUANT is False
        assert glue.FC1_FP8_DP is True
        assert glue.LMHEAD_FP8_BACKEND is None
        assert glue.resid_maxnreg(10_000, torch.device("cpu")) is None
        assert envs.environment_variables["VLLM_NS_FC1_FP8_DP"]() is True
        assert envs.environment_variables["VLLM_NS_SDSA_EARLY_Q_QUANT"]() is False
        monkeypatch.setenv("VLLM_NS_FC1_FP8_DP", "0")
        importlib.reload(glue)
        assert glue.FC1_FP8_DP is False
        assert envs.environment_variables["VLLM_NS_FC1_FP8_DP"]() is False
    finally:
        monkeypatch.undo()
        importlib.reload(glue)


def test_flags_enter_the_compile_key():
    # Two of the flags change the traced graph: a cached compile of one arm
    # must never serve the other.
    from vllm import envs

    factors = envs.compile_factors()
    for name in _FLAGS:
        assert name in factors, name


def test_resid_maxnreg_only_past_one_wave(monkeypatch):
    dev = torch.device("cuda", 0)
    monkeypatch.setitem(glue._sm_count, 0, 152)
    monkeypatch.setattr(glue, "RESID_MAXNREG", 0)
    assert glue.resid_maxnreg(4096, dev) is None
    monkeypatch.setattr(glue, "RESID_MAXNREG", 80)
    assert glue.resid_maxnreg(304, dev) is None  # two CTAs per SM: one wave
    assert glue.resid_maxnreg(305, dev) == 80
    assert glue.resid_maxnreg(384, dev) == 80


def test_scaled_fp8_mm_takes_a_backend():
    from vllm.utils.flashinfer import flashinfer_scaled_fp8_mm

    sig = inspect.signature(flashinfer_scaled_fp8_mm)
    assert sig.parameters["backend"].default is None


# ----------------------------------------------------------------------------- GPU


def _with_cap(monkeypatch, cap):
    monkeypatch.setattr(glue, "RESID_MAXNREG", cap)


@cuda
@pytest.mark.parametrize("cap", [64, 72, 80, 96])
def test_resid_q_cap_bitwise(monkeypatch, cap):
    """Each boundary kind, capped vs uncapped, at row counts on both sides of
    one and two waves (the cap applies past two CTAs per SM)."""
    sms = glue.num_sms(torch.device("cuda"))
    ts = (6, 128, 2 * sms, 2 * sms + 1, 336, 432, 512, 4 * sms + 7)
    bad = {}
    for kind in trq.KINDS:
        for T in ts:
            inp = trq._inputs(T, seed=T * 7 + len(kind))
            _with_cap(monkeypatch, 0)
            ref = trq.run_fused(kind, inp)
            _with_cap(monkeypatch, cap)
            got = trq.run_fused(kind, inp)
            diff = trq.compare(ref, got)
            if diff:
                bad[f"{kind}@{T}"] = diff
    assert not bad, bad


@cuda
@pytest.mark.parametrize("cap", [64, 80])
def test_resid_smallt_cap_bitwise(monkeypatch, cap):
    """The small-T boundary kernel (GDP -> SDSA-shortcut FP8 reads, GDP -> MLP)."""
    sms = glue.num_sms(torch.device("cuda"))
    bad = {}
    for T in (2 * sms + 1, 336, 432):
        inp = trq._inputs(T, seed=T + 3)
        for b_mode, r0 in ((rf.B_FP8X3, rf.R0_FP8), (rf.B_BF16, rf.R0_DEFAULT)):
            sb = inp["sb"] if b_mode == rf.B_FP8X3 else (None, None, None)
            args = (
                inp["x"], inp["u1"], inp["ret1"], inp["gain1"], None, None, None,
                True, inp["la"], inp["na"], 1e-5, inp["lb"], inp["nb"], 1e-5,
                *sb, 2, b_mode, r0,
            )  # fmt: skip
            _with_cap(monkeypatch, 0)
            ref = rf.resid_fused(*args)  # type: ignore[call-arg]
            _with_cap(monkeypatch, cap)
            got = rf.resid_fused(*args)  # type: ignore[call-arg]
            for i, (a, b) in enumerate(zip(ref, got)):
                ok, n = trq._bytes_equal(a, b)
                if not ok:
                    bad[f"{b_mode}@{T}[{i}]"] = n
    assert not bad, bad


@cuda
@pytest.mark.parametrize("T", [1, 128, 336])
def test_early_query_quant_bytes(T):
    """The SDSA core's static FP8 query quant on the q view of a fused qkv
    output, compiled: the bytes of the Inductor reference kernel."""
    from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        GroupShape,
    )

    heads, d = 32, 256
    g = torch.Generator(device="cuda").manual_seed(T)
    qkv = (torch.randn(T, heads * d + 2 * d, generator=g, device="cuda") * 3).to(
        torch.bfloat16
    )
    q = qkv.split([heads * d, d, d], dim=-1)[0]
    scale = torch.tensor(0.0123, device="cuda")
    from vllm.config import VllmConfig, set_current_vllm_config

    with set_current_vllm_config(VllmConfig()):
        quant = QuantFP8(static=True, group_shape=GroupShape.PER_TENSOR)
    # The served config compiles with custom_ops "none": the native path.
    got = torch.compile(lambda x, s: quant.forward_native(x, s)[0], dynamic=False)(
        q, scale
    )
    ref = trq.ref_q8(q.contiguous(), scale)
    ok, n = trq._bytes_equal(ref, got.contiguous())
    assert ok, n


@cuda
@pytest.mark.parametrize("T", [1, 4, 108, 128, 336, 432, 2064, 5120])
@pytest.mark.parametrize("quant", ["compiled_native", "eager_native", "cuda"])
def test_fc1_fp8_dp_read_bytes(T, quant):
    """VLLM_NS_FC1_FP8_DP: under data parallelism the latent fc1 takes the
    boundary kernel's FP8 routed read instead of quantizing the bf16 read with
    its own static FP8 input quant (QuantFP8, PER_TENSOR, the fc1's input
    scale). The GEMM then sees the same bytes only if both quants write them:
    checked for each way that QuantFP8 dispatches inside the MoE op (the served
    config's custom_ops "none" compiles forward_native; eager; the CUDA op)."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        GroupShape,
    )
    from vllm.platforms import current_platform

    # The boundary into a shortcut layer whose MoE takes the FP8 routed read:
    # `a` is the bf16 routed read, `a8` its FP8 copy at the fc1's input scale.
    inp = trq._inputs(T, seed=T * 11 + 5)
    got = trq.run_fused("moe_end>scgdp", inp)
    a, a8, scale = got["a"], got["a8"], inp["s8"]
    with set_current_vllm_config(VllmConfig()):
        q = QuantFP8(static=True, group_shape=GroupShape.PER_TENSOR)
    if quant == "compiled_native":
        # As CustomOp.maybe_compile compiles it (dynamic shapes).
        fn = torch.compile(
            q.forward_native, dynamic=True, backend=current_platform.simple_compile_backend
        )
        ref = fn(a, scale)[0]
    elif quant == "eager_native":
        ref = q.forward_native(a, scale)[0]
    else:
        ref = q.forward_cuda(a, scale)[0]
    ok, n = trq._bytes_equal(ref[:T], a8)
    assert ok, f"{n} of {a8.numel()} FP8 bytes differ"


@cuda
@pytest.mark.parametrize("backend", ["cublas", "cutlass", "cudnn", "auto"])
@pytest.mark.parametrize("M", [112, 192, 336])
def test_lm_head_fp8_backends_close(backend, M):
    """FP8 LM-head shapes (N cut to 32k for the test): every backend within FP8
    GEMM tolerance of an FP32 product of the same FP8 operands."""
    from vllm.utils.flashinfer import flashinfer_scaled_fp8_mm, has_flashinfer

    if not has_flashinfer():
        pytest.skip("needs FlashInfer")
    K, N = 5632, 32768
    g = torch.Generator(device="cuda").manual_seed(M)
    a = (torch.randn(M, K, generator=g, device="cuda")).to(torch.float8_e4m3fn)
    b = (torch.randn(N, K, generator=g, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    sa = torch.tensor(0.02, device="cuda")
    sb = torch.tensor(0.01, device="cuda")
    try:
        out = flashinfer_scaled_fp8_mm(
            a, b.t(), sa, sb, torch.bfloat16, backend=backend
        )
    except Exception as e:  # a backend this build lacks
        pytest.skip(f"{backend}: {e}")
    ref = (a.float() @ b.float().t()) * (sa * sb)
    err = (out.float() - ref).abs().max() / ref.abs().max()
    assert err < 1e-2, float(err)


def test_kinds_cover_the_engine_modes():
    # The capped launches above must cover the modes the engine uses under the
    # flags: the MoE-end read with the FP8 routed read (A_BF16_FP8 + B_NVFP4).
    modes = {(v[3], v[4]) for v in trq.KINDS.values()}
    assert (rq.A_BF16_FP8, rq.B_NVFP4) in modes

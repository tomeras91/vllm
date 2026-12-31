# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The opt-in Kernel Factory routed-MoE path (moe/kf_moe.py): which calls it
takes, its kernel paths and workspace (CPU); its outputs against FlashInfer's
CuTe-DSL fused MoE (the engine's kernel), with padding rows and skewed routing,
in a CUDA graph and run to run (GPU with the built library, SM 10.3)."""

import json
import os

import pytest
import torch

from vllm.models.nemotron_shortcut.nvidia.moe import kf_moe

E, H, I, TOPK, NUM_EXPERTS = kf_moe.E, kf_moe.H, kf_moe.I, kf_moe.TOPK, kf_moe.NUM_EXPERTS
E4M3 = torch.float8_e4m3fn
KF_DIR = os.path.join(os.path.dirname(kf_moe.__file__), "kf")


def _fresh_state(monkeypatch):
    monkeypatch.setattr(kf_moe, "_state", {"lib": None, "lib_error": None, "path": None, "ws": {}, "sf": {}})


@pytest.mark.parametrize(
    "m,path",
    [(0, None), (1, "fused"), (128, "fused"), (129, "dec"), (2560, "dec"), (2561, "big"), (200_000, "big"),
     (200_001, None)],
)
def test_path_rule(m, path):
    assert kf_moe.path_of(m) == path


def test_workspace_sizes_are_the_candidates():
    # main.py's _workspace(m): tiles = ceil(10 M / 128) + 128 row tiles of 128 rows; partials per 2048 slots.
    s = kf_moe.workspace_sizes(1792)
    tiles = (1792 * 10 + 127) // 128 + 128
    assert s["row_tok"] == s["row_w"] == tiles * 128 and s["done"] == tiles and s["tile_info"] == 2 * tiles
    assert s["xp"] == tiles * 128 * 768 and s["aq"] == tiles * 128 * 3584
    assert s["xp_sf"] == tiles * 24 * 512 and s["aq_sf"] == tiles * 112 * 512
    assert s["partials"] == ((1792 * 10 + 2047) // 2048) * 128


def test_missing_library_declines_once(monkeypatch, tmp_path):
    _fresh_state(monkeypatch)
    monkeypatch.setenv("VLLM_NS_KF_MOE_LIB", str(tmp_path / "missing.so"))
    assert kf_moe._lib() is None
    assert kf_moe._state["lib_error"]
    assert kf_moe._lib() is None  # no retry, no second warning


def _cheap_args(m=4, w1=None, w2=None, **over):
    """Arguments of decline() without real weights (expanded, stride 0: they never reach the kernel)."""
    u8 = torch.empty(1, dtype=torch.uint8)
    args = dict(
        x=torch.zeros(m, H // 2, dtype=torch.uint8), x_sf=torch.empty(m, H // 16, dtype=E4M3),
        topk_ids=torch.zeros(m, TOPK, dtype=torch.int32), topk_weights=torch.zeros(m, TOPK),
        w1=u8.expand(E, I, H // 2) if w1 is None else w1, w1_sf=None, w1_alpha=torch.ones(E),
        fc2_input_scale=torch.ones(E), w2=u8.expand(E, H, I // 2) if w2 is None else w2, w2_sf=None,
        w2_alpha=torch.ones(E), clamp=torch.ones(1), local_expert_offset=0, num_experts=NUM_EXPERTS, top_k=TOPK,
        out=torch.zeros(m, H, dtype=torch.bfloat16),
    )
    args.update(over)
    return args


def test_decline_reasons_cpu():
    assert kf_moe.decline(**_cheap_args(m=0)) == "empty"
    assert kf_moe.decline(**_cheap_args()) == "device"  # CPU tensors never reach the kernel


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA tensors")
def test_decline_reasons_cuda():
    d = "cuda"
    u8 = torch.empty(1, dtype=torch.uint8, device=d)

    def args(**over):
        a = _cheap_args(w1=u8.expand(E, I, H // 2), w2=u8.expand(E, H, I // 2))
        a = {k: (v.to(d) if isinstance(v, torch.Tensor) and k not in ("w1", "w2") else v) for k, v in a.items()}
        a.update(over)
        return a

    assert kf_moe.decline(**args(num_experts=256)) == "experts"
    # The tensor-parallel shard: all 512 experts, intermediate 1792.
    assert kf_moe.decline(**args(w1=u8.expand(512, 1792, H // 2), w2=u8.expand(512, H, 896))) == "shard"
    assert kf_moe.decline(**args()) == "w_layout"  # stride-0 weights


@pytest.fixture
def counters(monkeypatch):
    from vllm.models.nemotron_shortcut.nvidia import path_counters

    monkeypatch.setattr(path_counters, "ENABLED", True)
    monkeypatch.setattr(path_counters, "STATS", {})
    return path_counters.STATS


# --------------------------------------------------------------------------------------------------------------------
# GPU: against FlashInfer's CuTe-DSL fused MoE, the engine's kernel.
# --------------------------------------------------------------------------------------------------------------------

# KF against FlashInfer, two kernels each within KF's tolerance (atol = rtol = 1e-2 on >= 99 % of the elements) of
# the problem's oracle: on the problem's 39 rows the closest agreement between them was 99.92 % of the elements
# within 1e-2 + 1e-2 |ref|.
KF_VS_FI_MATCHED = 0.995
KF_VS_FI_REL_L2 = 2e-2


def _gpu_ok() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        return False
    return kf_moe._lib() is not None


gpu = pytest.mark.skipif(not _gpu_ok(), reason="needs an SM 10.3 GPU and the built KF MoE library")


def _quant_nvfp4(v, gs):
    """NVFP4 quantization (the problem's oracle): per 16 values sf = E4M3(amax gs / 6), codes = E2M1(v gs / sf)."""
    k = v.shape[-1]
    b = v.reshape(*v.shape[:-1], k // 16, 16)
    sf = (b.abs().amax(-1) * (gs / 6.0)).clamp(-448.0, 448.0).to(E4M3)
    sff = sf.float()
    scale = torch.where(sff > 0, gs / torch.where(sff > 0, sff, 1.0), torch.zeros_like(sff))
    q = b * scale[..., None]
    a = q.abs()
    code = torch.zeros_like(a, dtype=torch.uint8)
    for bound, even in ((0.25, True), (0.75, False), (1.25, True), (1.75, False), (2.5, True), (3.5, False),
                        (5.0, True)):
        code += (a > bound) if even else (a >= bound)
    code = (code | ((q < 0).to(torch.uint8) << 3)).reshape(*v.shape[:-1], k)
    return code[..., 0::2] | (code[..., 1::2] << 4), sf


def _swizzle(sf):
    """Row-major [E, rows, k16] block scales -> the 128x4 swizzle the engine stores."""
    e, rows, k16 = sf.shape
    t = sf.reshape(e, rows // 128, 4, 32, k16 // 4, 4)
    return t.permute(0, 1, 4, 3, 2, 5).contiguous().reshape(e, rows, k16)


def _quantized(shape, std, gen):
    v = torch.randn(shape, generator=gen, device="cuda") * std
    gs = 448.0 * 6.0 / v.abs().amax().clamp(min=1e-12)
    packed, sf = _quant_nvfp4(v, gs)
    return packed, sf, gs


@pytest.fixture(scope="module")
def layer():
    """One EP rank's layer: NVFP4 weights quantized from Gaussians, swizzled scales and the engine's MMA views."""
    if not _gpu_ok():
        pytest.skip("needs an SM 10.3 GPU and the built KF MoE library")
    from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout

    gen = torch.Generator(device="cuda").manual_seed(7)
    w1 = torch.empty(E, I, H // 2, dtype=torch.uint8, device="cuda")
    w2 = torch.empty(E, H, I // 2, dtype=torch.uint8, device="cuda")
    s1 = torch.empty(E, I, H // 16, dtype=E4M3, device="cuda")
    s2 = torch.empty(E, H, I // 16, dtype=E4M3, device="cuda")
    g1 = torch.empty(E, device="cuda")
    g2 = torch.empty(E, device="cuda")
    for e in range(E):
        w1[e], s1[e], g1[e] = _quantized((I, H), 0.02, gen)
        w2[e], s2[e], g2[e] = _quantized((H, I), 0.02, gen)
    s1, s2 = _swizzle(s1), _swizzle(s2)
    x_gs = 448.0 * 6.0 / 4.5  # Gaussian x of std 1: amax ~ 4.5
    a_gs = torch.full((E,), 448.0 * 6.0 / 30.0, device="cuda")  # FC2 input amax ~ 30 (clamp 16, ReLU^2, weights)
    return {
        "w1": w1, "w2": w2, "w1_sf": s1, "w2_sf": s2,
        "w1_mma": convert_sf_to_mma_layout(s1.view(E * I, H // 16), m=I, k=H, num_groups=E, sf_vec_size=16),
        "w2_mma": convert_sf_to_mma_layout(s2.view(E * H, I // 16), m=H, k=I, num_groups=E, sf_vec_size=16),
        "w1_alpha": (1.0 / (x_gs * g1)).float(), "w2_alpha": (1.0 / (a_gs * g2)).float(), "fc2_gs": a_gs,
        "clamp": torch.full((1,), 16.0, device="cuda"), "x_gs": x_gs,
    }


def _tokens(layer, m, seed, rank=1, pad=0, same10=False):
    """M tokens: x quantized from Gaussians, uniform-random top-10 of 512 (or every token on the rank's first 10
    experts), the last `pad` rows padding (ids -1, weight 0), as the engine's routing-simulation mask marks them."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    v = torch.randn(m, H, generator=gen, device="cuda")
    x, x_sf = _quant_nvfp4(v, layer["x_gs"])
    ids = torch.rand(m, NUM_EXPERTS, generator=gen, device="cuda").topk(TOPK, dim=-1).indices.to(torch.int32)
    if same10:
        ids = (rank * E + torch.arange(TOPK, device="cuda", dtype=torch.int32)).expand(m, TOPK).contiguous()
    w = torch.rand(m, TOPK, generator=gen, device="cuda")
    w = (w / w.sum(-1, keepdim=True)).float()
    if pad:
        ids[m - pad:] = -1
        w[m - pad:] = 0.0
    return {"x": x, "x_sf": x_sf, "ids": ids.contiguous(), "w": w.contiguous(), "off": rank * E}


def _flashinfer(layer, t):
    from flashinfer import cute_dsl_fused_moe
    from flashinfer.fused_moe.core import ActivationType

    m = t["x"].shape[0]
    out = torch.empty(m, H, dtype=torch.bfloat16, device="cuda")
    cute_dsl_fused_moe(
        x=t["x"], x_sf=t["x_sf"].unsqueeze(-1), token_selected_experts=t["ids"], token_final_scales=t["w"],
        w1_weight=layer["w1"], w1_weight_sf=layer["w1_mma"], w1_alpha=layer["w1_alpha"],
        fc2_input_scale=layer["fc2_gs"], w2_weight=layer["w2"], w2_weight_sf=layer["w2_mma"],
        w2_alpha=layer["w2_alpha"], num_experts=NUM_EXPERTS, top_k=TOPK, num_local_experts=E,
        local_expert_offset=t["off"], moe_output=out, activation_type=int(ActivationType.ClampedRelu2),
        clamped_relu2_limit=layer["clamp"], routing_weights_before_fc2=True,
    )
    return out


def _kf(layer, t, out=None):
    m = t["x"].shape[0]
    out = torch.full((m, H), float("nan"), dtype=torch.bfloat16, device="cuda") if out is None else out
    why = kf_moe.try_run(
        t["x"], t["x_sf"], t["ids"], t["w"], layer["w1"], layer["w1_mma"], layer["w1_alpha"], layer["fc2_gs"],
        layer["w2"], layer["w2_mma"], layer["w2_alpha"], layer["clamp"], t["off"], NUM_EXPERTS, TOPK, out,
    )
    assert why is None, why
    return out


def _close(got, ref, atol=1e-2, rtol=1e-2):
    """KF's default tolerance: |got - ref| <= atol + rtol |ref| on >= 99 % of the elements, no NaN / Inf; also the
    relative L2 error."""
    g, r = got.float(), ref.float()
    err = (g - r).abs()
    matched = float((err <= atol + rtol * r.abs()).float().mean())
    rel_l2 = float(err.norm() / r.norm().clamp(min=1e-12))
    return {"finite": bool(torch.isfinite(g).all()), "matched": matched, "rel_l2": rel_l2,
            "max_abs": float(err.max())}


@gpu
def test_launch_facts_match_the_export():
    """The launcher's launch facts are the export's (needs the KF sources beside the wrapper, kf/v29k1/)."""
    import ctypes

    if not os.path.exists(os.path.join(KF_DIR, "v29k1", "launch.json")):
        pytest.skip("no KF export beside the wrapper")
    arr = (ctypes.c_int * 10)()
    kf_moe._lib().kf_moe_launch_facts(arr)
    meta = json.load(open(os.path.join(KF_DIR, "v29k1", "launch.json")))["kernels"]
    want = [meta["count"]["block"][0], meta["count"]["dynamic_smem_bytes"], meta["scatter"]["block"][0],
            meta["scatter"]["dynamic_smem_bytes"], meta["gather"]["block"][0], meta["gather"]["dynamic_smem_bytes"],
            meta["fc1_dec"]["block"][0], meta["fc1_dec"]["dynamic_smem_bytes"], meta["fused"]["block"][0],
            meta["fused"]["dynamic_smem_bytes"]]
    assert list(arr) == want
    for k in ("fc2_dec", "fc1_big", "fc2_big"):
        assert meta[k]["dynamic_smem_bytes"] == meta["fc1_dec"]["dynamic_smem_bytes"]
    assert not meta["count"]["use_pdl"] and all(meta[k]["use_pdl"] for k in meta if k != "count")
    sizes = (ctypes.c_int64 * 11)()
    for m in (1, 333, 1792, 20480):
        kf_moe._lib().kf_moe_workspace_sizes(m, sizes)
        assert list(sizes) == list(kf_moe.workspace_sizes(m).values())


@gpu
def test_swizzled_scales_are_the_engine_buffers(layer):
    got = kf_moe.swizzled_scales(layer["w1_mma"], I, H)
    assert got is not None and got.data_ptr() == layer["w1_sf"].data_ptr()
    assert torch.equal(got, layer["w1_sf"].view(torch.uint8))
    # Not an MMA view of these shapes.
    assert kf_moe.swizzled_scales(layer["w1_sf"], I, H) is None


@gpu
@pytest.mark.parametrize(
    "m,pad,same10",
    [(1, 0, False), (4, 0, False), (16, 12, False), (128, 0, False), (129, 3, False), (512, 26, False),
     (1792, 52, False), (1792, 0, True), (2560, 0, False), (2561, 0, False), (10240, 640, False),
     (20480, 0, False)],
)
def test_matches_flashinfer(layer, m, pad, same10):
    kf_moe.prepare(torch.device("cuda"), 20480)
    t = _tokens(layer, m, seed=m + pad, pad=pad, same10=same10)
    ref = _flashinfer(layer, t)
    got = _kf(layer, t)
    c = _close(got, ref)
    assert c["finite"] and c["matched"] >= KF_VS_FI_MATCHED and c["rel_l2"] <= KF_VS_FI_REL_L2, c
    if pad:  # padding rows route to no expert: exactly zero
        assert torch.equal(got[m - pad:], torch.zeros_like(got[m - pad:]))


@gpu
def test_tokens_without_local_experts_are_zero(layer):
    kf_moe.prepare(torch.device("cuda"), 20480)
    t = _tokens(layer, 64, seed=3, rank=1, same10=True)
    t["off"] = 0  # the experts live on rank 1; this rank holds none of them
    got = _kf(layer, t)
    assert torch.equal(got, torch.zeros_like(got))


@gpu
@pytest.mark.parametrize("m", [64, 512, 4096])
def test_cuda_graph_replay(layer, m):
    """A captured call replays on new inputs written into the captured buffers."""
    kf_moe.prepare(torch.device("cuda"), 20480)
    t = _tokens(layer, m, seed=11)
    out = torch.empty(m, H, dtype=torch.bfloat16, device="cuda")
    _kf(layer, t, out)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _kf(layer, t, out)
    t2 = _tokens(layer, m, seed=12, pad=m // 8)
    for k in ("x", "x_sf", "ids", "w"):
        t[k].copy_(t2[k])
    out.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()
    c = _close(out, _flashinfer(layer, t2))
    assert c["finite"] and c["matched"] >= KF_VS_FI_MATCHED and c["rel_l2"] <= KF_VS_FI_REL_L2, c


@gpu
@pytest.mark.parametrize("m", [96, 1792, 10240])
def test_run_to_run(layer, m):
    """Repeated calls differ only by the BF16 atomic combine's order: no NaN, no block of wrong values."""
    kf_moe.prepare(torch.device("cuda"), 20480)
    t = _tokens(layer, m, seed=5)
    first = _kf(layer, t).clone()
    for _ in range(30):
        c = _close(_kf(layer, t), first, atol=0.05, rtol=0.0)
        assert c["finite"] and c["matched"] == 1.0 and c["rel_l2"] <= 5e-3, c


@gpu
def test_engine_hook_counts_paths(layer, counters, monkeypatch):
    """apply's hook: KF takes the EP shard and counts its path; with the flag off every call is FlashInfer's."""
    from vllm.models.nemotron_shortcut.nvidia.moe import flashinfer as fi

    kf_moe.prepare(torch.device("cuda"), 20480)

    class _Experts:
        w1_scale, w2_scale = layer["w1_mma"], layer["w2_mma"]
        g1_alphas, g2_alphas, a2_gscale = layer["w1_alpha"], layer["w2_alpha"], layer["fc2_gs"]
        clamp_limit, global_num_experts, topk = layer["clamp"], NUM_EXPERTS, TOPK
        local_expert_offset = E

    t = _tokens(layer, 512, seed=9)
    out = torch.empty(512, H, dtype=torch.bfloat16, device="cuda")
    monkeypatch.setattr(fi, "_KF_MOE", True)
    assert fi.NemotronShortcutCuteDslNvFp4Experts._kf_apply(
        _Experts(), out, t["x"], t["x_sf"], layer["w1"], layer["w2"], t["w"], t["ids"])
    assert counters == {"moe_nvfp4.kf.dec.eager": 1}
    monkeypatch.setattr(fi, "_KF_MOE", False)
    assert not fi.NemotronShortcutCuteDslNvFp4Experts._kf_apply(
        _Experts(), out, t["x"], t["x_sf"], layer["w1"], layer["w2"], t["w"], t["ids"])
    assert counters["moe_nvfp4.flashinfer.off.eager"] == 1

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The KF SDSA decode kernel against the Triton path when the cache memory that no live position owns holds arbitrary
bytes, as the engine's does: the null page 0 that dead (-1) top-k slots map to, pages no live position references,
and the tails of partly used pages (bytes of tokens past a request's length, V block scales sharing a 4-token swizzle
group with live ones included). Filled with random finite bytes, zeros, or 0xFF (NaN E4M3 block scales).

Rows are built as the engine's speculative-verify rows are: positions 0..L-1 (L growing by one per row), then -1;
also with the dead slots scattered among the live ones, rows with no live slot (CUDA-graph padding), and single-row
calls (the MTP draft's). With VLLM_NS_KF_SDSA_LIB_BASE naming another build of the kernel (e.g. the previous
candidate), its outputs must equal the default library's bit for bit when unused memory is finite.

GPU (SM 10.3) with the built library (kf/build.sh)."""

import ctypes
import os

import pytest
import torch

from vllm.models.nemotron_shortcut.nvidia.sdsa import kf_sdsa, nvfp4_native
from vllm.utils.torch_utils import nvfp4_kv_cache_full_dim, nvfp4_split_data_scale

PAGE, HEAD, HEADS, TOP_K = 64, 256, 32, 2048
SIDE, SCALE_OFF = kf_sdsa.SIDE, PAGE * 128
E4M3 = torch.float8_e4m3fn

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (10, 3)
    or not os.path.exists(kf_sdsa.lib_path()),
    reason="the KF SDSA kernel is built for SM 10.3 (kf/build.sh)",
)


def _views(pages: int):
    raw = torch.zeros(pages, 1, PAGE, 2 * nvfp4_kv_cache_full_dim(HEAD), dtype=torch.uint8, device="cuda")
    cache = raw.view(pages, 2, PAGE, -1)
    (k, ks), (v, vs) = (nvfp4_split_data_scale(side) for side in cache.chunk(2, dim=1))
    return raw, (k, v), (ks, vs)


def live_bytes(pages: int, positions, requests, table) -> torch.Tensor:
    """[pages, 2, SIDE] bool: the bytes a live position owns. Per token and side its 128 packed bytes; its 16 K block
    scales (linear); its 16 V block scales, swizzled in 4 x 4 (token, group) tiles: byte
    (t // 4 * 4 + g // 4) * 16 + g % 4 * 4 + t % 4 of the scale area (nvfp4_native._scale_offsets)."""
    live = positions >= 0
    row = torch.nonzero(live)[:, 0]
    pos = positions[live].long()
    page = table.long()[requests.long()[row], pos // PAGE]
    key = torch.unique(page * PAGE + pos % PAGE)
    page, tok = (key // PAGE)[:, None], (key % PAGE)[:, None]
    a128 = torch.arange(128, device=positions.device)[None, :]
    g = torch.arange(16, device=positions.device)[None, :]
    mask = torch.zeros(pages, 2, SIDE, dtype=torch.bool, device=positions.device)
    mask[page, 0, tok * 128 + a128] = True
    mask[page, 1, tok * 128 + a128] = True
    mask[page, 0, SCALE_OFF + tok * 16 + g] = True
    mask[page, 1, SCALE_OFF + (tok // 4 * 4 + g // 4) * 16 + g % 4 * 4 + tok % 4] = True
    return mask


def make_case(lengths, rows_per_request: int, seed: int, unused: str, scatter: bool = False, pad_rows: int = 0):
    """unused: what the memory no live position owns holds: "finite" (random bytes, finite block scales), "zero",
    "nan_page0" (0xFF in page 0 only, the rest finite) or "nan" (0xFF everywhere unused)."""
    torch.manual_seed(seed)
    n = len(lengths)
    per = TOP_K // PAGE  # 32 pages: room for 2,048 tokens per request
    pages = per * n + 1
    raw, kv, kv_scales = _views(pages)
    raw.view(-1).copy_(torch.randint(0, 256, (raw.numel(),), dtype=torch.uint8, device="cuda"))
    for scales in kv_scales:
        scales.copy_((torch.rand(scales.shape, device="cuda") * 0.5 + 0.01).to(E4M3))
    table = (torch.randperm(per * n, dtype=torch.int32, device="cuda") + 1).view(n, per)  # page 0: the null block
    rows = rows_per_request * n
    requests = torch.arange(n, dtype=torch.int32, device="cuda").repeat_interleave(rows_per_request)
    positions = torch.full((rows, TOP_K), -1, dtype=torch.int32, device="cuda")
    gen = torch.Generator(device="cpu").manual_seed(seed + 1)
    for q, length in enumerate(lengths):
        for r in range(rows_per_request):
            valid = min(TOP_K, length + r)
            live = torch.arange(valid, dtype=torch.int32)
            if scatter and valid < TOP_K:
                # the live positions in order, the dead slots spread among them
                where = torch.randperm(TOP_K, generator=gen)[:valid].sort().values
                row = torch.full((TOP_K,), -1, dtype=torch.int32)
                row[where] = live
                positions[q * rows_per_request + r] = row.cuda()
            else:
                positions[q * rows_per_request + r, :valid] = live.cuda()
    if pad_rows:
        positions = torch.cat([positions, torch.full((pad_rows, TOP_K), -1, dtype=torch.int32, device="cuda")])
        requests = torch.cat([requests, torch.zeros(pad_rows, dtype=torch.int32, device="cuda")])
    flat = raw.view(pages, 2, SIDE)
    owned = live_bytes(pages, positions, requests, table)
    assert not owned[0].any()
    if unused == "zero":
        flat[~owned] = 0
    elif unused == "nan_page0":
        flat[0] = 0xFF
    elif unused == "nan":
        flat[~owned] = 0xFF
    else:
        assert unused == "finite", unused
    query = (torch.randn(positions.shape[0], HEADS, HEAD, device="cuda") * 8).to(E4M3)
    return kv, kv_scales, positions.contiguous(), requests, table, query, owned


# name: (lengths, rows per request, scatter, padding rows)
CASES = {
    # six short-context cases
    "gsm8k_like_16x4": ([90, 150, 210, 260, 300, 340, 400, 480, 520, 600, 650, 700, 760, 820, 900, 1000], 4, False, 0),
    "tiny_8x4": ([1, 2, 5, 17, 63, 64, 65, 127], 4, False, 0),
    "mid_8x4": ([128, 129, 255, 256, 511, 1024, 1500, 2044], 4, False, 0),
    "mixed_long_8x4": ([100, 2045, 300, 2045, 50, 2045, 700, 2045], 4, False, 0),
    "short_64x4": ([200 + 7 * i for i in range(64)], 4, False, 0),
    "short_108x4": ([100 + 9 * i for i in range(108)], 4, False, 0),
    # partly used last pages, lengths off the 4-token swizzle groups too
    "partial_pages_8x4": ([1, 3, 61, 62, 66, 127, 130, 1021], 4, False, 0),
    "partial_pages_32x3": ([5 + 67 * i for i in range(32)], 3, False, 0),
    # single-row calls (the MTP draft): one tile per CTA, partials merged by the wide combine
    "draft_1x1": ([100], 1, False, 0),
    "draft_3x1": ([5, 300, 1500], 1, False, 0),
    "draft_16x1": ([37 * i + 1 for i in range(16)], 1, False, 0),
    # dead slots among the live ones; rows with no live slot (padding)
    "scattered_16x4": ([50 + 120 * i for i in range(16)], 4, True, 0),
    "padded_20x4_plus12": ([30 + 90 * i for i in range(20)], 4, False, 12),
}
UNUSED = ["finite", "zero", "nan_page0", "nan"]


def _decode(monkeypatch, kf: bool, query, kv, kv_scales, positions, requests, table, scratch):
    out = torch.full((query.shape[0], HEADS, HEAD), float("nan"), dtype=torch.bfloat16, device="cuda")
    monkeypatch.setattr(nvfp4_native, "_KF", kf)
    monkeypatch.setattr(nvfp4_native, "_KF_MIN_ROWS", 1)
    nvfp4_native.decode(query, kv, kv_scales, positions, requests, table, 0.05, 4.0, out, scratch)
    return out


def _scratch(rows: int):
    return (
        torch.empty(rows * TOP_K, dtype=torch.int32, device="cuda"),
        torch.empty(64 << 20, dtype=torch.uint8, device="cuda"),
    )


@pytest.mark.parametrize("unused", UNUSED)
@pytest.mark.parametrize("name", list(CASES))
@torch.inference_mode()
def test_kf_ignores_unused_memory(monkeypatch, name: str, unused: str) -> None:
    lengths, rpr, scatter, pad = CASES[name]
    kv, kv_scales, positions, requests, table, query, owned = make_case(lengths, rpr, 11, unused, scatter, pad)
    rows = query.shape[0]
    scratch = _scratch(rows)
    ref = _decode(monkeypatch, False, query, kv, kv_scales, positions, requests, table, scratch)
    out = _decode(monkeypatch, True, query, kv, kv_scales, positions, requests, table, scratch)
    torch.cuda.synchronize()
    o, r = out.float(), ref.float()
    # The fill never touched a live byte: the Triton path, which never loads a dead slot, stays finite.
    assert torch.isfinite(r).all(), "the fill reached bytes a live position owns"
    nlive = (positions >= 0).sum(1)
    bad = []
    for i in range(rows):
        fin = bool(torch.isfinite(o[i]).all())
        close = float(((o[i] - r[i]).abs() <= 1e-2 + 1e-2 * r[i].abs()).float().mean())
        empty_ok = int(nlive[i]) > 0 or not o[i].any()  # a row with no live slot gives zeros
        if not fin or close < 0.99 or not empty_ok:
            bad.append((i, int(nlive[i]), fin, round(close, 4), float((o[i] - r[i]).abs().nan_to_num(1e9).max())))
    tails = int((~owned[1:]).sum()) if unused == "nan" else 0
    print(f"\n[{name} unused={unused}] rows={rows} bad={len(bad)} first={bad[:6]} "
          f"lib={os.path.basename(kf_sdsa.lib_path())} unowned_bytes_filled={tails}")
    assert not bad


def _base_lib():
    path = os.environ.get("VLLM_NS_KF_SDSA_LIB_BASE")
    if not path:
        pytest.skip("VLLM_NS_KF_SDSA_LIB_BASE not set")
    lib = ctypes.CDLL(path)
    vp, ci, cf = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    lib.kf_sdsa_run.argtypes = [vp] * 8 + [ci] * 3 + [cf] * 2 + [ci] * 2 + [vp]
    lib.kf_sdsa_run.restype = ci
    lib.kf_sdsa_prepare.restype = ci
    assert lib.kf_sdsa_prepare() == 0
    return lib


@pytest.mark.parametrize("unused", ["finite", "zero"])
@pytest.mark.parametrize("name", ["gsm8k_like_16x4", "tiny_8x4", "mixed_long_8x4", "short_108x4", "draft_3x1",
                                  "scattered_16x4", "padded_20x4_plus12"])
@torch.inference_mode()
def test_kf_equals_base_library_on_finite_memory(monkeypatch, name: str, unused: str) -> None:
    base = _base_lib()
    lengths, rpr, scatter, pad = CASES[name]
    kv, kv_scales, positions, requests, table, query, _ = make_case(lengths, rpr, 13, unused, scatter, pad)
    rows = query.shape[0]
    out = _decode(monkeypatch, True, query, kv, kv_scales, positions, requests, table, _scratch(rows))
    cache, why = kf_sdsa.cache_view(kv, kv_scales)
    assert why is None
    ws_o, ws_ml, sms = kf_sdsa._workspace(query.device)
    total, per, grid = kf_sdsa.plan(rows, sms)
    other = torch.full_like(out, float("nan"))
    rc = base.kf_sdsa_run(
        query.data_ptr(), cache.data_ptr(), positions.data_ptr(), requests.data_ptr(), table.data_ptr(),
        other.data_ptr(), ws_o.data_ptr(), ws_ml.data_ptr(), int(table.stride(0)), total, per,
        0.05 * kf_sdsa.LOG2E, 4.0, grid, rows, torch.cuda.current_stream().cuda_stream,
    )
    assert rc == 0
    torch.cuda.synchronize()
    print(f"\n[{name} unused={unused}] rows={rows} equal={torch.equal(out, other)} "
          f"max_abs={float((out.float() - other.float()).abs().max())}")
    assert torch.equal(out, other)

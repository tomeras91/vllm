# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Kernel Factory SDSA decode path (off by default) (sdsa/kf_sdsa.py): which calls
nvfp4_native.decode hands it, the cache view it takes and its work cut (CPU);
its outputs against the Triton kernels, run to run and in a CUDA graph (GPU,
with the built library)."""

import os

import pytest
import torch

from vllm.models.nemotron_shortcut.nvidia import fc2_hold, path_counters
from vllm.models.nemotron_shortcut.nvidia.sdsa import kf_sdsa, nvfp4_native
from vllm.utils.torch_utils import nvfp4_kv_cache_full_dim, nvfp4_split_data_scale

PAGE, HEAD, HEADS, TOP_K = 64, 256, 32, 2048
E4M3 = torch.float8_e4m3fn


def engine_views(pages: int, device: str = "cpu"):
    """A layer's NVFP4 cache, and its K/V values and block scales as the SDSA
    backend views them."""
    raw = torch.zeros(pages, 1, PAGE, 2 * nvfp4_kv_cache_full_dim(HEAD), dtype=torch.uint8, device=device)
    cache = raw.view(pages, 2, PAGE, -1)
    (k, ks), (v, vs) = (nvfp4_split_data_scale(side) for side in cache.chunk(2, dim=1))
    return raw, (k, v), (ks, vs)


@pytest.fixture
def counters(monkeypatch):
    monkeypatch.setattr(path_counters, "ENABLED", True)
    monkeypatch.setattr(path_counters, "STATS", {})
    return path_counters.STATS


def test_cache_view_is_the_engine_cache() -> None:
    raw, kv, kv_scales = engine_views(5)
    parent, why = kf_sdsa.cache_view(kv, kv_scales)
    assert why is None
    assert parent.shape == (5, 2, kf_sdsa.SIDE) and parent.is_contiguous()
    assert parent.data_ptr() == raw.data_ptr()
    raw.view(-1).copy_(torch.randint(0, 256, (raw.numel(),), dtype=torch.uint8))
    assert torch.equal(parent.reshape(-1), raw.reshape(-1))
    # Cached on the views' addresses, shapes and strides: the same verdict again.
    assert kf_sdsa.cache_view(kv, kv_scales)[1] is None


def test_cache_view_refuses_other_layouts() -> None:
    _, (k, v), (ks, vs) = engine_views(3)
    assert kf_sdsa.cache_view((v, k), (vs, ks)) == (None, "kv_views")
    assert kf_sdsa.cache_view((k, v), (vs, ks)) == (None, "kv_views")
    assert kf_sdsa.cache_view((k.view(E4M3), v), (ks, vs)) == (None, "kv_layout")
    # A K side whose pages are not 2 x 64 tokens x 144 bytes apart.
    side = torch.zeros(3, 1, PAGE, 160, dtype=torch.uint8)[..., : nvfp4_kv_cache_full_dim(HEAD)]
    other = nvfp4_split_data_scale(side)
    assert kf_sdsa.cache_view((other[0], v), (other[1], vs))[1] == "kv_stride"


@pytest.mark.parametrize("rows", [1, 4, 20, 128, 432, 5000])
@pytest.mark.parametrize("sms", [148, 160])
def test_plan_covers_every_tile_once(rows: int, sms: int) -> None:
    total, per, grid = kf_sdsa.plan(rows, sms)
    assert total == rows * TOP_K // 128
    assert 1 <= grid <= sms and grid * per >= total and (grid - 1) * per < total


def test_missing_library_declines_once(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(kf_sdsa, "_state", {"lib": None, "lib_error": None, "path": None, "ws": {}, "views": {}})
    monkeypatch.setenv("VLLM_NS_KF_SDSA_LIB", str(tmp_path / "missing.so"))
    assert kf_sdsa._lib() is None
    assert kf_sdsa._state["lib_error"]
    assert kf_sdsa._lib() is None  # no retry, no second warning


def test_other_arch_declines_without_loading(monkeypatch) -> None:
    monkeypatch.setattr(kf_sdsa, "_state", {"lib": None, "lib_error": None, "path": None, "ws": {}, "views": {}})
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def no_load():
        raise AssertionError("the library must not be loaded on another architecture")

    monkeypatch.setattr(kf_sdsa, "_lib", no_load)
    dev = torch.device("cuda", 0)
    kf_sdsa.prepare(dev)
    assert kf_sdsa._state["ws"] == {} and kf_sdsa._arch_ok(dev) is False


def _args(rows: int):
    _, kv, kv_scales = engine_views(4)
    query = torch.zeros(rows, HEADS, HEAD, dtype=E4M3)
    positions = torch.full((rows, TOP_K), -1, dtype=torch.int32)
    requests = torch.zeros(rows, dtype=torch.int32)
    table = torch.zeros(1, 4, dtype=torch.int32)
    out = torch.empty(rows, HEADS, HEAD, dtype=torch.bfloat16)
    return query, kv, kv_scales, positions, requests, table, 0.1, 0.2, out


@pytest.mark.parametrize(
    "enabled, rows, extra, ran, why",
    [
        (False, 128, {}, False, "triton.off"),
        (True, 128, {"lengths": torch.ones(128, dtype=torch.int32)}, False, "triton.lengths"),
        (True, 128, {"lse": torch.empty(128, HEADS)}, False, "triton.lse"),
        (True, 19, {}, False, "triton.rows"),
        (True, 20, {}, True, "kf"),
        (True, 432, {}, True, "kf"),
    ],
)
def test_decode_dispatch(monkeypatch, counters, enabled, rows, extra, ran, why) -> None:
    prepared, taken = [], []
    monkeypatch.setattr(nvfp4_native, "_KF", enabled)
    monkeypatch.setattr(nvfp4_native, "_KF_MIN_ROWS", 20)
    monkeypatch.setattr(kf_sdsa, "prepare", prepared.append)
    monkeypatch.setattr(kf_sdsa, "try_run", lambda *a: taken.append(a[0].shape[0]))
    args = _args(rows)
    kw = {"lengths": None, "lse": None} | extra
    assert nvfp4_native._kf_decode(*args, kw["lengths"], kw["lse"]) is ran
    assert counters == {f"sdsa_decode.{why}.eager": 1}
    # Prepared on every enabled call, whatever its rows; tried only when it may take it.
    assert len(prepared) == int(enabled)
    assert taken == ([rows] if ran else [])


def test_decode_dispatch_counts_a_decline(monkeypatch, counters) -> None:
    monkeypatch.setattr(nvfp4_native, "_KF", True)
    monkeypatch.setattr(kf_sdsa, "prepare", lambda device: None)
    monkeypatch.setattr(kf_sdsa, "try_run", lambda *a: "alignment")
    assert nvfp4_native._kf_decode(*_args(64), None, None) is False
    assert counters == {"sdsa_decode.triton.alignment.eager": 1}


@pytest.mark.parametrize("declines", [False, True])
def test_kf_call_releases_the_fc2_hold(monkeypatch, counters, declines) -> None:
    """With the FC2 hold on, a call the KF kernel takes marks the hold before
    its launch and releases it after, as the Triton path does around its
    slots and attention kernels; a call it declines leaves the release to the
    Triton path."""
    order = []
    monkeypatch.setattr(nvfp4_native, "_KF", True)
    monkeypatch.setattr(nvfp4_native, "_KF_MIN_ROWS", 1)
    monkeypatch.setattr(fc2_hold, "ENABLED", True)
    monkeypatch.setattr(fc2_hold, "after_slots", lambda device: order.append("mark"))
    monkeypatch.setattr(fc2_hold, "after_attention", lambda device, rows: order.append(f"release{rows}"))
    monkeypatch.setattr(kf_sdsa, "prepare", lambda device: None)
    monkeypatch.setattr(kf_sdsa, "try_run", lambda *a: order.append("kf") or ("alignment" if declines else None))
    assert nvfp4_native._kf_decode(*_args(64), None, None) is (not declines)
    assert order == (["mark", "kf"] if declines else ["mark", "kf", "release64"])


def test_kf_call_without_the_hold_touches_nothing(monkeypatch, counters) -> None:
    monkeypatch.setattr(nvfp4_native, "_KF", True)
    monkeypatch.setattr(fc2_hold, "ENABLED", False)
    called = []
    monkeypatch.setattr(fc2_hold, "after_slots", lambda device: called.append("mark"))
    monkeypatch.setattr(fc2_hold, "after_attention", lambda device, rows: called.append("release"))
    monkeypatch.setattr(kf_sdsa, "prepare", lambda device: None)
    monkeypatch.setattr(kf_sdsa, "try_run", lambda *a: None)
    assert nvfp4_native._kf_decode(*_args(64), None, None) is True
    assert called == []


def test_decline_names_the_first_misfit() -> None:
    query, kv, kv_scales, positions, requests, table, s1, s2, out = _args(32)
    parent, _ = kf_sdsa.cache_view(kv, kv_scales)
    assert kf_sdsa.decline(query[:0], parent, positions, requests, table, s1, out) == "empty"
    assert kf_sdsa.decline(query, parent, positions, requests, table, s1, out) == "device"


# GPU: the library built (kf/build.sh) on an SM 10.3 device.
_gpu = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (10, 3)
    or not os.path.exists(kf_sdsa.lib_path()),
    reason="the KF SDSA kernel is built for SM 10.3 (kf/build.sh)",
)


def _case(rows_per_request: int, requests_n: int, pages: int, seed: int):
    """Random NVFP4 bytes, requests of `pages // requests_n` pages each; each
    request's rows share its block-table row and most of their selected keys
    (as speculative-verify rows do); a row lists its keys, then -1; the first
    row lists none."""
    torch.manual_seed(seed)
    raw, kv, kv_scales = engine_views(pages, "cuda")
    raw.view(-1).copy_(torch.randint(0, 256, (raw.numel(),), dtype=torch.uint8, device="cuda"))
    # Block scales: finite E4M3 (no NaN bytes), small enough that sums stay finite.
    for scales in kv_scales:
        scales.copy_((torch.rand(scales.shape, device="cuda") * 0.5 + 0.01).to(E4M3))
    per = pages // requests_n
    table = torch.randperm(pages, dtype=torch.int32, device="cuda")[: per * requests_n].view(requests_n, per)
    rows = rows_per_request * requests_n
    requests = torch.arange(requests_n, dtype=torch.int32, device="cuda").repeat_interleave(rows_per_request)
    base = torch.rand(requests_n, per * PAGE, device="cuda").argsort(1)[:, :TOP_K].int()
    positions = base.repeat_interleave(rows_per_request, 0)
    # Each row drops its own 10% of its request's keys.
    positions = torch.where(torch.rand(rows, TOP_K, device="cuda") < 0.1, -1, positions)
    positions = positions.sort(1, descending=True).values  # any order; -1 last
    positions[0] = -1
    query = (torch.randn(rows, HEADS, HEAD, device="cuda") * 8).to(E4M3)
    return kv, kv_scales, positions.contiguous(), requests, table, query


@_gpu
@pytest.mark.parametrize(
    "rows_per_request, requests_n",
    [(1, 2), (3, 1), (4, 1), (4, 5), (4, 32), (4, 108), (3, 108), (1, 400)],
)
@torch.inference_mode()
def test_kf_matches_triton(monkeypatch, rows_per_request: int, requests_n: int) -> None:
    kv, kv_scales, positions, requests, table, query = _case(rows_per_request, requests_n, 4 * requests_n * 8, 7)
    rows = query.shape[0]
    bmm1, bmm2 = HEAD**-0.5 * 0.8, 4.0
    scratch = (
        torch.empty(rows * TOP_K, dtype=torch.int32, device="cuda"),
        torch.empty(64 << 20, dtype=torch.uint8, device="cuda"),
    )
    triton_out = torch.empty(rows, HEADS, HEAD, dtype=torch.bfloat16, device="cuda")
    monkeypatch.setattr(nvfp4_native, "_KF", False)
    nvfp4_native.decode(query, kv, kv_scales, positions, requests, table, bmm1, bmm2, triton_out, scratch)

    monkeypatch.setattr(nvfp4_native, "_KF", True)
    monkeypatch.setattr(nvfp4_native, "_KF_MIN_ROWS", 1)
    outs = []
    for _ in range(3):
        out = torch.full_like(triton_out, float("nan"))
        nvfp4_native.decode(query, kv, kv_scales, positions, requests, table, bmm1, bmm2, out, scratch)
        outs.append(out)
    assert all(torch.equal(outs[0], o) for o in outs[1:])  # deterministic
    out = outs[0]
    assert not out[0].any()  # a row of no keys gives zeros
    assert torch.isfinite(out.float()).all()
    # KF's default tolerance: |a - b| <= 1e-2 + 1e-2 |b| for at least 99% of elements.
    close = (out.float() - triton_out.float()).abs() <= 1e-2 + 1e-2 * triton_out.float().abs()
    assert close.float().mean() >= 0.99, close.float().mean()

    # In a CUDA graph: capture after the device is prepared; replays read new inputs.
    graph_out = torch.empty_like(out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        nvfp4_native.decode(query, kv, kv_scales, positions, requests, table, bmm1, bmm2, graph_out, scratch)
    graph.replay()
    assert torch.equal(graph_out, out)
    query.view(torch.uint8).copy_(query.view(torch.uint8).roll(1, 0))
    graph.replay()
    expected = torch.empty_like(out)
    nvfp4_native.decode(query, kv, kv_scales, positions, requests, table, bmm1, bmm2, expected, scratch)
    assert torch.equal(graph_out, expected)

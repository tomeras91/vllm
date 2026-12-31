# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SDSA decode from the NVFP4 cache with a Kernel Factory CAKE kernel, exported to CUDA (v24fix by default: candidate_v24
with dead top-k slots masked in P.V; see Dead slots below). candidate_v24 (VLLM_NS_KF_SDSA_LIB=kf/build/kf_sdsa_v24.so)
and candidate_v18 (the same attention with a slower combine for few rows, kf/build/kf_sdsa_v18.so) are kept for
comparison only: both are wrong when the memory a dead slot maps to holds NaN bytes.

Off by default: `nvfp4_native.decode` calls `try_run` with VLLM_NS_KF_SDSA=1, when the call has at least
VLLM_NS_KF_SDSA_MIN_ROWS rows (default 1: every call; v18 needs about 20 to beat the Triton kernels) and no
`lengths` / `lse`. The choice is made per call in Python, so each CUDA graph keeps the path its capture took.

Interface (the KF problem's): query FP8 E4M3 [R, 32, 256]; the layer's whole cache as one uint8 tensor
[pages, 2, 9216] (per page K then V, each 64 x 128 packed E2M1 bytes then 64 x 16 E4M3 block scales, V's
swizzled), a view over the same storage as the engine's K/V value and scale views (`cache_view`); positions int32
[R, 2048] (valid first, then -1); requests int32 [R]; block table int32 [NR, MB]; BF16 out [R, 32, 256].

The kernel library is not part of this tree: build it separately and set VLLM_NS_KF_SDSA_LIB.
Kernels (`kf/`): per candidate its CAKE source (`<vNN>/cake/`), the generated device code and launch facts
(`<vNN>/sdsa_kf_device.cuh`, `<vNN>/launch.json`, written by `kf/sdsa_export.py`), the host launcher `kf/main.cu` and
`kf/build.sh` (nvcc >= 13.4, sm_103a) -> `kf/build/kf_sdsa_<vNN>.so`, loaded with ctypes from VLLM_NS_KF_SDSA_LIB
(default `kf/build/kf_sdsa_v24fix.so`). Two launches on the current stream: a persistent stream-K attention kernel (the
R x 16 key tiles cut into one balanced range per SM) and a combine kernel for the rows a range boundary cuts (v24: a
programmatic dependent launch, and a wide combine for short ranges). Deterministic: the cut depends on R only. The partials workspace is one per device, sized for one CTA per SM: SDSA decode calls on
a device must not overlap (the engine runs its SDSA layers one after another on one stream).

Numerics: as the Triton kernels (FP8 E4M3 Q.K and P.V with FP32 accumulation, P = RN_E4M3(448 p), FP32 online
softmax), in a different accumulation order: outputs are not bit-identical to the Triton path's.

Dead slots: a -1 position is loaded from cache slot 0 (the null page), whose bytes are arbitrary (unused cache memory,
NaN E4M3 block scales included). Its score is replaced by -inf (a select), so P = 0; v24fix also decodes its V from a
zero block scale (a select), since 0 x NaN in P.V would be NaN. v24 and v18 decode it as stored: correct only when that
memory is finite. Tests fill all memory outside live positions with 0xFF (test_kf_sdsa_unused_memory.py).
"""

import ctypes
import hashlib
import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

H, D, TOPK, PAGE = 32, 256, 2048, 64
TOKEN_BYTES = 144  # a token's 128 packed E2M1 bytes and 16 E4M3 block scales, per side
SIDE = PAGE * TOKEN_BYTES  # 9216
LOG2E = 1.4426950408889634

_state: dict = {"lib": None, "lib_error": None, "path": None, "ws": {}, "views": {}}
ARCH = (10, 3)  # kf/build.sh builds for sm_103a only


def lib_path() -> str:
    return os.environ.get("VLLM_NS_KF_SDSA_LIB") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "kf", "build", "kf_sdsa_v24fix.so"
    )


def _lib() -> ctypes.CDLL | None:
    """The kernel library, loaded once; None (and a warning, once) if it cannot be loaded."""
    if _state["lib"] is None and _state["lib_error"] is None:
        path = lib_path()
        try:
            lib = ctypes.CDLL(path)
        except OSError as e:
            _state["lib_error"] = str(e)
            logger.warning("KF SDSA decode: cannot load %s (%s); SDSA decode stays on Triton", path, e)
            return None
        vp, ci, cf = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
        lib.kf_sdsa_run.argtypes = [vp] * 8 + [ci] * 3 + [cf] * 2 + [ci] * 2 + [vp]
        lib.kf_sdsa_run.restype = ci
        lib.kf_sdsa_prepare.argtypes = []
        lib.kf_sdsa_prepare.restype = ci
        lib.kf_sdsa_error_string.argtypes = [ci]
        lib.kf_sdsa_error_string.restype = ctypes.c_char_p
        _state["lib"], _state["path"] = lib, path
        logger.info("KF SDSA decode: %s", describe())
    return _state["lib"]


def _check(rc: int, what: str) -> None:
    if rc != 0:
        msg = _state["lib"].kf_sdsa_error_string(rc).decode()
        raise RuntimeError(f"KF SDSA decode {what}: CUDA error {rc} ({msg})")


def _workspace(device: torch.device):
    """The device's partials workspace (sized for the largest grid, one CTA per SM) and SM count, or None if
    prepare() has not run on it."""
    return _state["ws"].get(device.index)


def _arch_ok(device: torch.device) -> bool:
    """Whether `device` can run the library (built for one architecture); decided once per device, with one
    warning on a device that cannot."""
    seen = _state.setdefault("arch", {})
    ok = seen.get(device.index)
    if ok is None:
        ok = seen[device.index] = tuple(torch.cuda.get_device_capability(device)) == ARCH
        if not ok:
            logger.warning("KF SDSA decode: the kernel is built for SM %d.%d only; SDSA decode stays on Triton", *ARCH)
    return ok


def prepare(device: torch.device) -> None:
    """Once per device, outside CUDA graph capture: load the library, opt the kernel into its shared memory and
    allocate the workspace, so that a graph captured at any size can take the kernel. No-op when done, while
    capturing, on another architecture, or if the library cannot be loaded (calls then decline with "arch" or
    "no_lib")."""
    if (
        device.index in _state["ws"]
        or torch.cuda.is_current_stream_capturing()
        or not _arch_ok(device)
        or _lib() is None
    ):
        return
    with torch.cuda.device(device):
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        ws = (
            torch.empty(sms * 2 * H * D, dtype=torch.float32, device=device),
            torch.empty(sms * 2 * 2 * H, dtype=torch.float32, device=device),
            sms,
        )
        _check(_state["lib"].kf_sdsa_prepare(), "prepare")
    _state["ws"][device.index] = ws


def plan(rows: int, sms: int) -> tuple[int, int, int]:
    """(total tiles, tiles per CTA, grid): the R x 16 (row, 128-key tile) work items cut into G <= sms ranges."""
    total = rows * (TOPK // 128)
    grid = min(sms, total)
    per = -(-total // grid)
    return total, per, -(-total // per)


def _views(cache: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The engine's K, V packed views and K, V block-scale views of `cache` [pages, 2, SIDE]."""
    pages, off, pb = cache.shape[0], cache.storage_offset(), 2 * SIDE
    k = torch.as_strided(cache, (pages, 1, PAGE, 128), (pb, PAGE * 128, 128, 1), off)
    v = torch.as_strided(cache, (pages, 1, PAGE, 128), (pb, PAGE * 128, 128, 1), off + SIDE)
    ks = torch.as_strided(cache, (pages, 1, PAGE, 16), (pb, PAGE * 16, 16, 1), off + PAGE * 128)
    vs = torch.as_strided(cache, (pages, 1, PAGE, 16), (pb, PAGE * 16, 16, 1), off + SIDE + PAGE * 128)
    return k, v, ks.view(torch.float8_e4m3fn), vs.view(torch.float8_e4m3fn)


def _sig(t: torch.Tensor) -> tuple:
    return (t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype)


def cache_view(kv: tuple, kv_scales: tuple) -> tuple[torch.Tensor | None, str | None]:
    """The layer's whole cache as the kernel takes it, uint8 [pages, 2, SIDE], over the same storage as the
    engine's K/V value and scale views (each must be exactly that view of it); or why it is not. The verdict is a
    function of the four views' addresses, shapes, strides and dtypes, and is cached on them (not the tensors)."""
    k, v = kv
    ks, vs = kv_scales
    key = (_sig(k), _sig(v), _sig(ks), _sig(vs))
    why = _state["views"].get(key, "")
    if why == "":
        if k.dtype != torch.uint8 or k.dim() != 4 or k.shape[1] != 1 or k.shape[2] != PAGE or k.shape[3] != 128:
            why = "kv_layout"
        elif k.stride(0) != 2 * SIDE or k.stride(2) != 128 or k.stride(3) != 1:
            why = "kv_stride"
        elif k.storage_offset() + k.shape[0] * 2 * SIDE > k.untyped_storage().nbytes():
            why = "kv_views"  # K is not the first side of whole pages of its storage
        else:
            mine = _views(_parent(k))
            why = "kv_views" if any(_sig(a) != _sig(b) for a, b in zip(mine, (k, v, ks, vs))) else None
        _state["views"][key] = why
    return (None, why) if why is not None else (_parent(k), None)


def _parent(k: torch.Tensor) -> torch.Tensor:
    return torch.as_strided(k, (k.shape[0], 2, SIDE), (2 * SIDE, SIDE, 1), k.storage_offset())


def decline(query, kv_cache, positions, requests, block_table, bmm1_scale, out) -> str | None:
    """Why the kernel cannot take this call (None: it can)."""
    rows = query.shape[0]
    if rows == 0:
        return "empty"
    if not query.is_cuda:
        return "device"
    if query.dtype != torch.float8_e4m3fn or tuple(query.shape[1:]) != (H, D) or not query.is_contiguous():
        return "query_layout"
    if kv_cache.shape[0] * PAGE >= 2**31:
        return "pool_slots"
    if rows * TOPK >= 2**31:
        return "rows"
    if positions.dtype != torch.int32 or tuple(positions.shape) != (rows, TOPK) or not positions.is_contiguous():
        return "positions_layout"
    if requests.dtype != torch.int32 or tuple(requests.shape) != (rows,) or not requests.is_contiguous():
        return "requests_layout"
    if block_table.dtype != torch.int32 or block_table.dim() != 2 or block_table.stride(1) != 1:
        return "block_table_layout"
    if out.dtype != torch.bfloat16 or tuple(out.shape) != (rows, H, D) or not out.is_contiguous():
        return "out_layout"
    if not float(bmm1_scale) > 0.0:
        return "bmm1_scale"  # the kernel keeps the running max of the unscaled scores
    tensors = (query, kv_cache, positions, requests, block_table, out)
    if any(t.device != query.device for t in tensors):
        return "devices"
    if any(t.data_ptr() % 16 for t in tensors):
        return "alignment"
    if not _arch_ok(query.device):
        return "arch"
    if _lib() is None:
        return "no_lib"
    if _workspace(query.device) is None:
        return "not_prepared"  # prepare() has not run on this device outside a graph capture
    return None


def run(query, kv_cache, positions, requests, block_table, bmm1_scale, bmm2_scale, out) -> torch.Tensor:
    """SDSA decode of query's rows into out (decline() must have returned None)."""
    rows = query.shape[0]
    ws_o, ws_ml, sms = _workspace(query.device)
    total, per, grid = plan(rows, sms)
    stream = torch.cuda.current_stream(query.device).cuda_stream
    _check(
        _state["lib"].kf_sdsa_run(
            query.data_ptr(), kv_cache.data_ptr(), positions.data_ptr(), requests.data_ptr(),
            block_table.data_ptr(), out.data_ptr(), ws_o.data_ptr(), ws_ml.data_ptr(),
            int(block_table.stride(0)), total, per, float(bmm1_scale) * LOG2E, float(bmm2_scale), grid, rows, stream,
        ),
        "run",
    )
    return out


def try_run(query, kv, kv_scales, positions, requests, block_table, bmm1_scale, bmm2_scale, out) -> str | None:
    """Run the KF kernel on the engine's arguments (nvfp4_native.decode's) if it can take them; returns None if
    it ran, else why not (the caller then runs the Triton kernels)."""
    prepare(query.device)
    cache, why = cache_view(kv, kv_scales)
    if why is None:
        why = decline(query, cache, positions, requests, block_table, bmm1_scale, out)
    if why is None:
        run(query, cache, positions, requests, block_table, bmm1_scale, bmm2_scale, out)
    return why


def describe() -> dict:
    path = lib_path()
    try:
        with open(path, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
    except OSError:
        sha = None
    return {"impl": "kf_cake_" + os.path.basename(path).rsplit(".", 1)[0], "lib": path, "lib_sha256": sha}

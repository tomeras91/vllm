# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routed NVFP4 experts of one expert-parallel rank with a Kernel Factory CAKE kernel, exported to CUDA
(candidate_v29 of the routed-MoE campaign, built as v29k1: FC2 over the whole K in every mode).

Opt-in: `NemotronShortcutCuteDslNvFp4Experts.apply` (flashinfer.py) calls `try_run` when VLLM_NS_KF_MOE=1; a call
it declines runs FlashInfer's CuTe-DSL fused MoE as before. The choice is made per call in Python, so each CUDA graph
keeps the path its capture took.

Interface (the KF problem's, built from the engine's calls): x uint8 [M, 768] (packed E2M1), x_sf E4M3 [M, 96]
(linear), topk_ids int32 [M, 10] (global ids; ids outside the rank's 128 experts, -1 padding included, are skipped
and a token with no local expert gets zeros), topk_weights f32 [M, 10] (applied before FC2), w1 uint8
[128, 7168, 768], w2 uint8 [128, 1536, 3584], their block scales as the contiguous 128x4-swizzled buffers under the
engine's CuTe-DSL MMA views (`swizzled_scales`), w1_alpha / fc2_input_scale / w2_alpha f32 [128], the clamp f32 [1]
on the device, out BF16 [M, 1536] (overwritten). Only the expert-parallel shard (128 experts x 7168) is served; the
tensor-parallel shard (512 x 1792) declines.

The kernel library is not part of this tree: build it separately and set VLLM_NS_KF_MOE_LIB.
Kernels (`kf/`): the CAKE source (`kf/v29k1/cake/`), the generated device code and launch facts
(`kf/v29k1/moe_kf_device.cuh`, `kf/v29k1/launch.json`, written by `kf/moe_export.py`), the host launcher
`kf/main.cu` and `kf/build.sh` (nvcc >= 13.4, sm_103a) -> `kf/build/kf_moe_v29k1.so`, loaded with ctypes from
VLLM_NS_KF_MOE_LIB (default `kf/build/kf_moe_v29k1.so`). This module needs only the library (its C ABI:
`kf/main.cu`), not the sources: without one, every call declines (`no_lib`). Per call: count -> scatter ->
gather -> fc1 + fc2 fused (M <= 128) or fc1 -> fc2 (128 x 128 tiles up to M = 2,560, 128 x 256 above), on the
current stream, every launch but the first a programmatic dependent launch. The workspace is one per device,
sized for the largest call (`prepare`): MoE calls on a device must not overlap (the engine runs its routed experts
one layer after another on one stream).

Numerics: as FlashInfer's kernel (FP32 accumulation; BF16 rounding after FC1 x alpha, the soft clamp (approximate
divide and tanh), the square and the routing weight; FC2 input re-quantized to NVFP4 with one global scale per
expert; BF16 atomic combine), in a different accumulation and combine order: outputs are not bit-identical to
FlashInfer's, nor run to run (BF16 atomics, as FlashInfer's).
"""

import ctypes
import hashlib
import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

E, H, I, TOPK, NUM_EXPERTS = 128, 1536, 7168, 10, 512
TR, CHUNK = 128, 2048
FUSED_MAX_M, SMALL_MAX_M, M_MAX = 128, 2560, 200_000
PATHS = ("fused", "dec", "big")
E4M3 = torch.float8_e4m3fn
_SF_DTYPES = (E4M3, torch.uint8)  # block scales: E4M3 values, or their bytes

_PTRS = ("x", "x_sf", "topk_ids", "topk_w", "w1", "w1_sf", "w1_alpha", "fc2_gs", "w2", "w2_sf", "w2_alpha", "clamp",
         "out", "row_tok", "row_w", "tile_info", "meta", "sched", "done", "partials", "xp", "xp_sf", "aq", "aq_sf")
_WS = _PTRS[13:]


class _Args(ctypes.Structure):
    _fields_ = (
        [(n, ctypes.c_void_p) for n in _PTRS]
        + [(n, ctypes.c_int64) for n in ("w1_stride_n", "w1_stride_e", "w2_stride_n", "w2_stride_e")]
        + [(n, ctypes.c_int32) for n in ("m", "local_off", "sms", "reserved")]
    )


_state: dict = {"lib": None, "lib_error": None, "path": None, "ws": {}, "sf": {}}


def lib_path() -> str:
    return os.environ.get("VLLM_NS_KF_MOE_LIB") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "kf", "build", "kf_moe_v29k1.so"
    )


def _lib() -> ctypes.CDLL | None:
    """The kernel library, loaded once; None (and a warning, once) if it cannot be loaded."""
    if _state["lib"] is None and _state["lib_error"] is None:
        path = lib_path()
        try:
            lib = ctypes.CDLL(path)
            lib.kf_moe_abi_version.restype = ctypes.c_int
            if lib.kf_moe_abi_version() != 1:
                raise OSError(f"ABI version {lib.kf_moe_abi_version()}, expected 1")
        except (OSError, AttributeError) as e:
            _state["lib_error"] = str(e)
            logger.warning("KF MoE: cannot load %s (%s); routed experts stay on FlashInfer", path, e)
            return None
        lib.kf_moe_run.argtypes = [ctypes.POINTER(_Args), ctypes.c_void_p]
        lib.kf_moe_run.restype = ctypes.c_int
        lib.kf_moe_prepare.argtypes = []
        lib.kf_moe_prepare.restype = ctypes.c_int
        lib.kf_moe_path.argtypes = [ctypes.c_int]
        lib.kf_moe_path.restype = ctypes.c_int
        lib.kf_moe_workspace_sizes.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int64)]
        lib.kf_moe_workspace_sizes.restype = None
        lib.kf_moe_launch_facts.argtypes = [ctypes.POINTER(ctypes.c_int)]
        lib.kf_moe_launch_facts.restype = None
        lib.kf_moe_error_string.argtypes = [ctypes.c_int]
        lib.kf_moe_error_string.restype = ctypes.c_char_p
        _state["lib"], _state["path"] = lib, path
        logger.info("KF MoE: %s", describe())
    return _state["lib"]


def _check(rc: int, what: str) -> None:
    if rc != 0:
        msg = _state["lib"].kf_moe_error_string(rc).decode()
        raise RuntimeError(f"KF MoE {what}: error {rc} ({msg})")


def path_of(m: int) -> str | None:
    """The kernel path of an M-token call (the launcher's rule), None out of range."""
    if not 1 <= m <= M_MAX:
        return None
    return PATHS[0] if m <= FUSED_MAX_M else PATHS[1] if m <= SMALL_MAX_M else PATHS[2]


def workspace_sizes(m: int) -> dict[str, int]:
    """Elements (int32 / f32) or bytes (xp .. aq_sf) of each workspace buffer for an M-token call; the candidate's
    main.py `_workspace(m)` sizes (every routed pair, plus one partial 128-row tile per expert)."""
    tiles = (m * TOPK + TR - 1) // TR + E
    rows = tiles * TR
    nb = (m * TOPK + CHUNK - 1) // CHUNK
    return {"row_tok": rows, "row_w": rows, "tile_info": 2 * tiles, "meta": 4, "sched": 4, "done": tiles,
            "partials": nb * E, "xp": rows * (H // 2), "xp_sf": tiles * (H // 64) * 512, "aq": rows * (I // 2),
            "aq_sf": tiles * (I // 64) * 512}


def _workspace(device: torch.device):
    return _state["ws"].get(device.index)


def prepare(device: torch.device, max_m: int) -> None:
    """Once per device, before memory profiling and outside CUDA graph capture: load the library, opt the
    persistent kernels into their shared memory and allocate the workspace for calls of up to max_m tokens. A later
    call with a larger max_m grows it only outside capture (captured graphs keep the old buffers, which stay
    allocated). No-op while capturing or if the library cannot be loaded (calls then decline)."""
    device = torch.device(device)
    if device.index is None:  # "cuda": the current device (calls look the workspace up by their tensors' index)
        device = torch.device("cuda", torch.cuda.current_device())
    max_m = max(1, min(int(max_m), M_MAX))
    ws = _state["ws"].get(device.index)
    if (ws is not None and ws["max_m"] >= max_m) or torch.cuda.is_current_stream_capturing() or _lib() is None:
        return
    with torch.cuda.device(device):
        if ws is None:
            _check(_state["lib"].kf_moe_prepare(), "prepare")
        sizes = workspace_sizes(max_m)
        i32 = dict(dtype=torch.int32, device=device)
        new = {
            "max_m": max_m,
            "sms": torch.cuda.get_device_properties(device).multi_processor_count,
            "row_tok": torch.empty(sizes["row_tok"], **i32),
            "row_w": torch.empty(sizes["row_w"], dtype=torch.float32, device=device),
            "tile_info": torch.empty(sizes["tile_info"], **i32),
            "meta": torch.empty(sizes["meta"], **i32),
            "sched": torch.empty(sizes["sched"], **i32),
            "done": torch.empty(sizes["done"], **i32),
            "partials": torch.empty(sizes["partials"], **i32),
        }
        for name in ("xp", "xp_sf", "aq", "aq_sf"):
            new[name] = torch.empty(sizes[name], dtype=torch.uint8, device=device)
        if ws is not None:
            new["older"] = ws  # keep the buffers graphs may have captured
    _state["ws"][device.index] = new
    logger.info("KF MoE: workspace for M <= %d on %s: %.2f GiB", max_m, device,
                sum(t.numel() * t.element_size() for k, t in new.items() if k in _WS) / 2**30)


def swizzled_scales(view: torch.Tensor, rows: int, k: int) -> torch.Tensor | None:
    """The contiguous 128x4-swizzled block scales [E, rows, k / 16] (uint8) under the engine's CuTe-DSL MMA view
    `view` of them (nvfp4_swizzled_scale_to_cutedsl_mma_view), or None if `view` is not that view. The verdict is
    cached on the view's address, shape and strides."""
    key = (view.data_ptr(), tuple(view.shape), tuple(view.stride()), view.dtype, rows, k)
    if key in _state["sf"]:
        return _state["sf"][key]
    flat = None
    try:
        nbytes = view.untyped_storage().nbytes() - view.storage_offset() * view.element_size()
        if view.dtype in _SF_DTYPES and nbytes >= E * rows * (k // 16):
            flat = torch.as_strided(view, (E, rows, k // 16), (rows * (k // 16), k // 16, 1), view.storage_offset())
            from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout

            ref = convert_sf_to_mma_layout(flat.reshape(E * rows, k // 16), m=rows, k=k, num_groups=E,
                                           sf_vec_size=16)
            if not (tuple(ref.shape) == tuple(view.shape) and tuple(ref.stride()) == tuple(view.stride())
                    and ref.data_ptr() == view.data_ptr()):
                flat = None
    except Exception:  # noqa: BLE001
        flat = None
    flat = None if flat is None else flat.view(torch.uint8)
    _state["sf"][key] = flat
    return flat


def _aligned(*ts: torch.Tensor) -> bool:
    return all(t.data_ptr() % 16 == 0 for t in ts)


def _vec(t: torch.Tensor | None, dtype: torch.dtype, n: int) -> bool:
    return t is not None and t.dtype == dtype and t.numel() == n and t.is_contiguous()


def decline(x, x_sf, topk_ids, topk_weights, w1, w1_sf, w1_alpha, fc2_input_scale, w2, w2_sf, w2_alpha, clamp,
            local_expert_offset, num_experts, top_k, out) -> str | None:
    """Why the kernel cannot take this call (None: it can). w1_sf / w2_sf are the contiguous swizzled scales
    (`swizzled_scales`), None when the engine's views are not those."""
    m = x.shape[0]
    if m == 0:
        return "empty"
    if not x.is_cuda:
        return "device"
    if num_experts != NUM_EXPERTS or top_k != TOPK:
        return "experts"
    if w1.dim() != 3 or tuple(w1.shape) != (E, I, H // 2) or tuple(w2.shape) != (E, H, I // 2):
        return "shard"  # e.g. the tensor-parallel shard (512 experts x 1792)
    if w1.dtype != torch.uint8 or w2.dtype != torch.uint8 or w1.stride(-1) != 1 or w2.stride(-1) != 1:
        return "w_layout"
    if any(s % 16 for s in (*w1.stride()[:2], *w2.stride()[:2])) or not _aligned(w1, w2):
        return "w_layout"
    if w1_sf is None or w2_sf is None:
        return "w_sf_layout"
    if not (_vec(w1_alpha, torch.float32, E) and _vec(w2_alpha, torch.float32, E)
            and _vec(fc2_input_scale, torch.float32, E) and _vec(clamp, torch.float32, 1)):
        return "scalars"
    if m > M_MAX:
        return "m_max"
    if x.dtype != torch.uint8 or tuple(x.shape) != (m, H // 2) or not x.is_contiguous():
        return "x_layout"
    if x_sf.dtype not in _SF_DTYPES or tuple(x_sf.shape) != (m, H // 16) or not x_sf.is_contiguous():
        return "x_sf_layout"
    if topk_ids.dtype != torch.int32 or tuple(topk_ids.shape) != (m, TOPK) or not topk_ids.is_contiguous():
        return "ids_layout"
    if (topk_weights.dtype != torch.float32 or tuple(topk_weights.shape) != (m, TOPK)
            or not topk_weights.is_contiguous()):
        return "weights_layout"
    if out.dtype != torch.bfloat16 or tuple(out.shape) != (m, H) or not out.is_contiguous():
        return "out_layout"
    if not 0 <= int(local_expert_offset) <= NUM_EXPERTS - E:
        return "offset"
    tensors = (x, x_sf, topk_ids, topk_weights, w1, w1_sf, w1_alpha, fc2_input_scale, w2, w2_sf, w2_alpha, clamp,
               out)
    if any(t.device != x.device for t in tensors):
        return "devices"
    if not _aligned(x, x_sf, topk_ids, topk_weights, w1_sf, w2_sf, out):
        return "alignment"
    if _lib() is None:
        return "no_lib"
    ws = _workspace(x.device)
    if ws is None:
        return "not_prepared"  # prepare() has not run on this device outside a graph capture
    if m > ws["max_m"]:
        return "capacity"
    return None


def run(x, x_sf, topk_ids, topk_weights, w1, w1_sf, w1_alpha, fc2_input_scale, w2, w2_sf, w2_alpha, clamp,
        local_expert_offset, out) -> torch.Tensor:
    """The routed experts of x's tokens into out (decline() must have returned None)."""
    ws = _workspace(x.device)
    a = _Args()
    for name, t in (("x", x), ("x_sf", x_sf), ("topk_ids", topk_ids), ("topk_w", topk_weights), ("w1", w1),
                    ("w1_sf", w1_sf), ("w1_alpha", w1_alpha), ("fc2_gs", fc2_input_scale), ("w2", w2),
                    ("w2_sf", w2_sf), ("w2_alpha", w2_alpha), ("clamp", clamp), ("out", out)):
        setattr(a, name, t.data_ptr())
    for name in _WS:
        setattr(a, name, ws[name].data_ptr())
    a.w1_stride_n, a.w1_stride_e = w1.stride(1), w1.stride(0)
    a.w2_stride_n, a.w2_stride_e = w2.stride(1), w2.stride(0)
    a.m, a.local_off, a.sms, a.reserved = x.shape[0], int(local_expert_offset), ws["sms"], 0
    stream = torch.cuda.current_stream(x.device).cuda_stream
    _check(_state["lib"].kf_moe_run(ctypes.byref(a), stream), "run")
    return out


def try_run(x, x_sf, topk_ids, topk_weights, w1, w1_sf_view, w1_alpha, fc2_input_scale, w2, w2_sf_view, w2_alpha,
            clamp, local_expert_offset, num_experts, top_k, out) -> str | None:
    """Run the KF kernel on the engine's arguments (NemotronShortcutCuteDslNvFp4Experts.apply's, the weight scales
    as the engine's MMA views) if it can take them; returns None if it ran, else why not (the caller then runs
    FlashInfer's kernel)."""
    w1_sf = w2_sf = None
    if tuple(w1.shape) == (E, I, H // 2) and tuple(w2.shape) == (E, H, I // 2):
        w1_sf = swizzled_scales(w1_sf_view, I, H)
        w2_sf = swizzled_scales(w2_sf_view, H, I)
    why = decline(x, x_sf, topk_ids, topk_weights, w1, w1_sf, w1_alpha, fc2_input_scale, w2, w2_sf, w2_alpha, clamp,
                  local_expert_offset, num_experts, top_k, out)
    if why is None:
        run(x, x_sf, topk_ids, topk_weights, w1, w1_sf, w1_alpha, fc2_input_scale, w2, w2_sf, w2_alpha, clamp,
            local_expert_offset, out)
    return why


def describe() -> dict:
    path = lib_path()
    try:
        with open(path, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
    except OSError:
        sha = None
    return {"impl": "kf_cake_" + os.path.basename(path).rsplit(".", 1)[0], "lib": path, "lib_sha256": sha}

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Call capture and the problem wrapper for the replay-contract verify kernel
(`gdp_replay.gdp_recur_replay`), for posing it as a standalone kernel problem.

Off unless the environment asks for it; with nothing set, `call` runs
`gdp_recur_replay` exactly as before.

- ``VLLM_NS_KF_CAPTURE_DIR``: record every call's tensor metadata (shape,
  stride, storage offset, dtype, alignment) per distinct signature, count
  calls (at graph capture and eager), and save the tensors of a few eager
  calls (``VLLM_NS_KF_SAVE_PER_KEY`` per batch bucket, at most
  ``VLLM_NS_KF_SAVE_MAX`` per process; state and ring rows of the first
  ``VLLM_NS_KF_SAVE_STATE_REQS`` requests) into this directory.
  ``VLLM_NS_KF_SAVE_TRIGGER``: save only while this file exists. Calls whose
  valid slot tables are empty or not distinct (warmup and dummy runs) are not
  saved.
- ``VLLM_NS_KF_WRAP=1``: route each call through the problem wrapper: check
  the problem's input contract (`decline`), count calls taken and declined
  per reason, and run the taken ones through `problem_run`, the problem's
  entry point, which an optimized kernel with the same signature replaces.
  Declined calls run `gdp_recur_replay` directly.
- ``VLLM_NS_KF_WRAP_SITES`` / ``VLLM_NS_KF_SAVE_SITES``: comma-separated site
  lists; this module's site is ``gdp_replay``.

The problem's signature: q, k, v, a, b, A_log, dt_bias, state, ring_pool, s0,
ring, num_accepted -> out (see `problem_run`). ring_pool is a BF16 view of the
state pool's own storage (`gdp_replay.ring_pool_view`), so the rings sit where
the commit kernel and the next verify expect them.
"""

import atexit
import json
import os
import threading
import time
from collections import defaultdict
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.models.nemotron_shortcut.nvidia import gdp_recur, gdp_replay

logger = init_logger(__name__)

SITE = "gdp_replay"
H, DK, DV, NHH = 40, gdp_recur.HEAD_K, gdp_recur.HEAD_V, gdp_recur.NUM_HOUSEHOLDER

_DIR = os.environ.get("VLLM_NS_KF_CAPTURE_DIR") or None
_SITES_WRAP = set(filter(None, os.environ.get("VLLM_NS_KF_WRAP_SITES", "").split(","))) or None
_SITES_SAVE = set(filter(None, os.environ.get("VLLM_NS_KF_SAVE_SITES", "").split(","))) or None
_WRAP = os.environ.get("VLLM_NS_KF_WRAP", "0") == "1" and (_SITES_WRAP is None or SITE in _SITES_WRAP)
_SAVE_PER_KEY = int(os.environ.get("VLLM_NS_KF_SAVE_PER_KEY", "2"))
_SAVE_MAX = int(os.environ.get("VLLM_NS_KF_SAVE_MAX", "16"))
_SAVE_STATE_REQS = int(os.environ.get("VLLM_NS_KF_SAVE_STATE_REQS", "16"))
_SAVE_TRIGGER = os.environ.get("VLLM_NS_KF_SAVE_TRIGGER") or None
if _DIR is not None:
    os.makedirs(_DIR, exist_ok=True)

_lock = threading.Lock()
_state: dict[str, Any] = {
    "sigs": {},
    "counters": {"calls": 0, "calls_capturing": 0, "taken": 0, "taken_capturing": 0, "taken_eager": 0,
                 "declined": {}},
    "saved": defaultdict(int),
    "nsaved": 0,
    "last_dump": 0.0,
    "trigger_checked": 0.0,
    "trigger_on": False,
}


def enabled() -> bool:
    return _DIR is not None or _WRAP


def _meta(t: Any) -> Any:
    if isinstance(t, torch.Tensor):
        return {
            "shape": list(t.shape),
            "stride": list(t.stride()),
            "storage_offset": t.storage_offset(),
            "dtype": str(t.dtype).replace("torch.", ""),
            "contiguous": t.is_contiguous(),
            "align256": t.data_ptr() % 256 == 0,
            "align16": t.data_ptr() % 16 == 0,
        }
    return t


def _sig(meta: dict) -> str:
    def strip(m: Any) -> Any:
        if isinstance(m, dict) and "shape" in m:
            return (tuple(m["shape"]), tuple(m["stride"]), m["dtype"], m["storage_offset"] % 4096)
        if isinstance(m, dict):
            return tuple((k, strip(v)) for k, v in sorted(m.items()))
        return m

    return repr(strip(meta))


def _rank() -> str:
    try:
        import torch.distributed as dist

        if dist.is_initialized():
            return f"r{dist.get_rank()}"
    except Exception:  # noqa: BLE001
        pass
    return "r?"


def _dump(force: bool = False) -> None:
    now = time.time()
    if _DIR is None or (not force and now - _state["last_dump"] < 5.0):
        return
    _state["last_dump"] = now
    path = os.path.join(_DIR, f"calls_{SITE}.pid{os.getpid()}.json")
    with open(path + ".tmp", "w") as f:
        json.dump({"pid": os.getpid(), "rank": _rank(), "wrap": _WRAP, "time": now,
                   "counters": _state["counters"], "signatures": _state["sigs"]}, f, indent=1)
    os.replace(path + ".tmp", path)


atexit.register(lambda: _dump(True))


def _log_counters() -> None:
    c = _state["counters"]
    n = c["calls"]
    if n & (n - 1) == 0 or n % 65536 == 0:
        logger.info("NS KF %s: %s", SITE, json.dumps(c, sort_keys=True))


def _trigger_on() -> bool:
    if _SAVE_TRIGGER is None:
        return True
    now = time.time()
    if now - _state["trigger_checked"] >= 1.0:
        _state["trigger_checked"] = now
        _state["trigger_on"] = os.path.exists(_SAVE_TRIGGER)
    return _state["trigger_on"]


def _want_save(bucket: str, s0: torch.Tensor, ring: torch.Tensor, pool_size: int) -> bool:
    if _DIR is None or _state["nsaved"] >= _SAVE_MAX or not _trigger_on():
        return False
    if _SITES_SAVE is not None and SITE not in _SITES_SAVE:
        return False
    if _state["saved"][bucket] >= _SAVE_PER_KEY:
        return False
    # Warmup and dummy runs pass placeholder slot tables (no valid row, or one
    # slot for every row): not a real call, so not worth a save slot.
    sl = [int(i) for i in s0.tolist() if 0 <= i < pool_size]
    rl = [int(i) for i in ring.tolist() if 0 <= i < pool_size]
    if not sl or len(set(sl)) != len(sl) or len(set(rl)) != len(rl):
        return False
    _state["saved"][bucket] += 1
    _state["nsaved"] += 1
    return True


def decline(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, a: torch.Tensor, b: torch.Tensor,
            A_log: torch.Tensor, dt_bias: torch.Tensor, state: torch.Tensor, s0: torch.Tensor,
            ring: torch.Tensor, num_accepted: torch.Tensor, out: torch.Tensor) -> str | None:
    """Why the problem's entry point cannot take this call (None: it can). The
    checks are the problem definition's layouts."""
    if q.dim() != 4:
        return "q_dims"
    B, T = q.shape[0], q.shape[1]
    if B == 0:
        return "empty"
    if not 3 <= T <= 8:
        return "window"
    if tuple(q.shape) != (B, T, H, DK) or tuple(k.shape) != (B, T, NHH, H, DK) or \
            tuple(v.shape) != (B, T, NHH, H, DV):
        return "qkv_shape"
    if not (q.dtype == k.dtype == v.dtype == a.dtype == b.dtype == out.dtype == torch.bfloat16):
        return "dtype"
    rs = q.stride(1)
    if q.stride() != (T * rs, rs, DK, 1) or k.stride() != (T * rs, rs, H * DK, DK, 1) or \
            v.stride() != (T * rs, rs, H * DV, DV, 1) or rs % 8:
        return "qkv_stride"
    if q.data_ptr() % 16 or k.data_ptr() % 16 or v.data_ptr() % 16:
        return "qkv_align"
    ar = a.stride(1)
    if tuple(a.shape) != (B, T, H) or a.stride() != (T * ar, ar, 1):
        return "a_layout"
    br = b.stride(1)
    if tuple(b.shape) != (B, T, NHH, H) or b.stride() != (T * br, br, H, 1):
        return "b_layout"
    if A_log.dtype != torch.float32 or dt_bias.dtype != torch.float32 or tuple(A_log.shape) != (H,) or \
            tuple(dt_bias.shape) != (H,) or not A_log.is_contiguous() or not dt_bias.is_contiguous():
        return "gates"
    if state.dtype != torch.float32 or state.dim() != 4 or tuple(state.shape[1:]) != (H, DV, DK) or \
            state.stride()[1:] != (DV * DK, DK, 1) or state.data_ptr() % 16 or state.stride(0) % 4:
        return "state_layout"
    if not gdp_replay.supported(T - 1, H):
        return "ring_fit"
    for t in (s0, ring, num_accepted):
        if t.dtype != torch.int32 or tuple(t.shape) != (B,) or not t.is_contiguous():
            return "slot_tables"
    if tuple(out.shape) != (B, T, H, DV) or not out.is_contiguous():
        return "out_layout"
    return None


def problem_run(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, a: torch.Tensor, b: torch.Tensor,
                A_log: torch.Tensor, dt_bias: torch.Tensor, state: torch.Tensor, ring_pool: torch.Tensor,
                s0: torch.Tensor, ring: torch.Tensor, num_accepted: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """The problem's entry point (its baseline: the engine's replay verify).
    In place: out [B, T, H, 64]; state (rows s0: the state after window token
    0); ring_pool (rows ring: this window's drafts 1 .. T-1, raw)."""
    return gdp_replay.gdp_recur_replay(
        q=q, k=k, v=v, state=state, s0=s0, ring=ring, num_accepted=num_accepted, A_log=A_log, a=a,
        dt_bias=dt_bias, b=b, output=out, ring_pool=ring_pool,
    )


def call(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, a: torch.Tensor, b: torch.Tensor,
         A_log: torch.Tensor, dt_bias: torch.Tensor, state: torch.Tensor, s0: torch.Tensor,
         ring: torch.Tensor, num_accepted: torch.Tensor, out: torch.Tensor,
         ring_pool: torch.Tensor | None = None) -> torch.Tensor:
    """The GDP mixer's replay verify, through the hooks. ring_pool: the
    model-owned ring pool, if any (default: the rings in the state pool)."""
    if not enabled():
        return gdp_replay.gdp_recur_replay(
            q=q, k=k, v=v, state=state, s0=s0, ring=ring, num_accepted=num_accepted, A_log=A_log, a=a,
            dt_bias=dt_bias, b=b, output=out, ring_pool=ring_pool,
        )
    capturing = torch.cuda.is_current_stream_capturing()
    B, T = q.shape[0], q.shape[1]
    if ring_pool is None:
        ring_pool = gdp_replay.ring_pool_view(state, T - 1)
    with _lock:
        c = _state["counters"]
        c["calls"] += 1
        c["calls_capturing"] += int(capturing)
        meta = {"q": _meta(q), "k": _meta(k), "v": _meta(v), "a": _meta(a), "b": _meta(b), "A_log": _meta(A_log),
                "dt_bias": _meta(dt_bias), "state": _meta(state), "ring_pool": _meta(ring_pool), "s0": _meta(s0),
                "ring": _meta(ring), "num_accepted": _meta(num_accepted), "out": _meta(out), "B": B, "T": T}
        sigs = _state["sigs"]
        key = _sig(meta)
        e = sigs.setdefault(key, {"count": 0, "count_capturing": 0, "first": meta})
        e["count"] += 1
        e["count_capturing"] += int(capturing)
        reason = decline(q, k, v, a, b, A_log, dt_bias, state, s0, ring, num_accepted, out)
        take = _WRAP and reason is None
        if reason is not None:
            c["declined"][reason] = c["declined"].get(reason, 0) + 1
        elif take:
            c["taken"] += 1
            c["taken_capturing" if capturing else "taken_eager"] += 1
        bucket = f"b{1 << max(B - 1, 0).bit_length()}t{T}"
        save = (not capturing) and _want_save(bucket, s0, ring, state.shape[0])
        _log_counters()
    before = None
    if save:
        torch.cuda.synchronize()
        nreq = min(B, _SAVE_STATE_REQS)
        s0r = s0[:nreq].long().clamp(min=0)
        rr = ring[:nreq].long().clamp(min=0)
        before = {
            "q": q.cpu().clone(), "k": k.cpu().clone(), "v": v.cpu().clone(), "a": a.cpu().clone(),
            "b": b.cpu().clone(), "A_log": A_log.cpu().clone(), "dt_bias": dt_bias.cpu().clone(),
            "s0": s0.cpu().clone(), "ring": ring.cpu().clone(), "num_accepted": num_accepted.cpu().clone(),
            "state_s0_before": state[s0r].cpu().clone(), "ring_before": ring_pool[rr].cpu().clone(),
        }
    if take:
        problem_run(q, k, v, a, b, A_log, dt_bias, state, ring_pool, s0, ring, num_accepted, out)
    else:
        gdp_replay.gdp_recur_replay(
            q=q, k=k, v=v, state=state, s0=s0, ring=ring, num_accepted=num_accepted, A_log=A_log, a=a,
            dt_bias=dt_bias, b=b, output=out, ring_pool=ring_pool,
        )
    if save:
        torch.cuda.synchronize()
        payload = {
            **before, "out": out.cpu().clone(), "state_s0_after": state[s0r].cpu().clone(),
            "ring_after": ring_pool[rr].cpu().clone(), "meta": meta, "state_reqs": nreq,
            "pool_size": state.shape[0], "taken": take,
        }
        torch.save(payload, os.path.join(_DIR, f"{SITE}.{bucket}.{_state['saved'][bucket]}.pid{os.getpid()}.pt"))
    with _lock:
        _dump()
    return out

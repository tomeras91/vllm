# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""C=1 drafter trims and the per-step trace.

- VLLM_NS_MTP_EH_GATHER (mtp.py): the MTP block's eh_proj column gather over
  the custom all-gather must give the bytes of ColumnParallelLinear's own
  gather (NCCL all_gather on the last dim), eager and replayed in a CUDA graph.
  Four GPUs.
- VLLM_NS_DRAFT_MAP_ROWS (spec_decode): mapping only the first rows of the
  block table must write the bytes the full mapping writes into those rows.
- VLLM_NS_STEP_TRACE_DIR (step_trace.py): one line per step, ordered points,
  GPU times present. One GPU.
- VLLM_NS_GDP_INPROJ_VIEW (gdp.py, nvfp4 cute-dsl linear): a layer that opts
  in gets the N-padded GEMM output's unpadded columns as a view (padded row
  stride, same values); other layers keep the dense copy. The mixer's verify
  over such views is checked bitwise in test_gdp_kernels.py. CPU.

Run directly (`python tests/models/nemotron_shortcut/test_c1inc4.py`) or with
pytest.
"""

import json
import os
import socket
import tempfile
from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp

WORLD = 4
HIDDEN = 5632
# Drafter rows at C=1 (pass 0 with K=4 is 5 rows, passes 1.. are 1 row), small
# batches, and graph-padded sizes.
ROWS = (1, 2, 4, 5, 6, 8, 16, 32)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


def _gather_worker(rank: int, port: int, results) -> None:
    torch.cuda.set_device(rank)
    os.environ["VLLM_NS_PATH_COUNTERS"] = "1"
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        ensure_model_parallel_initialized,
        get_tp_group,
        graph_capture,
        init_distributed_environment,
    )
    from vllm.models.nemotron_shortcut.nvidia import mtp, path_counters

    out: dict[str, object] = {}
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=WORLD,
            rank=rank,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            local_rank=rank,
            backend="nccl",
        )
        ensure_model_parallel_initialized(WORLD, 1)
        mtp._register_gather_op()
        device = torch.device("cuda", rank)
        cols = HIDDEN // WORLD
        comm = get_tp_group().device_communicator
        for rows in ROWS:
            g = torch.Generator(device=device).manual_seed(100 * rank + rows)
            x = torch.randn(rows, cols, generator=g, device=device).to(torch.bfloat16)
            x[:, :8] = -0.0  # signed zeros must survive the gather
            ref = comm.all_gather(x, -1)
            got = torch.ops.vllm.nemotron_shortcut_mtp_gather_cols(x)
            torch.cuda.synchronize()
            out[f"rows{rows}"] = bool(
                got.shape == ref.shape and torch.equal(_bits(got), _bits(ref))
            )
        # Replayed in a CUDA graph, as the drafter's graphs run it.
        rows = 5
        x = torch.randn(rows, cols, device=device).to(torch.bfloat16)
        torch.cuda.synchronize()
        with graph_capture(device=device) as ctx:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=ctx.stream):
                got = torch.ops.vllm.nemotron_shortcut_mtp_gather_cols(x)
        ok = True
        for i in range(4):
            x.copy_(torch.full_like(x, float(rank * 10 + i)))
            ref = comm.all_gather(x, -1)
            graph.replay()
            torch.cuda.synchronize()
            ok &= torch.equal(_bits(got), _bits(ref))
        out["graph_rows5"] = bool(ok)
        out["counters"] = dict(path_counters.STATS)
        torch.distributed.barrier(group=get_tp_group().cpu_group)
    results[rank] = out


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_gather_checks() -> dict:
    ctx = mp.get_context("spawn")
    manager = ctx.Manager()
    results = manager.dict()
    port = _free_port()
    procs = [
        ctx.Process(target=_gather_worker, args=(r, port, results))
        for r in range(WORLD)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    assert all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs]
    return dict(results)


def gather_failures(results: dict) -> list[str]:
    bad = []
    for rank, out in results.items():
        for key, v in out.items():
            if key != "counters" and not v:
                bad.append(f"rank{rank} {key}")
        counters = out["counters"]
        if not any(k.startswith("mtp_eh_gather.custom") for k in counters):
            bad.append(f"rank{rank}: custom all-gather never taken {counters}")
    return bad


def run_map_rows_checks(device: str = "cuda") -> dict:
    """AttentionGroup.map_to_kernel_block_table on the first rows writes the
    bytes the full mapping writes there."""
    from vllm.v1.worker.utils import AttentionGroup

    out = {}
    max_reqs, cols, bpk = 512, 64, 4
    table = torch.randint(0, 1 << 20, (max_reqs, cols), dtype=torch.int32, device=device)

    def group():
        return SimpleNamespace(
            kernel_block_size=16,
            kv_cache_spec=SimpleNamespace(block_size=16 * bpk),
            kernel_block_table=torch.full(
                (1, max_reqs, cols * bpk), -7, dtype=torch.int32, device=device
            ),
            kernel_block_offsets=torch.arange(bpk, dtype=torch.int32, device=device),
            kernel_block_stride=None,
        )

    full = group()
    AttentionGroup.map_to_kernel_block_table(full, table)
    for n in (1, 2, 5, 8, 512):
        part = group()
        AttentionGroup.map_to_kernel_block_table(part, table[:n])
        out[f"rows{n}"] = bool(
            torch.equal(part.kernel_block_table[0, :n], full.kernel_block_table[0, :n])
            and bool((part.kernel_block_table[0, n:] == -7).all())
        )
    return out


def run_graph_map_rows_checks() -> dict:
    from vllm import envs
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.spec_decode.autoregressive import speculator
    from vllm.config.compilation import CUDAGraphMode

    out = {}
    full = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=8, num_reqs=8)
    piece = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.PIECEWISE, num_tokens=8, num_reqs=None
    )
    saved = os.environ.get("VLLM_NS_DRAFT_MAP_ROWS")
    try:
        os.environ["VLLM_NS_DRAFT_MAP_ROWS"] = "0"
        envs.disable_envs_cache()
        out["off_full_none"] = speculator._graph_map_rows(full) is None
        os.environ["VLLM_NS_DRAFT_MAP_ROWS"] = "1"
        out["on_full_8"] = speculator._graph_map_rows(full) == 8
        out["on_piecewise_none"] = speculator._graph_map_rows(piece) is None
    finally:
        if saved is None:
            os.environ.pop("VLLM_NS_DRAFT_MAP_ROWS", None)
        else:
            os.environ["VLLM_NS_DRAFT_MAP_ROWS"] = saved
    return out


def run_step_trace_checks() -> dict:
    from vllm.v1.worker.gpu.step_trace import POINTS, StepTrace

    out = {}
    directory = tempfile.mkdtemp(prefix="step_trace_test_")
    trace = StepTrace(directory)
    a = torch.randn(2048, 2048, device="cuda")
    steps = 10
    for k in range(steps):
        trace.begin()
        trace.mark("g0", 5, True)
        for _ in range(4):
            a = (a @ a).tanh_()
        trace.mark("g1")
        trace.mark("s0")
        trace.mark("d0")
        a = (a @ a).tanh_()
        trace.mark("d1")
        trace.mark("s1")
    trace.begin()
    trace.mark("g0", 5, True)
    torch.cuda.synchronize()
    trace.begin()  # resolves the last full step
    trace.flush()
    files = os.listdir(directory)
    out["one_file"] = len(files) == 1
    lines = [json.loads(s) for s in open(os.path.join(directory, files[0]))]
    out["steps"] = [r["k"] for r in lines] == list(range(steps))
    ok_order = ok_gpu = True
    for r in lines:
        t = r["t"]
        ok_order &= all(t[i] <= t[i + 1] for i in range(len(POINTS) - 1))
        g = r["gpu_ms"]
        ok_gpu &= all(g.get(name, -1) >= 0 for name in ("main", "post", "draft", "period"))
        ok_gpu &= g["period"] + 1e-3 >= g["main"] + g["post"] + g["draft"]
        ok_gpu &= r["n"] == 5 and r["full"] is True
    out["ordered"] = bool(ok_order)
    out["gpu_ms"] = bool(ok_gpu)
    return out


def run_inproj_view_checks() -> dict:
    from vllm.model_executor.kernels.linear.nvfp4 import flashinfer as fi_linear

    rows, n, n_pad, k = 5, 7720, 7744, 64
    gemm_out = torch.randn(rows, n_pad).bfloat16()
    qa = SimpleNamespace(
        data=torch.zeros(rows, k // 2, dtype=torch.uint8),
        scale=None,
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size([rows, k]),
    )
    kernel = object.__new__(fi_linear.FlashInferCuteDslNvFp4LinearKernel)
    kernel.prepare_input = lambda layer, x: qa
    saved = fi_linear.flashinfer_scaled_fp4_mm
    fi_linear.flashinfer_scaled_fp4_mm = lambda *args, **kwargs: gemm_out
    try:
        res = {}
        for opt_in in (False, True):
            layer = SimpleNamespace(
                output_size_per_partition=n,
                weight=None,
                weight_scale=None,
                alpha=None,
                nvfp4_strided_output=opt_in,
            )
            out = kernel.apply_weights(layer, None)
            tag = "view" if opt_in else "dense"
            res[f"{tag}.values"] = torch.equal(out, gemm_out[:, :n])
            res[f"{tag}.stride"] = out.stride() == ((n_pad, 1) if opt_in else (n, 1))
            res[f"{tag}.shares_gemm_out"] = (
                out.data_ptr() == gemm_out.data_ptr()
            ) == opt_in
        layer = SimpleNamespace(output_size_per_partition=n, weight=None,
                                weight_scale=None, alpha=None)
        res["no_attr.dense"] = kernel.apply_weights(layer, None).is_contiguous()
    finally:
        fi_linear.flashinfer_scaled_fp4_mm = saved
    return res


_needs4 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < WORLD,
    reason=f"needs {WORLD} GPUs",
)
_needs1 = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@_needs4
def test_mtp_eh_gather_bitwise():
    bad = gather_failures(run_gather_checks())
    assert not bad, bad


@_needs1
def test_map_rows_prefix_bitwise():
    d = run_map_rows_checks()
    assert all(d.values()), d


def test_graph_map_rows_flag():
    d = run_graph_map_rows_checks()
    assert all(d.values()), d


@_needs1
def test_step_trace_lines():
    d = run_step_trace_checks()
    assert all(d.values()), d


def test_inproj_view_opt_in():
    d = run_inproj_view_checks()
    assert all(d.values()), d


if __name__ == "__main__":
    res = {
        "map_rows": run_map_rows_checks(),
        "graph_map_rows": run_graph_map_rows_checks(),
        "step_trace": run_step_trace_checks(),
        "inproj_view": run_inproj_view_checks(),
    }
    for k, v in res.items():
        print(k, v)
    gather = run_gather_checks()
    for rank in sorted(gather):
        print("gather rank", rank, gather[rank])
    bad = [f"{k}.{kk}" for k, v in res.items() for kk, vv in v.items() if not vv]
    bad += gather_failures(gather)
    print("FAILURES" if bad else "ALL OK", bad)

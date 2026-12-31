# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_NS_MOE_AR_MERGE (moe/ar_merge.py): one all-reduce of the routed latent
and shared partial outputs must give the bytes the two separate all-reduces
give, and the shared down projection's CuTe-DSL GEMM must write the bytes into
a buffer view that it returns as a new tensor.

GPU only: four GPUs on one NVLink domain (FlashInfer's MNNVL all-reduce) for
the all-reduce checks, one GPU for the GEMM check. Run directly
(`python tests/models/nemotron_shortcut/test_moe_ar_merge.py`) or with pytest.
"""

import os
import socket

import pytest
import torch
import torch.multiprocessing as mp

LATENT = 1536
HIDDEN = 5632
SHARED_K = 7168 // 4  # the shared experts' intermediate size per TP-4 rank
WORLD = 4
# Token counts: C=1 with MTP (1 + K), small batches, and both sides of the
# one-shot bound of the merged buffer (18 tokens at these widths).
TOKENS = (1, 2, 4, 5, 6, 8, 12, 16, 18, 19, 24)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


def _partials(rank: int, num_tokens: int, device) -> tuple[torch.Tensor, ...]:
    g = torch.Generator(device=device).manual_seed(1000 * rank + num_tokens)

    def rn(*shape, scale):
        return (torch.randn(*shape, generator=g, device=device) * scale).to(
            torch.bfloat16
        )

    latent = rn(num_tokens, LATENT, scale=3.0)
    shared = rn(num_tokens, HIDDEN, scale=0.5)
    # Mixed magnitudes (rounding of the FP32 sum), exact negative zeros (the
    # Lamport sanitization) and cancellations across ranks.
    latent[:, :64] *= 1e-3
    shared[:, 64:128] *= 300.0
    latent[:, 128:160] = -0.0
    shared[:, 160:192] = (-1.0) ** rank * 1.5
    return latent, shared


def _model_sum(gathered: list[torch.Tensor]) -> torch.Tensor:
    """FP32 sum in rank order with -0 read as +0, rounded once: the one-shot
    kernel's per-element arithmetic."""
    acc = torch.zeros_like(gathered[0], dtype=torch.float32)
    for t in gathered:
        x = t.float()
        acc = acc + torch.where(x == 0, torch.zeros_like(x), x)
    return acc.to(torch.bfloat16)


def _worker(rank: int, port: int, results) -> None:
    os.environ.setdefault("VLLM_ALLREDUCE_USE_FLASHINFER", "1")
    torch.cuda.set_device(rank)
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm.distributed.parallel_state import (
        ensure_model_parallel_initialized,
        get_tp_group,
        init_distributed_environment,
    )
    from vllm.models.nemotron_shortcut.nvidia.moe import ar_merge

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
        device = torch.device("cuda", rank)
        cpu_group = get_tp_group().cpu_group
        for T in TOKENS:
            latent, shared = _partials(rank, T, device)
            # Stock: two all-reduces.
            ref_latent = tensor_model_parallel_all_reduce(latent.clone())
            ref_shared = tensor_model_parallel_all_reduce(shared.clone())
            # Merged: one buffer, garbage in the padding tail.
            buf = ar_merge.buffer(T, LATENT, HIDDEN, latent)
            buf.fill_(float("nan"))
            ar_merge.latent_view(buf, T, LATENT).copy_(latent)
            ar_merge.shared_view(buf, T, LATENT, HIDDEN).copy_(shared)
            view = buf.view(-1, HIDDEN)
            oneshot = ar_merge.oneshot_ok(view)
            red = tensor_model_parallel_all_reduce(view).view(-1)
            got_latent = ar_merge.latent_view(red, T, LATENT)
            got_shared = ar_merge.shared_view(red, T, LATENT, HIDDEN)
            # The model of the kernel's arithmetic, from the gathered inputs.
            lat_all = [torch.empty_like(latent) for _ in range(WORLD)]
            sh_all = [torch.empty_like(shared) for _ in range(WORLD)]
            torch.distributed.all_gather(lat_all, latent, group=get_tp_group().device_group)
            torch.distributed.all_gather(sh_all, shared, group=get_tp_group().device_group)
            torch.cuda.synchronize()
            out[f"T{T}"] = {
                "oneshot": oneshot,
                "expect_oneshot": ar_merge.rows(T, LATENT, HIDDEN) * HIDDEN * WORLD * 2
                <= 1 << 20,
                # Both stock reductions one-shot (the shared one is the larger).
                "stock_oneshot": T * HIDDEN * WORLD * 2 <= 1 << 20,
                "merged_eq_stock": bool(
                    torch.equal(_bits(got_latent), _bits(ref_latent))
                    and torch.equal(_bits(got_shared), _bits(ref_shared))
                ),
                "stock_eq_model": bool(
                    torch.equal(_bits(ref_latent), _bits(_model_sum(lat_all)))
                    and torch.equal(_bits(ref_shared), _bits(_model_sum(sh_all)))
                ),
            }
        # The merged all-reduce replayed in a CUDA graph (as the engine runs it).
        from vllm.distributed.parallel_state import graph_capture

        T = 5
        latent, shared = _partials(rank, T, device)
        ref_latent = tensor_model_parallel_all_reduce(latent.clone())
        ref_shared = tensor_model_parallel_all_reduce(shared.clone())
        buf = ar_merge.buffer(T, LATENT, HIDDEN, latent)
        ar_merge.latent_view(buf, T, LATENT).copy_(latent)
        ar_merge.shared_view(buf, T, LATENT, HIDDEN).copy_(shared)
        torch.cuda.synchronize()
        with graph_capture(device=device) as ctx:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=ctx.stream):
                red = tensor_model_parallel_all_reduce(buf.view(-1, HIDDEN)).view(-1)
        ok = True
        for _ in range(5):
            graph.replay()
            torch.cuda.synchronize()
            ok &= torch.equal(
                _bits(ar_merge.latent_view(red, T, LATENT)), _bits(ref_latent)
            ) and torch.equal(
                _bits(ar_merge.shared_view(red, T, LATENT, HIDDEN)), _bits(ref_shared)
            )
        out["graph_T5_merged_eq_stock"] = bool(ok)
        torch.distributed.barrier(group=cpu_group)
    results[rank] = out


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_all_reduce_checks() -> dict:
    ctx = mp.get_context("spawn")
    manager = ctx.Manager()
    results = manager.dict()
    port = _free_port()
    procs = [ctx.Process(target=_worker, args=(r, port, results)) for r in range(WORLD)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    assert all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs]
    return dict(results)


def all_reduce_failures(results: dict) -> list[str]:
    bad = []
    for rank, out in results.items():
        for key, v in out.items():
            if isinstance(v, dict):
                if v["oneshot"] != v["expect_oneshot"]:
                    bad.append(f"rank{rank} {key}: oneshot {v['oneshot']}")
                if v["stock_oneshot"] and not v["stock_eq_model"]:
                    bad.append(f"rank{rank} {key}: stock != FP32 rank-order model")
                if v["expect_oneshot"] and not v["merged_eq_stock"]:
                    bad.append(f"rank{rank} {key}: merged != stock")
            elif not v:
                bad.append(f"rank{rank} {key}")
    return bad


def run_gemm_checks(device="cuda") -> dict:
    """mm_fp4(backend="cute-dsl") into a view of a larger buffer at the shared
    part's offset == the projection's own call (vLLM's flashinfer_scaled_fp4_mm)."""
    from flashinfer import mm_fp4

    from vllm import _custom_ops as ops
    from vllm.models.nemotron_shortcut.nvidia.moe import ar_merge
    from vllm.utils.flashinfer import flashinfer_scaled_fp4_mm

    out = {}
    g = torch.Generator(device=device).manual_seed(7)
    w = (torch.randn(HIDDEN, SHARED_K, generator=g, device=device) * 0.05).to(
        torch.bfloat16
    )
    w_gs = torch.tensor(448.0 * 6 / w.float().abs().max().item(), device=device)
    wq, wsf = ops.scaled_fp4_quant(w, w_gs, is_sf_swizzled_layout=True)
    for T in TOKENS:
        x = (torch.randn(T, SHARED_K, generator=g, device=device) * 2).to(
            torch.bfloat16
        )
        x_gs = torch.tensor(448.0 * 6 / x.float().abs().max().item(), device=device)
        xq, xsf = ops.scaled_fp4_quant(x, x_gs, is_sf_swizzled_layout=True)
        alpha = (1.0 / (x_gs * w_gs)).reshape(1).float()
        ref = flashinfer_scaled_fp4_mm(
            xq, wq, xsf, wsf, alpha, torch.bfloat16, backend="cute-dsl"
        )
        buf = ar_merge.buffer(T, LATENT, HIDDEN, x)
        view = ar_merge.shared_view(buf, T, LATENT, HIDDEN)
        mm_fp4(
            xq,
            wq.t(),
            xsf,
            wsf.t(),
            alpha,
            torch.bfloat16,
            out=view,
            block_size=16,
            use_8x4_sf_layout=False,
            backend="cute-dsl",
            use_nvfp4=True,
        )
        torch.cuda.synchronize()
        out[f"gemm T{T}"] = bool(torch.equal(_bits(view), _bits(ref)))
    return out


_needs = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < WORLD,
    reason=f"needs {WORLD} GPUs",
)


@_needs
def test_merged_all_reduce_bitwise():
    bad = all_reduce_failures(run_all_reduce_checks())
    assert not bad, bad


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_shared_down_gemm_into_view_bitwise():
    d = run_gemm_checks()
    assert all(d.values()), d


if __name__ == "__main__":
    gemm = run_gemm_checks()
    print("gemm", gemm)
    res = run_all_reduce_checks()
    for rank in sorted(res):
        print("rank", rank, res[rank])
    bad = all_reduce_failures(res) + [k for k, v in gemm.items() if not v]
    print("FAILURES" if bad else "ALL OK", bad)

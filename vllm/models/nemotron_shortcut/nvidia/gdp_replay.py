# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deferred-commit ("replay") state contract for the GDP MTP verify.

Today's verify (gdp_recur.py) writes the FP32 recurrent state after every
window token into its own slot, so that rolling back a rejected draft is a
slot choice: one state read and W = K + 1 state writes per request and layer.
The replay contract keeps one state per request instead, plus the raw inputs
of the window's drafts, and commits the accepted drafts lazily:

* The verify reads the state from the running slot s_0 (the state after the
  previous window's first token, which is always accepted), replays the
  previous window's accepted drafts 1 .. a-1 from a ring of their raw inputs
  (BF16 post-conv k / v and the a / b gate inputs, as that window read them),
  runs the new window, writes the state after the new window's first token
  back to s_0 and stores the new drafts' raw inputs in the ring. One state read
  and one state write per request and layer.
* Each replayed token runs the same per-token code as the window does
  (gdp_recur's lane-owns-rows body with the same lane width), so every state
  and output is bit-identical to the snapshot contract's.
* The ring lives in the state region of the last speculative slot s_K, which
  nothing else writes under this contract. One CTA owns all 64 rows of a
  (request, head): it stages the ring entries it replays before it overwrites
  them, so the ring needs no double buffer.

The prefix-cache (align mode) lifecycle needs two hooks, run by the model
runner when VLLM_MAMBA_DEFERRED_COMMIT=1 (see `GdpReplay.precopy` and
`GdpReplay.postprocess`); its generic copies then skip the temporal state
(conv states keep their generic offset copies):

* precopy (before the forward): a request whose running block changes with
  accepted drafts pending gets its new running state replayed from the old
  running block and the ring, which stays in place (the old s_K becomes the
  new s_{K-1}). The runner then resets num_accepted to 1, as it does today.
* postprocess (after sampling): the state at a crossed block boundary, which
  prefix caching stores, is replayed from s_0 and the ring into the boundary
  block (in place when it is s_0 itself; the runner then resets num_accepted
  to 1 and shifts the conv state, as it does today).

Only these canonical states (prefill states, block-boundary states) are ever
cached or resumed from; the live s_0 + ring pair never leaves the request, so
finish and preemption need no flush.

Ring pool (VLLM_NS_GDP_RING_POOL=1, on top of VLLM_MAMBA_DEFERRED_COMMIT=1):
the rings live in a model-owned pool with one row per request slot (the
runner's persistent request-state index, < max_num_seqs) instead of the last
speculative slot, so the GDP state groups reserve no speculative blocks at all
(`get_mamba_num_speculative_blocks` returns 0): every running request pins
1 state block per group instead of 1 + K. The verify reads s_0 from the
running column and the ring from the request's row; the commit hooks read the
same row. The ring never moves with the running block, and nothing else writes
it. The arithmetic is unchanged, so every output and state stays bit-identical.
"""

import ctypes
import os

import torch

from vllm.logger import init_logger
from vllm.models.nemotron_shortcut.nvidia import gdp_recur, path_counters

logger = init_logger(__name__)

ENV_FLAG = "VLLM_MAMBA_DEFERRED_COMMIT"


def enabled() -> bool:
    """Whether the runner installs the deferred-commit hooks (default off)."""
    return os.environ.get(ENV_FLAG, "0") == "1"


RING_POOL_FLAG = "VLLM_NS_GDP_RING_POOL"


def ring_pool_requested() -> bool:
    """Whether the rings go to a model-owned pool (default off; needs the
    deferred-commit hooks)."""
    return enabled() and os.environ.get(RING_POOL_FLAG, "0") == "1"


def ring_pool_applies(vllm_config) -> bool:
    """Whether this engine runs the replay contract with its rings in a
    model-owned pool, so that the GDP state groups reserve no speculative
    blocks. A pure function of the environment and the config, so that the
    block allocator, the metadata builders and the model agree.

    Needs the align-mode prefix-cache hooks (prefix caching on), an MTP window
    of K >= 2 drafts (the replay kernels' range), no ReplaySSM or RecoverSSM,
    and a Nemotron Shortcut model. The GDP mixer raises at construction if
    this holds but its verify cannot run the replay contract."""
    if not ring_pool_requested():
        return False
    cache = vllm_config.cache_config
    model = vllm_config.model_config
    archs = list(getattr(model, "architectures", None) or []) if model is not None else []
    return (
        bool(cache.enable_prefix_caching)
        and not getattr(cache, "use_replayssm", False)
        and not getattr(cache, "use_kda_recoverssm", False)
        and vllm_config.num_spec_tokens_for_verification >= 2
        and any(a.startswith(("Nemotron4", "NemotronShortcut")) for a in archs)
    )


def alloc_ring_pool(rows: int, num_spec: int, heads: int, device: torch.device) -> torch.Tensor:
    """One layer's rings: BF16 [rows, K, H, RING_ENTRY], a dense row per
    request slot. Allocated with the model (before the KV cache is sized), so
    the pool's memory comes out of the KV budget like any other buffer."""
    return torch.zeros(
        (rows, num_spec, heads, RING_ENTRY), dtype=torch.bfloat16, device=device
    )


# One ring entry per (draft, head), in BF16 elements: k [3][128], v [3][64],
# b [3], a, padded to 16 bytes.
RING_K = 0
RING_V = gdp_recur.NUM_HOUSEHOLDER * gdp_recur.HEAD_K
RING_B = RING_V + gdp_recur.NUM_HOUSEHOLDER * gdp_recur.HEAD_V
RING_A = RING_B + gdp_recur.NUM_HOUSEHOLDER
RING_ENTRY = (RING_A + 1 + 7) // 8 * 8  # 584 elements, 1168 bytes


def ring_bytes(num_spec: int, heads: int) -> int:
    """Bytes of one layer's ring: the drafts of one window."""
    return num_spec * heads * RING_ENTRY * 2


_RING_VIEWS: dict = {}


def ring_pool_view(state: torch.Tensor, num_spec: int) -> torch.Tensor:
    """The rings as a BF16 view [P, K, H, RING_ENTRY] of the state pool's own
    storage: slot p's ring starts at its state region (state[p, 0, 0, 0]), with
    the pool's slot stride. Cached per pool view (the pools are allocated once)."""
    key = (state.data_ptr(), tuple(state.shape), tuple(state.stride()), num_spec)
    view = _RING_VIEWS.get(key)
    if view is None:
        P, H = state.shape[0], state.shape[1]
        assert state.stride(-1) == 1
        view = state.view(torch.bfloat16).as_strided(
            (P, num_spec, H, RING_ENTRY), (2 * state.stride(0), H * RING_ENTRY, RING_ENTRY, 1)
        )
        _RING_VIEWS[key] = view
    return view


_REPLAY_SRC = gdp_recur.CUDA_HEADER + r"""
#define NRV ((T_STEPS > 1 ? T_STEPS - 1 : 1) * NHH)
#define RING_V_OFF """ + str(RING_V) + r"""
#define RING_B_OFF """ + str(RING_B) + r"""
#define RING_A_OFF """ + str(RING_A) + r"""
#define RING_ENTRY """ + str(RING_ENTRY) + r"""
#define DV 64
// DENSE_OUT (a kernel-problem variant, not used by the engine): the committed
// state and the ring go to dense outputs state_w[n] / ring_w[n] instead of the
// pools; the pools are only read. Skipped rows and the ring entries' unused
// elements get zeros there.
#ifndef DENSE_OUT
#define DENSE_OUT 0
#endif

// L2-normalize one 128-wide vector per warp, op for op gdp_recur's projection
// staging: lane `lane` holds elements lane*4 .. lane*4+3.
__device__ __forceinline__ void norm_vec(uint2 raw, float scale, bool scaled, float* dst, int lane) {
  const float x0 = bf_lo(raw.x), x1 = bf_hi(raw.x), x2 = bf_lo(raw.y), x3 = bf_hi(raw.y);
  const float2 sq = ffma2(make_float2(x2, x3), make_float2(x2, x3),
                          ffma2(make_float2(x0, x1), make_float2(x0, x1), make_float2(0.0f, 0.0f)));
  float ss = sq.x + sq.y;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  float nrm = rsqrtf(ss + 1e-6f);
  if (scaled) nrm = nrm * scale;
  *reinterpret_cast<float4*>(dst + lane * 4) = make_float4(x0 * nrm, x1 * nrm, x2 * nrm, x3 * nrm);
}
__device__ __forceinline__ float beta_gate(u16 braw) { return 1.0f / (1.0f + expf(-bf_lo(braw))); }
__device__ __forceinline__ float decay_gate(u16 araw, float dtb, float a_log) {
  const float x = bf_lo(araw) + dtb;
  const float sp = x <= 20.0f ? log1pf(expf(x)) : x;
  return expf((-expf(a_log)) * sp);
}

// One token of the recurrence on this thread's rows: gdp_recur's loop body.
// kv: the token's NHH normalized keys [NHH][DK]; vv: its values [NHH][64]
// (rows of this CTA); bb: its NHH betas; alpha: its decay.
#define TOKEN_STEP(kv, vv, bb, alpha)                                              \
  do {                                                                                \
    const float2 al = make_float2((alpha), (alpha));                               \
    _Pragma("unroll") for (int i = 0; i < RPL; ++i)                                \
    _Pragma("unroll") for (int c = 0; c < NPR; ++c) S[i][c] = fmul2(S[i][c], al);  \
    _Pragma("unroll") for (int j = 0; j < NHH; ++j) {                              \
      float2 kk[NPR];                                                              \
      _Pragma("unroll") for (int c = 0; c < NCH; ++c) {                            \
        const float4 x = *reinterpret_cast<const float4*>(&(kv)[j][u * 4 + 4 * LANES * c]); \
        kk[2 * c] = make_float2(x.x, x.y);                                         \
        kk[2 * c + 1] = make_float2(x.z, x.w);                                     \
      }                                                                            \
      const float beta = (bb)[j];                                                  \
      float dot[RPL];                                                              \
      _Pragma("unroll") for (int i = 0; i < RPL; ++i) {                            \
        float2 a0 = make_float2(0.0f, 0.0f);                                       \
        _Pragma("unroll") for (int c = 0; c < NPR; ++c) a0 = ffma2(S[i][c], kk[c], a0); \
        dot[i] = a0.x + a0.y;                                                      \
      }                                                                            \
      _Pragma("unroll") for (int off = 1; off < LANES; off <<= 1)                  \
      _Pragma("unroll") for (int i = 0; i < RPL; ++i) dot[i] += __shfl_xor_sync(0xffffffffu, dot[i], off); \
      _Pragma("unroll") for (int i = 0; i < RPL; ++i) {                            \
        const float cf = ((vv)[j][row + i * row_step] - dot[i]) * beta;            \
        const float2 cf2 = make_float2(cf, cf);                                    \
        _Pragma("unroll") for (int c = 0; c < NPR; ++c) S[i][c] = ffma2(kk[c], cf2, S[i][c]); \
      }                                                                            \
    }                                                                              \
  } while (0)

#define LOAD_STATE(sp)                                                             \
  do {                                                                                \
    _Pragma("unroll") for (int i = 0; i < RPL; ++i)                                \
    _Pragma("unroll") for (int c = 0; c < NCH; ++c) {                              \
      const float4 x = *reinterpret_cast<const float4*>((sp) + i * row_step * ss_v + c * 4 * LANES); \
      S[i][2 * c] = make_float2(x.x, x.y);                                         \
      S[i][2 * c + 1] = make_float2(x.z, x.w);                                     \
    }                                                                              \
  } while (0)

#define STORE_STATE(dp)                                                            \
  do {                                                                                \
    _Pragma("unroll") for (int p = 0; p < RPL * NCH; ++p) {                        \
      const int i = striped ? p % RPL : p / NCH;                                   \
      const int c = striped ? p / RPL : p % NCH;                                   \
      *reinterpret_cast<float4*>((dp) + i * row_step * ss_v + c * 4 * LANES) =     \
          make_float4(S[i][2 * c].x, S[i][2 * c].y, S[i][2 * c + 1].x, S[i][2 * c + 1].y); \
    }                                                                              \
  } while (0)

// Stage `nrep` ring tokens of head h into the replay buffers (all threads).
#define STAGE_RING(ring, nrep, h, heads, a_log, dtb)                               \
  do {                                                                                \
    const int nvr = (nrep) * NHH;                                                  \
    for (int vec = warp; vec < nvr; vec += NWARPS) {                               \
      const int t = vec / NHH, j = vec - t * NHH;                                  \
      const uint2 x = *reinterpret_cast<const uint2*>(                             \
          (ring) + ((long long)t * (heads) + (h)) * RING_ENTRY + j * DK + lane * 4); \
      norm_vec(x, 1.0f, false, &sKr[vec][0], lane);                                \
    }                                                                              \
    for (int idx = tid; idx < nvr * DV; idx += THREADS) {                          \
      const int vec = idx / DV, rr = idx - vec * DV;                               \
      const int t = vec / NHH, j = vec - t * NHH;                                  \
      sVr[vec][rr] = __uint_as_float(                                              \
          (u32)(ring)[((long long)t * (heads) + (h)) * RING_ENTRY + RING_V_OFF + j * DV + rr] << 16); \
    }                                                                              \
    for (int idx = tid; idx < nvr; idx += THREADS) {                               \
      const int t = idx / NHH, j = idx - t * NHH;                                  \
      sBetar[idx] = beta_gate((ring)[((long long)t * (heads) + (h)) * RING_ENTRY + RING_B_OFF + j]); \
    }                                                                              \
    for (int t = tid; t < (nrep); t += THREADS)                                    \
      sAlphar[t] = decay_gate((ring)[((long long)t * (heads) + (h)) * RING_ENTRY + RING_A_OFF], (dtb), (a_log)); \
  } while (0)

// The verify under the replay contract. One CTA = all 64 state rows of one
// (batch row, head); thread layout, staging and the per-token body are
// gdp_recur's (ROWS_PER_CTA = 64). Per row n: read the state from s0[n], replay
// num_accepted[n] - 1 drafts from the ring in ring_pool slot ring[n] (in the
// engine a BF16 view of the state pool's own storage, so a slot's ring sits at
// the start of its state region; sr_p: slot stride in BF16), run the window,
// write the state after the window's first token to s0[n] and the window's
// drafts 1 .. T-1 to the ring. A row whose s0 slot is out of range is skipped
// (zero outputs, no state or ring writes).
// The snapshot verify's launch bounds, except: VLLM_GDP_REPLAY_MAX_REGS sets a
// register cap (a tuning knob: the replay keeps a few more registers live than
// the snapshot verify), and the 128-thread T=4 tile is held to 128 registers,
// where it fits without spills like the snapshot verify's.
#if defined(REPLAY_MIN_BLOCKS)
#define REPLAY_LAUNCH_BOUNDS __launch_bounds__(THREADS, REPLAY_MIN_BLOCKS)
#elif T_STEPS == 4 && RPL == 4 && LANES == 8 && __CUDACC_VER_MAJOR__ == 13 && \
    __CUDACC_VER_MINOR__ == 0
#define REPLAY_LAUNCH_BOUNDS __launch_bounds__(THREADS, 4)
#else
#define REPLAY_LAUNCH_BOUNDS GDP_LAUNCH_BOUNDS
#endif
extern "C" __global__ void REPLAY_LAUNCH_BOUNDS nemotron_shortcut_gdp_recur_replay(
    const u16* __restrict__ q, const u16* __restrict__ k, const u16* __restrict__ v,
    const u16* __restrict__ a, const u16* __restrict__ b,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    float* __restrict__ state, u16* __restrict__ ring_pool, const int* __restrict__ s0_idx,
    const int* __restrict__ ring_idx, const int* __restrict__ num_accepted,
    u16* __restrict__ out, int heads, long long pool_size, float scale,
    long long sq_n, long long sq_t, long long sq_h,
    long long sk_n, long long sk_t, long long sk_j, long long sk_h,
    long long sv_n, long long sv_t, long long sv_j, long long sv_h,
    long long sa_n, long long sa_t, long long sa_h,
    long long sb_n, long long sb_t, long long sb_j, long long sb_h,
    long long ss_p, long long ss_h, long long ss_v,
    long long so_n, long long so_t, long long so_h, long long sr_p,
    float* __restrict__ state_w, u16* __restrict__ ring_w, long long ssw_n, long long srw_n,
    long long ring_rows) {
  static_assert(ROWS_PER_CTA == DV, "a CTA owns all rows of its head");
  __shared__ __align__(16) float sK[NVEC][DK];
  __shared__ __align__(16) float sQ[T_STEPS][DK];
  __shared__ float sV[NVEC][ROWS_PER_CTA];
  __shared__ float sBeta[NVEC];
  __shared__ float sAlpha[T_STEPS];
  __shared__ __align__(16) float sKr[NRV][DK];
  __shared__ float sVr[NRV][DV];
  __shared__ float sBetar[NRV];
  __shared__ float sAlphar[T_STEPS];

  const int tid = threadIdx.x;
  const int n = blockIdx.x / heads;
  const int h = blockIdx.x - n * heads;
  const int row_base = 0;
  const long long r = s0_idx[n];
  const long long rs = ring_idx[n];
  const bool ring_ok = rs >= 0 && rs < ring_rows;
  int nrep = num_accepted[n] - 1;
  nrep = nrep < 0 ? 0 : (nrep > T_STEPS - 1 ? T_STEPS - 1 : nrep);
  constexpr int max_steps = 5;
  constexpr bool overlap = (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 1030) &&
                           T_STEPS >= 3 && T_STEPS <= max_steps;
  // Accepted drafts without their ring cannot be replayed: skip the row, as
  // the snapshot contract skips a row whose read slot is missing.
  const bool valid = r >= 0 && r < pool_size && (nrep == 0 || ring_ok);
  // A skipped row (CUDA-graph padding: s0 = -1) gets zero outputs and no
  // state or ring writes.
#define SKIP_ROW()                                                         \
  do {                                                                     \
    for (int i = tid; i < T_STEPS * DV; i += THREADS)                      \
      out[n * so_n + (i / DV) * so_t + h * so_h + (i % DV)] = 0;           \
    if (DENSE_OUT) {                                                       \
      for (int i = tid; i < DV * DK; i += THREADS)                         \
        state_w[n * ssw_n + h * ss_h + (i / DK) * ss_v + (i % DK)] = 0.0f; \
      for (int i = tid; i < (T_STEPS - 1) * RING_ENTRY; i += THREADS)      \
        ring_w[n * srw_n + ((long long)(i / RING_ENTRY) * heads + h) * RING_ENTRY + (i % RING_ENTRY)] = 0; \
    }                                                                      \
    return;                                                                \
  } while (0)
  if (!overlap && !valid) SKIP_ROW();
  const int g = tid / LANES, u = tid % LANES;
  constexpr bool striped = __CUDA_ARCH__ == 1000 && LARGE_VERIFY;
  constexpr int row_step = striped ? 32 / LANES : 1;
  const int row = (g / row_step) * RPL * row_step + g % row_step;
  const long long head_off = (long long)h * ss_h + (long long)(row_base + row) * ss_v + u * 4;

  float2 S[RPL][NPR];
  const float* s0p = state + r * ss_p + head_off;
  if (!overlap) LOAD_STATE(s0p);

  const int warp = tid >> 5, lane = tid & 31;
  constexpr int NWARPS = THREADS / 32;
  constexpr int NV_ALL = NVEC + T_STEPS;
  constexpr int PER_WARP = (NV_ALL + NWARPS - 1) / NWARPS;
  constexpr int VPER = (NVEC * ROWS_PER_CTA + THREADS - 1) / THREADS;
  uint2 raw[PER_WARP];
#pragma unroll
  for (int p = 0; p < PER_WARP; ++p) {
    const int vec = warp + p * NWARPS;
    if (vec < NVEC) {
      const int t = vec / NHH, j = vec - t * NHH;
      raw[p] = *reinterpret_cast<const uint2*>(k + n * sk_n + t * sk_t + j * sk_j + h * sk_h + lane * 4);
    } else if (vec < NV_ALL) {
      raw[p] = *reinterpret_cast<const uint2*>(q + n * sq_n + (vec - NVEC) * sq_t + h * sq_h + lane * 4);
    }
  }
  u16 vraw[VPER];
#pragma unroll
  for (int p = 0; p < VPER; ++p) {
    const int idx = tid + p * THREADS;
    if (idx < NVEC * ROWS_PER_CTA) {
      const int vec = idx / ROWS_PER_CTA, rr = idx - vec * ROWS_PER_CTA;
      const int t = vec / NHH, j = vec - t * NHH;
      vraw[p] = v[n * sv_n + t * sv_t + j * sv_j + h * sv_h + row_base + rr];
    }
  }
  u16 braw = 0, araw = 0;
  float dtb = 0.0f, a_log = 0.0f;
  const unsigned bi = overlap && NWARPS > 1 ? tid - (striped ? 64 : 32) : tid;
  if (bi < NVEC) {
    const int t = bi / NHH, j = bi - t * NHH;
    braw = b[n * sb_n + t * sb_t + j * sb_j + h * sb_h];
  }
  if (tid < T_STEPS) {
    araw = a[n * sa_n + tid * sa_t + h * sa_h];
    dtb = dt_bias[h];
    a_log = A_log[h];
  }
  if (overlap && !valid) SKIP_ROW();
#undef SKIP_ROW
  const u16* ring = ring_pool + (ring_ok ? rs : 0) * sr_p;
  if (nrep > 0) {  // uniform per CTA
    // The previous window's accepted drafts, staged before any thread of this
    // CTA overwrites their ring entries with this window's drafts.
    STAGE_RING(ring, nrep, h, heads, A_log[h], dt_bias[h]);
    __syncthreads();
  }
  // This window's drafts 1 .. T-1, raw, become the next step's replay inputs.
  if (DENSE_OUT || ring_ok) {
    u16* wring = DENSE_OUT ? ring_w + n * srw_n : ring_pool + rs * sr_p;
#pragma unroll
    for (int p = 0; p < PER_WARP; ++p) {
      const int vec = warp + p * NWARPS;
      const int t = vec / NHH, j = vec - t * NHH;
      if (vec < NVEC && t >= 1)
        *reinterpret_cast<uint2*>(wring + ((long long)(t - 1) * heads + h) * RING_ENTRY + j * DK + lane * 4) = raw[p];
    }
#pragma unroll
    for (int p = 0; p < VPER; ++p) {
      const int idx = tid + p * THREADS;
      const int vec = idx / ROWS_PER_CTA, rr = idx - vec * ROWS_PER_CTA;
      const int t = vec / NHH, j = vec - t * NHH;
      if (idx < NVEC * ROWS_PER_CTA && t >= 1)
        wring[((long long)(t - 1) * heads + h) * RING_ENTRY + RING_V_OFF + j * DV + rr] = vraw[p];
    }
    if (bi < NVEC) {
      const int t = bi / NHH, j = bi - t * NHH;
      if (t >= 1) wring[((long long)(t - 1) * heads + h) * RING_ENTRY + RING_B_OFF + j] = braw;
    }
    if (tid >= 1 && tid < T_STEPS) {
      u16* e = wring + ((long long)(tid - 1) * heads + h) * RING_ENTRY;
      e[RING_A_OFF] = araw;
      // The entry's unused elements (8-byte aligned), zeroed in the dense variant.
      if (DENSE_OUT) *reinterpret_cast<uint2*>(e + RING_A_OFF + 1) = make_uint2(0u, 0u);
    }
  }
  auto eval_gates = [&]() {
    if (bi < NVEC) sBeta[bi] = beta_gate(braw);
    if (tid < T_STEPS) sAlpha[tid] = decay_gate(araw, dtb, a_log);
  };
  if constexpr (striped) eval_gates();
  else if (overlap) LOAD_STATE(s0p);
#pragma unroll
  for (int p = 0; p < PER_WARP; ++p) {
    const int vec = warp + p * NWARPS;
    if (vec < NVEC) norm_vec(raw[p], scale, false, &sK[vec][0], lane);
    else if (vec < NV_ALL) norm_vec(raw[p], scale, true, &sQ[vec - NVEC][0], lane);
  }
#pragma unroll
  for (int p = 0; p < VPER; ++p) {
    const int idx = tid + p * THREADS;
    if (idx < NVEC * ROWS_PER_CTA) {
      const int vec = idx / ROWS_PER_CTA, rr = idx - vec * ROWS_PER_CTA;
      sV[vec][rr] = __uint_as_float((u32)vraw[p] << 16);
    }
  }
  if constexpr (striped) LOAD_STATE(s0p);
  else eval_gates();
  __syncthreads();

  for (int t = 0; t < nrep; ++t) TOKEN_STEP(&sKr[t * NHH], &sVr[t * NHH], &sBetar[t * NHH], sAlphar[t]);

#pragma unroll
  for (int t = 0; t < T_STEPS; ++t) {
    if (overlap && t == T_STEPS - 1 && tid == 0)
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    TOKEN_STEP(&sK[t * NHH], &sV[t * NHH], &sBeta[t * NHH], sAlpha[t]);
    if (t == 0) {
      // The window's first token is always accepted: the committed state.
      float* dp = (DENSE_OUT ? state_w + n * ssw_n : state + r * ss_p) + head_off;
      STORE_STATE(dp);
    }
    float2 qq[NPR];
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const float4 x = *reinterpret_cast<const float4*>(&sQ[t][u * 4 + 4 * LANES * c]);
      qq[2 * c] = make_float2(x.x, x.y);
      qq[2 * c + 1] = make_float2(x.z, x.w);
    }
    float o[RPL];
#pragma unroll
    for (int i = 0; i < RPL; ++i) {
      float2 a0 = make_float2(0.0f, 0.0f);
#pragma unroll
      for (int c = 0; c < NPR; ++c) a0 = ffma2(S[i][c], qq[c], a0);
      o[i] = a0.x + a0.y;
    }
#pragma unroll
    for (int off = 1; off < LANES; off <<= 1)
#pragma unroll
      for (int i = 0; i < RPL; ++i) o[i] += __shfl_xor_sync(0xffffffffu, o[i], off);
    if (u < RPL) {
      float ov = o[0];
#pragma unroll
      for (int i = 1; i < RPL; ++i) ov = (u == i) ? o[i] : ov;
      out[n * so_n + t * so_t + h * so_h + row_base + row + u * row_step] = f2bf(ov);
    }
  }
}

#define MAX_ROWS 1024

// Materialize states for the prefix-cache hooks: the state after a request's
// first `ntok` pending drafts, replayed from the state in block src and the ring
// in block ring, written to block dst (src == dst is in place: a CTA owns all
// rows of a head). The work is decided per batch row from the runner's
// device-side counters (no host sync); each CTA scans the batch the same way,
// then takes (row, layer, head) units in a grid-stride loop.
//  mode 0 (precopy): acc = accepted-token bias (num_accepted - 1), col = the
//    previous running column, state_idx = the new one. Work: a column change
//    with pending drafts; src = old column, dst = new, ring = old + K.
//  mode 1 (postprocess): acc = num_accepted (pre-reset snapshot), col = the
//    post-step num_computed, state_idx = the running column c. Work: accepted
//    tokens crossed a block boundary b (b - (num_computed - a + 1) drafts
//    pending, as gdp's generic copy computes it) unless the boundary state is
//    s_0 itself with nothing pending; src = c, dst = b / block_size - 1,
//    ring = c + K.
extern "C" __global__ void __launch_bounds__(THREADS) nemotron_shortcut_gdp_replay_commit(
    int mode, const long long* __restrict__ idx_mapping, int row_begin, int row_end,
    const int* __restrict__ acc, const int* __restrict__ col, const int* __restrict__ state_idx,
    const long long* __restrict__ bt_ptrs, long long bt_stride, int K, int block_size,
    const long long* __restrict__ layer_state, const int* __restrict__ layer_group,
    const long long* __restrict__ layer_A_log, const long long* __restrict__ layer_dt_bias,
    int layers, int heads, long long pool_size, long long ss_p, long long ss_h, long long ss_v,
    unsigned long long* __restrict__ stats, const long long* __restrict__ layer_ring,
    long long ring_stride, long long ring_rows) {
  // ring_rows > 0: the rings are a model-owned pool, one row per request slot
  // (ring_stride elements apart); else in the slot K columns after the source.
  const bool ring_pool = ring_rows > 0;
  static_assert(ROWS_PER_CTA == DV, "a CTA owns all rows of its head");
  __shared__ __align__(16) float sKr[NRV][DK];
  __shared__ float sVr[NRV][DV];
  __shared__ float sBetar[NRV];
  __shared__ float sAlphar[T_STEPS];
  __shared__ int s_rows[MAX_ROWS];
  __shared__ int s_wcount[THREADS / 32];
  __shared__ int s_total;

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  constexpr int NWARPS = THREADS / 32;

  auto plan = [&](int i, int& ntok, int& src_col, int& dst_col, int& ring_col) -> bool {
    const long long req = idx_mapping[i];
    if (req < 0) return false;
    const int c = state_idx[req];
    if (mode == 0) {
      src_col = col[req];
      dst_col = c;
      ntok = acc[req];
      ring_col = src_col + K;
      return src_col >= 0 && src_col != dst_col && ntok > 0;
    }
    const int na = acc[req];
    const int computed = col[req];
    const int running = computed - na + 1;
    const int aligned = computed / block_size * block_size;
    if (aligned < running) return false;
    ntok = aligned - running;
    src_col = c;
    dst_col = aligned / block_size - 1;
    ring_col = c + K;
    return !(dst_col == src_col && ntok == 0);
  };

  if (tid == 0) s_total = 0;
  __syncthreads();
  for (int base = row_begin; base < row_end; base += THREADS) {
    const int i = base + tid;
    int ntok, sc, dc, rc;
    const bool w = i < row_end && plan(i, ntok, sc, dc, rc);
    const unsigned m = __ballot_sync(0xffffffffu, w);
    if (lane == 0) s_wcount[warp] = __popc(m);
    __syncthreads();
    int off = s_total;
    for (int ww = 0; ww < warp; ++ww) off += s_wcount[ww];
    if (w) s_rows[off + __popc(m & ((1u << lane) - 1u))] = i;
    __syncthreads();
    if (tid == 0) {
      int t = s_total;
      for (int ww = 0; ww < NWARPS; ++ww) t += s_wcount[ww];
      s_total = t;
    }
    __syncthreads();
  }
  const int count = s_total;
  if (blockIdx.x == 0 && tid == 0 && count > 0 && stats != nullptr) atomicAdd(stats + mode, (unsigned long long)count);

  const int g = tid / LANES, u = tid % LANES;
  constexpr bool striped = false;
  constexpr int row_step = 1;
  const int row = g * RPL;
  const long long units = (long long)count * layers * heads;
  float2 S[RPL][NPR];
  for (long long unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int item = (int)(unit / ((long long)layers * heads));
    const int rem = (int)(unit - (long long)item * layers * heads);
    const int layer = rem / heads, h = rem - layer * heads;
    const int i = s_rows[item];
    int ntok, sc, dc, rc;
    plan(i, ntok, sc, dc, rc);
    ntok = ntok > T_STEPS - 1 ? T_STEPS - 1 : ntok;
    const long long req = idx_mapping[i];
    const int* bt = reinterpret_cast<const int*>(bt_ptrs[layer_group[layer]]) + (long long)req * bt_stride;
    const long long src = bt[sc], dst = bt[dc];
    const long long rblk = ntok > 0 ? (ring_pool ? req : (long long)bt[rc]) : 0;
    const long long rlo = ring_pool ? 0 : 1, rhi = ring_pool ? ring_rows : pool_size;
    // NULL_BLOCK_ID (0) marks an unallocated column.
    if (src <= 0 || src >= pool_size || dst <= 0 || dst >= pool_size ||
        (ntok > 0 && (rblk < rlo || rblk >= rhi)))
      continue;  // uniform per CTA
    float* base = reinterpret_cast<float*>(layer_state[layer]);
    const long long head_off = (long long)h * ss_h + (long long)row * ss_v + u * 4;
    const float* sp = base + src * ss_p + head_off;
    LOAD_STATE(sp);
    if (ntok > 0) {
      const u16* ring = ring_pool
                            ? reinterpret_cast<const u16*>(layer_ring[layer]) + rblk * ring_stride
                            : reinterpret_cast<const u16*>(base + rblk * ss_p);
      const float a_log = reinterpret_cast<const float*>(layer_A_log[layer])[h];
      const float dtb = reinterpret_cast<const float*>(layer_dt_bias[layer])[h];
      STAGE_RING(ring, ntok, h, heads, a_log, dtb);
      __syncthreads();
      for (int t = 0; t < ntok; ++t) TOKEN_STEP(&sKr[t * NHH], &sVr[t * NHH], &sBetar[t * NHH], sAlphar[t]);
    }
    float* dp = base + dst * ss_p + head_off;
    STORE_STATE(dp);
    __syncthreads();  // the next unit restages the buffers
  }
}
"""

VERIFY_KERNEL = "nemotron_shortcut_gdp_recur_replay"
COMMIT_KERNEL = "nemotron_shortcut_gdp_replay_commit"
_FUNCS: dict[tuple, tuple] = {}
MAX_ROWS = 1024


def _func(device: torch.device, name: str, T: int, rpl: int, lanes: int, dense_out: bool = False):
    key = (device.index, name, T, rpl, lanes, dense_out)
    fn = _FUNCS.get(key)
    if fn is None:
        defines = [
            f"-DT_STEPS={T}",
            f"-DROWS_PER_CTA={gdp_recur.HEAD_V}",
            f"-DRPL={rpl}",
            f"-DLANES={lanes}",
        ]
        if dense_out:
            defines.append("-DDENSE_OUT=1")
        max_regs = os.environ.get("VLLM_GDP_REPLAY_MAX_REGS")
        if max_regs and name == VERIFY_KERNEL:
            threads = gdp_recur.HEAD_V // rpl * lanes
            min_blocks = max(1, 65536 // (threads * int(max_regs)))
            defines.append(f"-DREPLAY_MIN_BLOCKS={min_blocks}")
        fn = _FUNCS[key] = gdp_recur.load_kernels(
            device, _REPLAY_SRC, f"{name}.cu", defines, (name,)
        )[0]
    return fn


def verify_config(batch: int, heads: int, num_tokens: int) -> tuple[int, int]:
    """(rows per lane, lanes per row) of the replay verify: a CTA holds all 64
    rows of its head; the lane width is the snapshot verify's (a row's
    arithmetic depends on it), rows per lane trade threads for CTAs."""
    lanes = gdp_recur.cake_lanes(num_tokens)
    state_heads = batch * heads
    if lanes == 4:
        return (1, 4) if state_heads <= 640 else (2, 4)
    if state_heads <= 64:
        return 1, 8
    return (2, 8) if state_heads <= 640 else (4, 8)


def commit_config(num_tokens: int) -> tuple[int, int]:
    lanes = gdp_recur.cake_lanes(num_tokens)
    return (2, lanes) if lanes == 4 else (4, lanes)


def precompile(num_tokens: int, device: torch.device) -> None:
    """Load every program the replay contract can launch for a window of
    `num_tokens` (module loading is not allowed during a graph capture)."""
    configs = {verify_config(batch, 1, num_tokens) for batch in (1, 64, 640, 4096)}
    for rpl, lanes in configs:
        _func(device, VERIFY_KERNEL, num_tokens, rpl, lanes)
    _func(device, COMMIT_KERNEL, num_tokens, *commit_config(num_tokens))


def supported(num_spec: int, heads: int) -> bool:
    """The ring sits in the last speculative slot's state region, and a
    precopy must not write the slot it reads the ring from: K >= 2."""
    state_bytes = heads * gdp_recur.HEAD_V * gdp_recur.HEAD_K * 4
    return num_spec >= 2 and ring_bytes(num_spec, heads) <= state_bytes


def _launch(fn, grid: tuple[int, int, int], threads: int, vals, types, device) -> None:
    from cuda.bindings import driver as cu

    stream = cu.CUstream(torch.cuda.current_stream(device).cuda_stream)
    (err,) = cu.cuLaunchKernel(fn, *grid, threads, 1, 1, 0, stream, (vals, types), 0)
    assert err == cu.CUresult.CUDA_SUCCESS, err


def gdp_recur_replay(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    state: torch.Tensor,
    s0: torch.Tensor,
    ring: torch.Tensor,
    num_accepted: torch.Tensor,
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
    output: torch.Tensor,
    scale: float | None = None,
    config: tuple[int, int] | None = None,
    ring_pool: torch.Tensor | None = None,
    state_out: torch.Tensor | None = None,
    ring_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """The replay-contract verify. Shapes as `gdp_recur.gdp_recur_mtp_cuda`
    (q [B, T, H, 128], k [B, T, 3, H, 128], v [B, T, 3, H, 64], a [B, T, H],
    b [B, T, 3, H], FP32 state pool [P, H, 64, 128]); s0, ring and
    num_accepted are int32 [B]: the running slot, the ring's row and the
    previous window's accepted count. Writes out [B, T, H, 64], the state in s0
    and the ring in place. ring_pool: the rings, BF16 [R, T - 1, H, RING_ENTRY]
    with a dense row (default: `ring_pool_view(state)`, a row per state slot;
    or a model-owned pool, a row per request slot).
    state_out [B, H, 64, 128] FP32 and ring_out [B, T - 1, H, RING_ENTRY] BF16,
    given together (a functional variant for kernel problems; the engine never
    passes them): the committed state and the window's drafts of row n go to
    state_out[n] and ring_out[n] (every valid row, ring slot or not; unused
    ring elements zero; skipped rows all zero), and the pools are only read."""
    B, T, H, DK = q.shape
    assert DK == gdp_recur.HEAD_K and k.shape[2] == gdp_recur.NUM_HOUSEHOLDER
    assert v.shape[-1] == gdp_recur.HEAD_V and q.dtype == torch.bfloat16
    assert k.dtype == v.dtype == a.dtype == b.dtype == q.dtype
    assert state.dtype == torch.float32 and state.stride(-1) == 1
    assert state.stride(-2) == gdp_recur.HEAD_K and state.stride(-3) == (
        gdp_recur.HEAD_V * gdp_recur.HEAD_K
    ), "the ring addresses a slot's state region as one dense block"
    assert all(x % 4 == 0 for x in state.stride()[:3]) and state.data_ptr() % 16 == 0
    assert A_log.dtype == dt_bias.dtype == torch.float32
    for t in (q, k):
        assert t.stride(-1) == 1 and t.data_ptr() % 8 == 0
        assert all(x % 4 == 0 for x in t.stride()[:-1])
    assert v.stride(-1) == 1
    assert s0.dtype == ring.dtype == num_accepted.dtype == torch.int32
    assert output.dtype == torch.bfloat16 and output.stride(-1) == 1
    assert T >= 3 and supported(T - 1, H)
    if ring_pool is None:
        ring_pool = ring_pool_view(state, T - 1)
    assert ring_pool.dtype == torch.bfloat16
    assert tuple(ring_pool.shape[1:]) == (T - 1, H, RING_ENTRY)
    assert ring_pool.stride()[1:] == (H * RING_ENTRY, RING_ENTRY, 1)
    assert ring_pool.stride(0) % 4 == 0 and ring_pool.data_ptr() % 16 == 0
    dense = state_out is not None
    assert dense == (ring_out is not None), "state_out and ring_out go together"
    if dense:
        assert state_out.dtype == torch.float32 and state_out.shape == (B, H, gdp_recur.HEAD_V, gdp_recur.HEAD_K)
        assert state_out.stride()[1:] == state.stride()[1:], "state_out rows share the pool's inner layout"
        assert state_out.stride(0) % 4 == 0 and state_out.data_ptr() % 16 == 0
        assert ring_out.dtype == torch.bfloat16 and ring_out.shape == (B, T - 1, H, RING_ENTRY)
        assert ring_out.stride()[1:] == (H * RING_ENTRY, RING_ENTRY, 1)
        assert ring_out.stride(0) % 4 == 0 and ring_out.data_ptr() % 16 == 0
    if B == 0:
        return output
    scale = gdp_recur.HEAD_K**-0.5 if scale is None else float(scale)
    rpl, lanes = config if config is not None else verify_config(B, H, T)
    threads = gdp_recur.HEAD_V // rpl * lanes
    assert lanes in (4, 8) and rpl <= lanes and threads % 32 == 0
    assert 3 * T <= threads <= 1024, (rpl, lanes, T)
    fn, _ = _func(q.device, VERIFY_KERNEL, T, rpl, lanes, dense)
    P = ctypes.c_void_p
    L = ctypes.c_longlong
    # fmt: off
    vals = (
        q.data_ptr(), k.data_ptr(), v.data_ptr(), a.data_ptr(), b.data_ptr(),
        A_log.data_ptr(), dt_bias.data_ptr(), state.data_ptr(), ring_pool.data_ptr(),
        s0.data_ptr(), ring.data_ptr(), num_accepted.data_ptr(), output.data_ptr(),
        H, state.size(0), scale,
        *q.stride()[:3], *k.stride()[:4], *v.stride()[:4], *a.stride()[:3], *b.stride()[:4],
        *state.stride()[:3], *output.stride()[:3], ring_pool.stride(0),
        (state_out if dense else state).data_ptr(), (ring_out if dense else ring_pool).data_ptr(),
        state_out.stride(0) if dense else 0, ring_out.stride(0) if dense else 0,
        ring_pool.size(0),
    )
    # fmt: on
    types = (P,) * 13 + (ctypes.c_int, L, ctypes.c_float) + (L,) * 25 + (P, P, L, L, L)
    _launch(fn, (B * H, 1, 1), threads, vals, types, q.device)
    return output


class GdpReplay:
    """The replay contract's model-side state: the GDP layers it serves and the
    prefix-cache hooks the model runner calls around each step."""

    def __init__(
        self,
        layers: list,
        layer_groups: list[int],
        block_table_ptrs: torch.Tensor,
        block_table_stride: int,
        block_size: int,
        num_spec: int,
        ring_pools: list[torch.Tensor] | None = None,
    ) -> None:
        assert layers and len(layers) == len(layer_groups)
        self.layers = layers
        self.num_spec = num_spec
        self.width = num_spec + 1
        self.block_size = block_size
        self.block_table_ptrs = block_table_ptrs
        self.block_table_stride = block_table_stride
        states = [layer.kv_cache[1] for layer in layers]
        first = states[0]
        self.heads = first.size(1)
        for s in states:
            assert s.dtype == torch.float32 and s.stride() == first.stride()
            assert s.size(0) == first.size(0) and s.size(1) == self.heads
            assert s.data_ptr() % 16 == 0
        assert first.stride(-3) == gdp_recur.HEAD_V * gdp_recur.HEAD_K
        self.pool_size = first.size(0)
        self.state_strides = first.stride()[:3]
        device = first.device
        self.device = device
        i64 = dict(dtype=torch.int64, device=device)
        self.layer_state = torch.tensor([s.data_ptr() for s in states], **i64)
        self.layer_group = torch.tensor(layer_groups, dtype=torch.int32, device=device)
        self.layer_A_log = torch.tensor([layer.A_log.data_ptr() for layer in layers], **i64)
        self.layer_dt_bias = torch.tensor(
            [layer.dt_bias.data_ptr() for layer in layers], **i64
        )
        for layer in layers:
            assert layer.A_log.dtype == layer.dt_bias.dtype == torch.float32
        # The rings: a model-owned pool (a row per request slot) or, without
        # one, the last speculative slot of each request (ring_rows 0).
        self.ring_pools = ring_pools
        self.ring_rows = 0
        self.ring_stride = 0
        self.layer_ring = torch.zeros(1, **i64)
        if ring_pools is not None:
            assert len(ring_pools) == len(layers)
            shape = (num_spec, self.heads, RING_ENTRY)
            self.ring_rows = ring_pools[0].size(0)
            for r in ring_pools:
                assert r.dtype == torch.bfloat16 and r.is_contiguous()
                assert r.size(0) == self.ring_rows and tuple(r.shape[1:]) == shape
            self.ring_stride = ring_pools[0].stride(0)
            self.layer_ring = torch.tensor([r.data_ptr() for r in ring_pools], **i64)
            # Each batch row's request slot (the runner's idx_mapping), at a
            # fixed address for CUDA graphs; refreshed by `precopy` every step.
            self.row_req = torch.zeros(self.ring_rows, dtype=torch.int32, device=device)
        # Device counters: [precopy rows, postprocess rows] materialized.
        self.stats = torch.zeros(2, dtype=torch.int64, device=device)
        self._calls = 0
        props = torch.cuda.get_device_properties(device)
        self.grid = 2 * props.multi_processor_count
        precompile(self.width, device)

    def _commit(
        self,
        mode: int,
        idx_mapping: torch.Tensor,
        num_reqs: int,
        acc: torch.Tensor,
        col: torch.Tensor,
        state_idx: torch.Tensor,
    ) -> None:
        if num_reqs == 0:
            return
        assert idx_mapping.dtype == torch.int64
        assert acc.dtype == col.dtype == state_idx.dtype == torch.int32
        rpl, lanes = commit_config(self.width)
        fn, _ = _func(self.device, COMMIT_KERNEL, self.width, rpl, lanes)
        threads = gdp_recur.HEAD_V // rpl * lanes
        P = ctypes.c_void_p
        L = ctypes.c_longlong
        I = ctypes.c_int
        for begin in range(0, num_reqs, MAX_ROWS):
            end = min(num_reqs, begin + MAX_ROWS)
            # fmt: off
            vals = (
                mode, idx_mapping.data_ptr(), begin, end,
                acc.data_ptr(), col.data_ptr(), state_idx.data_ptr(),
                self.block_table_ptrs.data_ptr(), self.block_table_stride, self.num_spec,
                self.block_size,
                self.layer_state.data_ptr(), self.layer_group.data_ptr(),
                self.layer_A_log.data_ptr(), self.layer_dt_bias.data_ptr(),
                len(self.layers), self.heads, self.pool_size, *self.state_strides,
                self.stats.data_ptr(),
                self.layer_ring.data_ptr(), self.ring_stride, self.ring_rows,
            )
            types = (
                I, P, I, I,
                P, P, P,
                P, L, I,
                I,
                P, P,
                P, P,
                I, I, L, L, L, L,
                P,
                P, L, L,
            )
            # fmt: on
            _launch(fn, (self.grid, 1, 1), threads, vals, types, self.device)
        if path_counters.ENABLED:
            # The rows the hooks materialized (device counters; a sync at
            # powers of two of the call count only).
            self._calls += 1
            n = self._calls
            if n & (n - 1) == 0 or n % 65536 == 0:
                logger.info(
                    "NS path counters: gdp_replay rows materialized "
                    "(precopy, postprocess) = %s after %d hook calls",
                    self.stats.tolist(),
                    n,
                )

    def precopy(
        self,
        idx_mapping: torch.Tensor,
        num_reqs: int,
        src_col: torch.Tensor,
        state_idx: torch.Tensor,
        token_bias: torch.Tensor,
    ) -> None:
        """After the runner's align pre-copy: a request whose running block
        changes with accepted drafts pending gets the replayed state in its
        new running block (the generic copy moved s_0 and the conv state)."""
        path_counters.count("gdp_replay.precopy")
        if self.ring_pools is not None:
            assert num_reqs <= self.ring_rows, (num_reqs, self.ring_rows)
            self.row_req[:num_reqs].copy_(idx_mapping[:num_reqs])
        self._commit(0, idx_mapping, num_reqs, token_bias, src_col, state_idx)

    def spec_rows(self, attn_metadata, batch: int) -> torch.Tensor:
        """int32 [batch]: each verify row's ring row (its request slot), in
        the order the metadata builder gathers the speculative rows."""
        masks = attn_metadata.spec_sequence_masks_cpu
        if (
            attn_metadata.num_prefills == 0
            or masks is None
            or attn_metadata.is_spec_prefix_contiguous
        ):
            return self.row_req[:batch]
        rows = masks.nonzero().flatten().to(self.device, non_blocking=True)
        return self.row_req.index_select(0, rows)

    def postprocess(
        self,
        idx_mapping: torch.Tensor,
        num_reqs: int,
        accepted_snapshot: torch.Tensor,
        state_idx: torch.Tensor,
        num_computed: torch.Tensor,
    ) -> None:
        """After the runner's align postprocess: the state at a block boundary
        the accepted tokens crossed, replayed into the boundary's block."""
        path_counters.count("gdp_replay.postprocess")
        self._commit(1, idx_mapping, num_reqs, accepted_snapshot, num_computed, state_idx)


def install(
    layers: list,
    layer_groups: list[int],
    block_table_ptrs: torch.Tensor,
    block_table_stride: int,
    block_size: int,
) -> GdpReplay | None:
    """Switch `layers` (every GDP mixer of the model, in the runner's group
    order `layer_groups`) to the replay contract, or return None (with the
    reason logged) where it does not apply."""
    ring_pools = [layer.ring_pool for layer in layers]
    pooled = ring_pools[0] is not None
    num_spec = {layer.num_spec for layer in layers}
    heads = layers[0].num_heads
    ok = (
        len(num_spec) == 1
        and all(layer._recurrence for layer in layers)
        and all((r is not None) == pooled for r in ring_pools)
    )
    k = min(num_spec)
    ok = ok and (k >= 2 if pooled else supported(k, heads))
    if not ok:
        msg = (
            "GDP replay contract off: needs the CUDA verify, one draft length "
            f"K >= 2 (K = {sorted(num_spec)}) and a ring pool on every layer or none"
        )
        if pooled:
            # The state groups hold no speculative blocks: no fallback.
            raise RuntimeError(f"{RING_POOL_FLAG}=1: {msg}")
        logger.warning(msg)
        return None
    replay = GdpReplay(
        layers,
        layer_groups,
        block_table_ptrs,
        block_table_stride,
        block_size,
        k,
        ring_pools if pooled else None,
    )
    for layer in layers:
        layer.gdp_replay = replay
    logger.info(
        "GDP MTP verify: replay contract (one state per request, %d-draft ring "
        "in %s), %d layers",
        k,
        f"a pool of {replay.ring_rows} request rows" if pooled else "the last spec slot",
        len(layers),
    )
    return replay

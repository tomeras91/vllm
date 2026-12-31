# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The GDP verify's replay contract (gdp_replay.py) against the snapshot contract.

An engine simulator runs both contracts through one random schedule under
align-mode prefix caching, as the V2 runner drives them: the align pre-process
(running column, accepted-count reset), the generic pre-copy and postprocess
copies (emulated; the replay contract's flags: zero temporal bias, no temporal
postprocess copy), the replay contract's commit hooks, block allocation and
freeing, prefix-cache hits on states that prefill and decode steps wrote (later
turns, forked streams, preemption and resume), ragged windows, acceptance from
1 to the whole window and padded batch rows. Freed blocks are poisoned.

- CPU: both contracts run a per-token reference recurrence (the ring holds raw
  inputs that the replay re-normalizes with the same code); both must equal a
  sequential recurrence over the accepted tokens, bitwise, in every output of
  an accepted token, every block-boundary state and every live state.
- CUDA: the engine's kernels (snapshot verify, replay verify, commit kernel);
  the contracts must agree bitwise in every output, every block-boundary state
  and every live state (probed with one more window). Also: every replay tile
  and a CUDA-graph replay against the snapshot verify, step by step.

Both replay layouts run: the ring in the last speculative slot (K + 1 state
blocks per request), and the ring pool (VLLM_NS_GDP_RING_POOL: one state block
per request, the ring in a row per request slot).

The CPU part needs no GPU and no vLLM import:
  python tests/models/nemotron_shortcut/test_gdp_replay.py [--steps N]
"""

import dataclasses
import math
import random
import sys
import types

import torch
import torch.nn.functional as F

try:
    import pytest
except ImportError:  # the CPU script runs without pytest
    pytest = None

DK, DV, NHH = 128, 64, 3
NULL = 0


# ----------------------------------------------------------------------------
# Token inputs and the reference recurrence


def rand_token(gen: torch.Generator, heads: int) -> dict:
    """One token's recurrence inputs as the verify receives them (BF16)."""

    def nrm(shape, mean, std, clip):
        t = torch.randn(shape, generator=gen) * std + mean
        return t.clamp(-clip, clip).to(torch.bfloat16)

    return {
        "k": nrm((NHH, heads, DK), 0.0, 0.5, 8.0),
        "v": nrm((NHH, heads, DV), 0.0, 0.5, 8.0),
        "b": nrm((NHH, heads), 1.65, 1.5, 7.5),
        "a": nrm((heads,), -1.0, 1.4, 10.0),
        "q": nrm((heads, DK), 0.0, 0.5, 8.0),
    }


def zero_token(heads: int) -> dict:
    """A padded window position (the runner pads ragged windows with zeros)."""
    z = torch.zeros
    bf = torch.bfloat16
    return {
        "k": z(NHH, heads, DK, dtype=bf),
        "v": z(NHH, heads, DV, dtype=bf),
        "b": z(NHH, heads, dtype=bf),
        "a": z(heads, dtype=bf),
        "q": z(heads, DK, dtype=bf),
    }


def ref_step(S, tok, A_log, dt_bias):
    """One token of the GDP recurrence (FP32 state [H, 64, 128])."""
    dev = S.device
    k, v, b, a, q = (tok[n].to(dev).float() for n in "kvbaq")
    alpha = torch.exp(-torch.exp(A_log) * F.softplus(a + dt_bias, threshold=20.0))
    S = S * alpha[:, None, None]
    for j in range(NHH):
        kq = k[j] * torch.rsqrt((k[j] * k[j]).sum(-1, keepdim=True) + 1e-6)
        u = torch.einsum("hvk,hk->hv", S, kq)
        beta = torch.sigmoid(b[j])
        S = S + beta[:, None, None] * (v[j] - u)[:, :, None] * kq[:, None, :]
    qn = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * DK**-0.5
    return S, torch.einsum("hvk,hk->hv", S, qn).to(torch.bfloat16)


class Stream:
    """A token stream (a session): per-position recurrence inputs. A fork
    shares its parent's first `fork_at` positions (a shared prefix)."""

    def __init__(self, sid: int, heads: int, seed: int, parent=None, fork_at: int = 0):
        self.sid, self.heads, self.parent, self.fork_at = sid, heads, parent, fork_at
        self.gen = torch.Generator().manual_seed(seed)
        self.toks: list[dict] = []
        self.frontier = 0  # positions some request has computed

    def tok(self, pos: int) -> dict:
        if self.parent is not None and pos < self.fork_at:
            return self.parent.tok(pos)
        i = pos - (self.fork_at if self.parent is not None else 0)
        while len(self.toks) <= i:
            self.toks.append(rand_token(self.gen, self.heads))
        return self.toks[i]

    def key(self, n: int):
        """Prefix-cache key of the state after n tokens."""
        if self.parent is not None and n <= self.fork_at:
            return self.parent.key(n)
        return (self.sid, n)


class Truth:
    """The sequential recurrence over a stream's tokens (CPU)."""

    def __init__(self, layers, bs):
        self.layers, self.bs = layers, bs
        self.ck: dict = {}  # (sid, layer) -> {n: state at n} at multiples of bs
        self.outs: dict = {}  # (sid, layer, pos) -> output

    def state(self, stream: Stream, layer: int, n: int) -> torch.Tensor:
        ck = self.ck.setdefault((stream.sid, layer), {})
        A_log, dt_bias = self.layers[layer]
        base = max((m for m in ck if m <= n), default=None)
        if base is None:
            base, S = 0, torch.zeros(stream.heads, DV, DK)
            ck[0] = S
        S = ck[base]
        for pos in range(base, n):
            S, o = ref_step(S, stream.tok(pos), A_log, dt_bias)
            self.outs[(stream.sid, layer, pos)] = o
            if (pos + 1) % self.bs == 0:
                ck[pos + 1] = S
        return S

    def out(self, stream: Stream, layer: int, pos: int) -> torch.Tensor:
        key = (stream.sid, layer, pos)
        if key not in self.outs:
            self.state(stream, layer, pos + 1)
            if key not in self.outs:  # pos + 1 was a checkpoint already
                base = pos // self.bs * self.bs
                S = self.state(stream, layer, base)
                A_log, dt_bias = self.layers[layer]
                for p in range(base, pos + 1):
                    S, o = ref_step(S, stream.tok(p), A_log, dt_bias)
                    self.outs[(stream.sid, layer, p)] = o
        return self.outs[key]


# ----------------------------------------------------------------------------
# The engine simulator


@dataclasses.dataclass
class Cfg:
    K: int
    heads: int
    bs: int
    layers: int = 1
    max_reqs: int = 8
    max_cols: int = 160
    pool: int = 2000

    @property
    def T(self) -> int:
        return self.K + 1


def plan(mode: int, src_col: int, c: int, acc: int, computed: int, K: int, bs: int):
    """The commit kernel's per-row decision (gdp_replay.py, `plan`):
    (work, ntok, src_col, dst_col, ring_col)."""
    if mode == 0:
        return (src_col >= 0 and src_col != c and acc > 0), acc, src_col, c, src_col + K
    running = computed - acc + 1
    aligned = computed // bs * bs
    if aligned < running:
        return False, 0, 0, 0, 0
    ntok, dst = aligned - running, aligned // bs - 1
    return not (dst == c and ntok == 0), ntok, c, dst, c + K


@dataclasses.dataclass
class Req:
    slot: int
    stream: Stream
    p0: int = 0  # num_computed_tokens
    c: int = -1  # running block column (mamba state_idx)
    a: int = 1  # num_accepted_tokens (live)
    src_col: int = -1
    src_off: int = 0
    acc_snap: int = 1
    computed: int = 0
    owned: list = dataclasses.field(default_factory=list)  # per layer: owned columns


@dataclasses.dataclass
class Row:
    """One verify row: the window (T tokens, padded) and its slot tables."""

    win: list
    L: int
    read: int = -1
    slots: list | None = None
    s0: int = -1
    ring: int = -1
    acc: int = 1


class Arm:
    """One contract's engine state: pools, block tables, requests, cache."""

    def __init__(self, contract: str, be, cfg: Cfg, seed: int):
        self.replay = contract in ("replay", "replay_pool")
        # The ring pool: no speculative blocks; the ring is the slot's row.
        self.pooled = contract == "replay_pool"
        self.be, self.cfg = be, cfg
        g = random.Random(seed)
        self.free = []
        # The top 2 * max_reqs blocks are scratch for the CUDA probes.
        for _ in range(cfg.layers):
            ids = list(range(1, cfg.pool - 2 * cfg.max_reqs))
            g.shuffle(ids)
            self.free.append(ids)
        self.bt = [
            [[NULL] * cfg.max_cols for _ in range(cfg.max_reqs)] for _ in range(cfg.layers)
        ]
        self.reqs: dict[int, Req] = {}
        self.cache: dict = {}  # key -> (blocks per layer, origin)
        self.records: dict = {}  # (layer, block) -> recorded state
        self.stats = {"precopy": 0, "postprocess": 0, "postprocess_in_place": 0}
        be.init_arm(self)

    # -- blocks
    def set_bt(self, layer, slot, col, blk):
        self.bt[layer][slot][col] = blk
        self.be.set_bt(self, layer, slot, col, blk)

    def alloc(self, r: Req, lo: int, hi: int):
        for layer in range(self.cfg.layers):
            for col in range(max(lo, 0), hi + 1):
                if self.bt[layer][r.slot][col] == NULL:
                    self.set_bt(layer, r.slot, col, self.free[layer].pop())
                    r.owned[layer].add(col)

    def free_cols(self, r: Req, cols):
        for layer in range(self.cfg.layers):
            for col in sorted(cols[layer]):
                blk = self.bt[layer][r.slot][col]
                self.be.poison(self, layer, blk)
                self.free[layer].insert(0, blk)  # reused last: stale reads show
                self.set_bt(layer, r.slot, col, NULL)
                r.owned[layer].discard(col)

    def release(self, slot: int):
        r = self.reqs.pop(slot)
        self.free_cols(r, [set(o) for o in r.owned])
        if self.pooled:
            self.be.poison_ring(self, slot)
        for layer in range(self.cfg.layers):
            for col in range(self.cfg.max_cols):
                if self.bt[layer][slot][col] != NULL:  # shared cached blocks
                    self.set_bt(layer, slot, col, NULL)

    def record(self, r: Req, n: int, col: int, origin: str):
        """The state after n tokens, in column col, becomes a cached block."""
        key = r.stream.key(n)
        blks = [self.bt[layer][r.slot][col] for layer in range(self.cfg.layers)]
        for layer, blk in enumerate(blks):
            r.owned[layer].discard(col)
            self.records[(layer, blk)] = self.be.read(self, layer, blk)
        if key in self.cache:
            # On CPU, one recurrence everywhere: equal wherever they come from.
            for layer, blk in enumerate(blks):
                if self.be.name != "cpu":
                    break
                old = self.cache[key][0][layer]
                assert torch.equal(self.records[(layer, old)], self.records[(layer, blk)])
        else:
            self.cache[key] = (blks, origin)
        return key

    def lookup(self, stream: Stream, upto: int) -> int:
        bs = self.cfg.bs
        for n in range((upto - 1) // bs * bs, 0, -bs):
            if stream.key(n) in self.cache:
                return n
        return 0

    # -- the runner's align steps
    def preprocess(self, r: Req, qlen: int):
        r.src_col, r.src_off = r.c, max(r.a - 1, 0)
        new_c = -(-(r.p0 + qlen) // self.cfg.bs) - 1
        if r.c >= 0 and r.c != new_c:
            r.a = 1
        r.c = new_c
        self.alloc(r, new_c, new_c + (0 if self.pooled else self.cfg.K))

    def precopy(self, rows: list[Req]):
        for r in rows:
            if r.src_col < 0 or r.src_col == r.c:
                continue
            bias = 0 if self.replay else r.src_off
            for layer in range(self.cfg.layers):
                bt = self.bt[layer][r.slot]
                self.be.copy(self, layer, bt[r.src_col + bias], bt[r.c])
        if self.replay:
            self.stats["precopy"] += self.be.commit(self, 0, rows)

    def postprocess(self, rows: list[Req], accepted: list[int]) -> list:
        bs = self.cfg.bs
        events = []
        for r, an in zip(rows, accepted):
            r.a = r.acc_snap = an
            r.computed = r.p0 + an
            running, aligned = r.p0 + 1, r.computed // bs * bs
            if aligned < running:
                continue
            bias, dest = aligned - running, aligned // bs - 1
            if dest == r.c:
                r.a = 1
                self.stats["postprocess_in_place"] += self.replay and bias > 0
            if not (dest == r.c and bias == 0) and not self.replay:
                for layer in range(self.cfg.layers):
                    bt = self.bt[layer][r.slot]
                    self.be.copy(self, layer, bt[r.c + bias], bt[dest])
            events.append((r, aligned, dest))
        if self.replay:
            self.stats["postprocess"] += self.be.commit(self, 1, rows)
        for r in rows:
            r.p0 = r.computed
        return [self.record(r, n, col, "decode") for r, n, col in events]

    def free_behind(self, rows: list[Req]):
        """Free the request's blocks behind its running column (the manager
        keeps the previous column, which a boundary state may still need)."""
        for r in rows:
            self.free_cols(r, [{c for c in o if c < r.c - 1} for o in r.owned])

    # -- request lifecycle
    def start(self, slot: int, stream: Stream, upto: int, hit: int, chunks: list[int]):
        r = Req(slot, stream, owned=[set() for _ in range(self.cfg.layers)])
        self.reqs[slot] = r
        if hit:
            blks, _ = self.cache[stream.key(hit)]
            col = hit // self.cfg.bs - 1
            for layer, blk in enumerate(blks):
                self.set_bt(layer, slot, col, blk)
            r.p0, r.c = hit, col
        assert sum(chunks) == upto - hit
        recorded = []
        for n in chunks:
            self.preprocess(r, n)
            self.precopy([r])
            for layer in range(self.cfg.layers):
                bt = self.bt[layer][slot]
                S = self.be.read(self, layer, bt[r.c]) if r.p0 else None
                S = self.be.prefill(self, layer, S, [stream.tok(p) for p in range(r.p0, r.p0 + n)],
                                    r.p0, lambda col: self._ckpt_blk(r, layer, col))
                self.be.write(self, layer, bt[r.c], S)
            # Prefill checkpoints at the block boundaries the chunk crossed.
            for m in range(r.p0 // self.cfg.bs + 1, (r.p0 + n) // self.cfg.bs + 1):
                recorded.append(self.record(r, m * self.cfg.bs, m - 1, "prefill"))
            r.p0 += n
            r.a = 1
        return recorded

    def _ckpt_blk(self, r: Req, layer: int, col: int) -> int:
        bt = self.bt[layer][r.slot]
        if bt[col] == NULL:
            self.set_bt(layer, r.slot, col, self.free[layer].pop())
            r.owned[layer].add(col)
        return bt[col]

    def decode(self, specs: list, pad_rows: int):
        """One verify step. specs: (slot, window tokens [T], L, accepted)."""
        cfg = self.cfg
        rows = [self.reqs[s] for s, _, _, _ in specs]
        for r, (_, _, L, _) in zip(rows, specs):
            self.preprocess(r, L)
        self.precopy(rows)
        outs = []
        for layer in range(cfg.layers):
            vrows = []
            for r, (_, win, L, _) in zip(rows, specs):
                bt = self.bt[layer][r.slot]
                cols = [bt[r.c + t] if bt[r.c + t] != NULL else -1 for t in range(cfg.T)]
                vrows.append(Row(
                    win=win, L=L,
                    read=cols[r.a - 1],  # gathered before the padding mask
                    slots=[cols[t] if t < L else -1 for t in range(cfg.T)],
                    s0=cols[0], ring=r.slot if self.pooled else cols[cfg.K], acc=r.a,
                ))
            pad_win = [zero_token(cfg.heads)] * cfg.T
            vrows += [Row(win=pad_win, L=0, slots=[-1] * cfg.T, acc=cfg.T)] * pad_rows
            outs.append(self.be.verify(self, layer, vrows))
        recorded = self.postprocess(rows, [acc for _, _, _, acc in specs])
        self.free_behind(rows)
        return outs, recorded

    def live_check(self, probe_win: list):
        """Per live request and layer: (probe outputs, state) one window past
        the live state, which both contracts must agree on bitwise."""
        cfg = self.cfg
        res = {}
        for layer in range(cfg.layers):
            reqs = sorted(self.reqs.values(), key=lambda r: r.slot)
            rows = []
            for r in reqs:
                bt = self.bt[layer][r.slot]
                ring = r.slot if self.pooled else bt[r.c + cfg.K]
                rows.append((r, bt[r.c + r.a - 1], bt[r.c], ring))
            for r, out, S in self.be.probe(self, layer, rows, probe_win):
                res[(r.slot, layer)] = (out, S)
        return res


# ----------------------------------------------------------------------------
# Backends


class CpuBackend:
    """Both contracts with the reference recurrence (ring: raw tokens)."""

    name = "cpu"

    def __init__(self, cfg: Cfg, seed: int):
        self.cfg = cfg
        g = torch.Generator().manual_seed(seed + 1)
        self.params = []
        for _ in range(cfg.layers):
            A_log = (torch.randn(cfg.heads, generator=g) * 1.82 + 1.26).clamp(-4.3, 4.3)
            dt_bias = (torch.randn(cfg.heads, generator=g) * 3.17 - 5.33).clamp(-14.5, 14.5)
            self.params.append((A_log, dt_bias))

    def init_arm(self, arm):
        cfg = self.cfg
        arm.pools = [torch.zeros(cfg.pool, cfg.heads, DV, DK) for _ in range(cfg.layers)]
        for p in arm.pools:
            p[NULL] = 7.0  # vLLM's null block: must never be written
        arm.rings = [{} for _ in range(cfg.layers)]

    def set_bt(self, arm, layer, slot, col, blk):
        pass

    def read(self, arm, layer, blk):
        return arm.pools[layer][blk].clone()

    def write(self, arm, layer, blk, S):
        assert blk > 0, "a state write to the null block"
        arm.pools[layer][blk] = S
        arm.rings[layer].pop(blk, None)  # the ring shares the slot's state region

    def copy(self, arm, layer, src, dst):
        if src != dst:
            self.write(arm, layer, dst, arm.pools[layer][src].clone())

    def poison(self, arm, layer, blk):
        arm.pools[layer][blk] = float("nan")
        arm.rings[layer].pop(blk, None)

    @staticmethod
    def ring_key(arm, ring):
        # Pool rows and state blocks are distinct keys: a state write never
        # touches a pool ring.
        return ("row", ring) if arm.pooled else ring

    def poison_ring(self, arm, slot):
        for rings in arm.rings:
            rings.pop(("row", slot), None)

    def prefill(self, arm, layer, S, toks, p0, ckpt_blk):
        cfg = self.cfg
        A_log, dt_bias = self.params[layer]
        if S is None:
            S = torch.zeros(cfg.heads, DV, DK)
        for i, tok in enumerate(toks):
            S, _ = ref_step(S, tok, A_log, dt_bias)
            n = p0 + i + 1
            if n % cfg.bs == 0:
                self.write(arm, layer, ckpt_blk(n // cfg.bs - 1), S)
        return S

    def _replay(self, arm, layer, S, ring_blk, ntok):
        A_log, dt_bias = self.params[layer]
        toks = arm.rings[layer][ring_blk]  # KeyError: the ring was lost
        for t in range(ntok):
            S, _ = ref_step(S, toks[t], A_log, dt_bias)
        return S

    def verify(self, arm, layer, rows):
        cfg = self.cfg
        A_log, dt_bias = self.params[layer]
        out = torch.zeros(len(rows), cfg.T, cfg.heads, DV, dtype=torch.bfloat16)
        pools = arm.pools[layer]
        for i, r in enumerate(rows):
            if arm.replay:
                nrep = min(max(r.acc - 1, 0), cfg.T - 1)
                if r.s0 < 0 or (nrep and r.ring < 0):
                    continue
                S = pools[r.s0].clone()
                if nrep:
                    S = self._replay(arm, layer, S, self.ring_key(arm, r.ring), nrep)
                for t in range(cfg.T):
                    S, out[i, t] = ref_step(S, r.win[t], A_log, dt_bias)
                    if t == 0:
                        self.write(arm, layer, r.s0, S)
                if r.ring >= 0:
                    if not arm.pooled:
                        pools[r.ring] = float("nan")  # the ring overwrites the state region
                    arm.rings[layer][self.ring_key(arm, r.ring)] = list(r.win[1:])
            else:
                if r.read < 0:
                    continue
                S = pools[r.read].clone()
                for t in range(cfg.T):
                    S, out[i, t] = ref_step(S, r.win[t], A_log, dt_bias)
                    if r.slots[t] >= 0:
                        self.write(arm, layer, r.slots[t], S)
        return out

    def commit(self, arm, mode, rows) -> int:
        cfg = self.cfg
        n = 0
        for r in rows:
            work, ntok, sc, dc, rc = plan(
                mode, r.src_col, r.c, r.src_off if mode == 0 else r.acc_snap,
                r.computed, cfg.K, cfg.bs,
            )
            if not work:
                continue
            n += 1
            ntok = min(ntok, cfg.T - 1)
            for layer in range(cfg.layers):
                bt = arm.bt[layer][r.slot]
                src, dst = bt[sc], bt[dc]
                rblk = (("row", r.slot) if arm.pooled else bt[rc]) if ntok else 0
                if src <= 0 or dst <= 0 or (ntok and not arm.pooled and rblk <= 0):
                    continue
                S = arm.pools[layer][src].clone()
                if ntok:
                    S = self._replay(arm, layer, S, rblk, ntok)
                self.write(arm, layer, dst, S)
        return n

    def probe(self, arm, layer, rows, win):
        A_log, dt_bias = self.params[layer]
        res = []
        for r, read, s0, ring in rows:
            if arm.replay:
                S = arm.pools[layer][s0].clone()
                if r.a > 1:
                    S = self._replay(arm, layer, S, self.ring_key(arm, ring), r.a - 1)
            else:
                S = arm.pools[layer][read].clone()
            live = S
            outs = []
            for tok in win:
                S, o = ref_step(S, tok, A_log, dt_bias)
                outs.append(o)
            res.append((r, torch.stack(outs), live))
        return res


class CudaBackend:
    """The engine's kernels: gdp_recur's snapshot verify, gdp_replay's replay
    verify and commit kernel. `strided`: state pools as views into larger
    pages (conv state first), as the engine lays them out."""

    name = "cuda"

    def __init__(self, cfg: Cfg, seed: int, strided: bool = True, config=None):
        from vllm.models.nemotron_shortcut.nvidia import gdp_recur, gdp_replay

        self.gdp_recur, self.gdp_replay = gdp_recur, gdp_replay
        self.cfg, self.strided, self.config = cfg, strided, config
        self.dev = torch.device("cuda")
        g = torch.Generator().manual_seed(seed + 1)
        self.params = []
        for _ in range(cfg.layers):
            A_log = (torch.randn(cfg.heads, generator=g) * 1.82 + 1.26).clamp(-4.3, 4.3)
            dt_bias = (torch.randn(cfg.heads, generator=g) * 3.17 - 5.33).clamp(-14.5, 14.5)
            self.params.append((A_log.to(self.dev), dt_bias.to(self.dev)))

    def _pool(self):
        cfg = self.cfg
        n = cfg.heads * DV * DK
        if not self.strided:
            pool = torch.zeros(cfg.pool, cfg.heads, DV, DK, device=self.dev)
        else:
            front = 4096  # a conv-state region ahead of the recurrent state
            pages = torch.zeros(cfg.pool, front + n + 64, device=self.dev)
            pool = pages.as_strided(
                (cfg.pool, cfg.heads, DV, DK), (pages.stride(0), DV * DK, DK, 1), front
            )
        pool[NULL] = 7.0
        return pool

    def init_arm(self, arm):
        cfg = self.cfg
        arm.pools = [self._pool() for _ in range(cfg.layers)]
        arm.bt_dev = [
            torch.zeros(cfg.max_reqs, cfg.max_cols, dtype=torch.int32, device=self.dev)
            for _ in range(cfg.layers)
        ]
        arm.hook = None
        # A row per request slot, plus one: `commit` adds a filtered row.
        arm.ring_pools = [
            self.gdp_replay.alloc_ring_pool(cfg.max_reqs + 1, cfg.K, cfg.heads, self.dev)
            if arm.pooled else None
            for _ in range(cfg.layers)
        ]
        if arm.replay:
            layers = [
                types.SimpleNamespace(
                    kv_cache=(torch.empty(0), arm.pools[i]),
                    A_log=self.params[i][0], dt_bias=self.params[i][1],
                    num_spec=cfg.K, num_heads=cfg.heads, _recurrence=True,
                    ring_pool=arm.ring_pools[i], gdp_replay=None,
                )
                for i in range(cfg.layers)
            ]
            ptrs = torch.tensor([t.data_ptr() for t in arm.bt_dev], dtype=torch.int64,
                                device=self.dev)
            # The engine's install path: it picks the ring layout from the layers.
            arm.hook = self.gdp_replay.install(
                layers, list(range(cfg.layers)), ptrs, cfg.max_cols, cfg.bs
            )
            assert arm.hook is not None and (arm.hook.ring_rows > 0) == arm.pooled

    def set_bt(self, arm, layer, slot, col, blk):
        arm.bt_dev[layer][slot, col] = blk

    def read(self, arm, layer, blk):
        return arm.pools[layer][blk].cpu()

    def write(self, arm, layer, blk, S):
        assert blk > 0, "a state write to the null block"
        arm.pools[layer][blk] = S

    def copy(self, arm, layer, src, dst):
        if src != dst:
            arm.pools[layer][dst] = arm.pools[layer][src]

    def poison(self, arm, layer, blk):
        arm.pools[layer][blk] = float("nan")

    def poison_ring(self, arm, slot):
        for rp in arm.ring_pools:
            rp[slot] = float("nan")

    def prefill(self, arm, layer, S, toks, p0, ckpt_blk):
        cfg = self.cfg
        A_log, dt_bias = self.params[layer]
        S = torch.zeros(cfg.heads, DV, DK, device=self.dev) if S is None else S.to(self.dev)
        for i, tok in enumerate(toks):
            S, _ = ref_step(S, tok, A_log, dt_bias)
            n = p0 + i + 1
            if n % cfg.bs == 0:
                self.write(arm, layer, ckpt_blk(n // cfg.bs - 1), S)
        return S

    def _window(self, wins):
        def st(name):
            t = torch.stack([torch.stack([tok[name] for tok in w]) for w in wins])
            return t.to(self.dev)

        q = st("q")  # [B, T, H, DK]
        k = st("k")  # [B, T, 3, H, DK]
        v = st("v")
        a = st("a")  # [B, T, H]
        b = st("b")  # [B, T, 3, H]
        return q, k, v, a, b

    def _i32(self, xs):
        return torch.tensor(xs, dtype=torch.int32, device=self.dev)

    def verify(self, arm, layer, rows, config=None):
        cfg = self.cfg
        A_log, dt_bias = self.params[layer]
        q, k, v, a, b = self._window([r.win for r in rows])
        out = torch.zeros(len(rows), cfg.T, cfg.heads, DV, dtype=torch.bfloat16,
                          device=self.dev)
        if arm.replay:
            self.gdp_replay.gdp_recur_replay(
                q, k, v, arm.pools[layer], self._i32([r.s0 for r in rows]),
                self._i32([r.ring for r in rows]), self._i32([r.acc for r in rows]),
                A_log, a, dt_bias, b, out, config=config or self.config,
                ring_pool=arm.ring_pools[layer],
            )
        else:
            self.gdp_recur.gdp_recur_mtp_cuda(
                q=q, k=k, v=v, initial_state=arm.pools[layer],
                initial_state_indices=self._i32([r.read for r in rows]),
                A_log=A_log, a=a, dt_bias=dt_bias, b=b, output=out,
                ssm_state_indices=self._i32([r.slots for r in rows]),
            )
        return out.cpu()

    def commit(self, arm, mode, rows) -> int:
        cfg = self.cfg
        before = arm.hook.stats[mode].item()
        # A filtered row (-1), as pipeline parallelism leaves them, is skipped.
        idx = torch.tensor([r.slot for r in rows] + [-1], dtype=torch.int64, device=self.dev)
        z = [0] * cfg.max_reqs
        if mode == 0:
            src, c, off = list(z), list(z), list(z)
            for r in rows:
                src[r.slot], c[r.slot], off[r.slot] = r.src_col, r.c, r.src_off
            arm.hook.precopy(idx, len(rows) + 1, self._i32(src), self._i32(c), self._i32(off))
        else:
            acc, c, comp = list(z), list(z), list(z)
            for r in rows:
                acc[r.slot], c[r.slot], comp[r.slot] = r.acc_snap, r.c, r.computed
            arm.hook.postprocess(idx, len(rows) + 1, self._i32(acc), self._i32(c),
                                 self._i32(comp))
        return arm.hook.stats[mode].item() - before

    def probe(self, arm, layer, rows, win):
        """One more window from each live state, in scratch blocks (the top of
        the pool): the snapshot verify reads the live slot; the replay verify
        reads copies of s_0 and the ring."""
        cfg = self.cfg
        if not rows:
            return []
        A_log, dt_bias = self.params[layer]
        pool = arm.pools[layer]
        B = len(rows)
        s1 = [cfg.pool - 1 - 2 * i for i in range(B)]
        s2 = [cfg.pool - 2 - 2 * i for i in range(B)]
        q, k, v, a, b = self._window([win] * B)
        out = torch.zeros(B, cfg.T, cfg.heads, DV, dtype=torch.bfloat16, device=self.dev)
        if arm.replay:
            ring_pool = None
            if arm.pooled:
                # Copies of the rows: the probe must not touch the live rings.
                ring_pool = arm.ring_pools[layer][[ring for *_, ring in rows]].clone()
                s2 = list(range(B))
            for (r, _, s0, ring), x, y in zip(rows, s1, s2):
                pool[x] = pool[s0]
                if not arm.pooled:
                    pool[y] = pool[ring]
            self.gdp_replay.gdp_recur_replay(
                q, k, v, pool, self._i32(s1), self._i32(s2),
                self._i32([r.a for r, _, _, _ in rows]), A_log, a, dt_bias, b, out,
                ring_pool=ring_pool,
            )
        else:
            slots = [[x] + [-1] * cfg.K for x in s1]
            self.gdp_recur.gdp_recur_mtp_cuda(
                q=q, k=k, v=v, initial_state=pool,
                initial_state_indices=self._i32([read for _, read, _, _ in rows]),
                A_log=A_log, a=a, dt_bias=dt_bias, b=b, output=out,
                ssm_state_indices=self._i32(slots),
            )
        return [(r, out[i].cpu(), pool[s1[i]].cpu()) for i, (r, *_) in enumerate(rows)]


# ----------------------------------------------------------------------------
# The scenario driver


def run_scenario(backend: str, K: int, heads: int, bs: int, steps: int, seed: int,
                 layers: int = 1, max_reqs: int = 6, pad_rows: int = 2, pooled: bool = False,
                 **be_kw) -> dict:
    cfg = Cfg(K=K, heads=heads, bs=bs, layers=layers, max_reqs=max_reqs)
    be = CpuBackend(cfg, seed) if backend == "cpu" else CudaBackend(cfg, seed, **be_kw)
    replay = Arm("replay_pool" if pooled else "replay", be, cfg, seed)
    arms = [Arm("snapshot", be, cfg, seed), replay]
    truth = Truth([(A.cpu(), d.cpu()) for A, d in be.params], bs) if backend == "cpu" else None
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed + 2)
    T = cfg.T
    streams: list[Stream] = []
    live: dict[int, Stream] = {}
    counts = dict.fromkeys(
        ("steps", "rows", "rows_replaying", "accept_1", "accept_all", "ragged",
         "restarts", "new_turns", "forks", "hits", "hits_on_decode_states",
         "boundary_states", "live_checks"), 0)

    def new_stream(parent=None, fork_at=0):
        s = Stream(len(streams), heads, seed * 1000 + len(streams), parent, fork_at)
        if parent is not None:
            s.frontier = fork_at
        streams.append(s)
        return s

    def check_boundaries(keys):
        for key in keys:
            blks = [arm.cache[key][0] for arm in arms]
            for layer in range(layers):
                a_s = arms[0].records[(layer, blks[0][layer])]
                a_r = arms[1].records[(layer, blks[1][layer])]
                assert torch.equal(a_s, a_r), f"boundary state {key} layer {layer}"
                if truth is not None:
                    stream = next(s for s in streams if s.key(key[1]) == key)
                    assert torch.equal(a_s, truth.state(stream, layer, key[1])), key
            counts["boundary_states"] += 1

    def start(slot, stream, upto):
        hits = [arm.lookup(stream, upto) for arm in arms]
        assert hits[0] == hits[1]
        hit = hits[0]
        if hit:
            counts["hits"] += 1
            counts["hits_on_decode_states"] += arms[1].cache[stream.key(hit)][1] == "decode"
        rest, chunks = upto - hit, []
        while rest:
            n = min(rest, rng.choice([rest, rng.randint(1, 2 * bs)]))
            chunks.append(n)
            rest -= n
        keys = [arm.start(slot, stream, upto, hit, chunks) for arm in arms]
        assert keys[0] == keys[1]
        check_boundaries(keys[0])
        live[slot] = stream
        stream.frontier = max(stream.frontier, upto)

    def stop(slot):
        for arm in arms:
            arm.release(slot)
        return live.pop(slot)

    for _ in range(steps):
        # Admissions: a new session, a later turn of an idle one, or a fork
        # sharing a prefix that another request has decoded past.
        free_slots = [s for s in range(max_reqs) if s not in live]
        if free_slots and rng.random() < 0.6:
            slot = free_slots[0]
            idle = [s for s in streams
                    if s not in live.values() and 0 < s.frontier < 20 * bs]
            u = rng.random()
            if idle and u < 0.35:
                s = rng.choice(idle)
                counts["new_turns"] += 1
                start(slot, s, s.frontier + rng.randint(1, 2 * bs))
            elif streams and u < 0.6:
                parent = rng.choice(streams)
                if parent.frontier > bs:
                    fork_at = rng.randint(bs, parent.frontier)
                    s = new_stream(parent, fork_at)
                    counts["forks"] += 1
                    start(slot, s, fork_at + rng.randint(1, bs))
            else:
                start(slot, new_stream(), rng.randint(1, 3 * bs))
        # Preemption (resume from the cache with the pending token recomputed)
        # and finish.
        for slot in list(live):
            u = rng.random()
            if u < 0.03:
                s, p0 = live[slot], arms[0].reqs[slot].p0
                stop(slot)
                counts["restarts"] += 1
                start(slot, s, p0 + 1)
            elif u < 0.05 or arms[0].reqs[slot].p0 > 24 * bs:
                stop(slot)
        # A verify step over the scheduled requests.
        specs = []
        for slot in sorted(live):
            if rng.random() < 0.1:
                continue  # not scheduled this step
            r, s = arms[0].reqs[slot], live[slot]
            L = T if rng.random() < 0.8 else rng.randint(1, T - 1)
            u = rng.random()
            acc = 1 if u < 0.25 else L if u < 0.5 else rng.randint(1, L)
            win = [s.tok(r.p0)]
            for t in range(1, T):
                if t >= L:
                    win.append(zero_token(heads))
                elif t < acc:
                    win.append(s.tok(r.p0 + t))
                else:
                    win.append(rand_token(gen, heads))  # a rejected draft
            specs.append((slot, win, L, acc))
            counts["rows"] += 1
            counts["rows_replaying"] += arms[1].reqs[slot].a > 1
            counts["accept_1"] += acc == 1
            counts["accept_all"] += acc == L == T
            counts["ragged"] += L < T
        if not specs:
            continue
        counts["steps"] += 1
        p0s = [arms[0].reqs[slot].p0 for slot, *_ in specs]
        res = [arm.decode(specs, pad_rows) for arm in arms]
        for layer in range(layers):
            o_s, o_r = res[0][0][layer], res[1][0][layer]
            for i, (slot, _, L, acc) in enumerate(specs):
                assert torch.equal(o_s[i, :L], o_r[i, :L]), f"outputs, row {i} layer {layer}"
                if truth is not None:
                    for t in range(acc):
                        ref = truth.out(live[slot], layer, p0s[i] + t)
                        assert torch.equal(o_s[i, t], ref), f"truth output row {i} t {t}"
        assert res[0][1] == res[1][1]
        check_boundaries(res[0][1])
        for slot, *_ in specs:
            live[slot].frontier = max(live[slot].frontier, arms[0].reqs[slot].p0)
        # Live states, one window further.
        probe = [rand_token(gen, heads) for _ in range(T)]
        lc = [arm.live_check(probe) for arm in arms]
        for key, (out_s, S_s) in lc[0].items():
            out_r, S_r = lc[1][key]
            assert torch.equal(S_s, S_r), f"live state {key}"
            assert torch.equal(out_s, out_r), f"probe outputs {key}"
            if truth is not None:
                slot, layer = key
                ref = truth.state(live[slot], layer, arms[0].reqs[slot].p0)
                assert torch.equal(S_s, ref), f"truth live state {key}"
            counts["live_checks"] += 1

    # Cached blocks keep their states; the null block is never written.
    for arm in arms:
        for (layer, blk), S in arm.records.items():
            assert torch.equal(be.read(arm, layer, blk), S), f"cached block {blk} changed"
        for layer in range(layers):
            assert (be.read(arm, layer, NULL) == 7.0).all(), "null block written"
    counts.update({f"replay_{k}": v for k, v in arms[1].stats.items()})
    return counts


def _assert_coverage(c: dict):
    for k in ("rows_replaying", "accept_1", "accept_all", "ragged", "restarts", "hits",
              "hits_on_decode_states", "boundary_states", "replay_precopy",
              "replay_postprocess", "replay_postprocess_in_place"):
        assert c[k] > 0, (k, c)


# ----------------------------------------------------------------------------
# Tests

CPU_CASES = [(2, 16, 0), (3, 16, 1), (5, 16, 2), (3, 8, 3)]


def _cpu_case(K, bs, seed, steps=150, pooled=False):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # tiny ops: threads only add overhead
    try:
        c = run_scenario("cpu", K=K, heads=2, bs=bs, steps=steps, seed=seed, pooled=pooled)
    finally:
        torch.set_num_threads(threads)
    _assert_coverage(c)
    return c


if pytest is not None:

    @pytest.mark.parametrize("pooled", [False, True])
    @pytest.mark.parametrize(("K", "bs", "seed"), CPU_CASES)
    def test_replay_contract_matches_snapshot_contract_cpu(K, bs, seed, pooled):
        _cpu_case(K, bs, seed, pooled=pooled)

    cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

    @cuda
    @pytest.mark.parametrize("pooled", [False, True])
    @pytest.mark.parametrize(("K", "heads", "layers", "strided"),
                             [(2, 8, 2, True), (3, 8, 2, False), (5, 8, 1, True),
                              (3, 40, 1, True)])
    def test_replay_contract_matches_snapshot_contract_cuda(K, heads, layers, strided,
                                                            pooled):
        c = run_scenario("cuda", K=K, heads=heads, bs=16, steps=200, seed=K * 7 + heads,
                         layers=layers, strided=strided, pooled=pooled)
        _assert_coverage(c)

    @cuda
    @pytest.mark.parametrize("K", [2, 3, 5, 7])
    @pytest.mark.parametrize(("batch", "heads"), [(3, 8), (40, 40)])
    def test_replay_verify_tiles_and_graph(K, batch, heads):
        _kernel_steps(K, batch, heads)


def _kernel_steps(K: int, batch: int, heads: int, steps: int = 6, seed: int = 0):
    """The replay verify, every tile and a CUDA-graph replay of it, against the
    snapshot verify over consecutive windows with random acceptance (no block
    crossings: the same W slots per row, as within one block). Rows 0 and 1
    are padding (read slot -1). Also the kernel-problem entry point
    (gdp_replay_kf.problem_run) with a separate ring pool."""
    from vllm.models.nemotron_shortcut.nvidia import gdp_recur, gdp_replay, gdp_replay_kf

    dev = torch.device("cuda")
    T = K + 1
    g = torch.Generator().manual_seed(seed)
    cfg = Cfg(K=K, heads=heads, bs=1 << 20)
    be = CudaBackend(cfg, seed, strided=True)
    A_log, dt_bias = be.params[0]
    B = batch + 2
    P = 2 + B * (T + 1)
    init = torch.randn(B, heads, DV, DK, generator=g) * 0.02

    def pool():
        t = torch.zeros(P, heads, DV, DK, device=dev)
        t[NULL] = 7.0
        return t

    snap, rep = pool(), pool()
    slots = torch.arange(2, 2 + B * T, dtype=torch.int32).view(B, T)
    s0 = (2 + B * T + torch.arange(B)).to(torch.int32)
    ring = slots[:, K].clone()  # the replay's ring: its last speculative slot
    snap[slots[:, 0].long()] = init.to(dev)
    rep[s0.long()] = init.to(dev)
    pad = torch.zeros(B, dtype=torch.bool)
    pad[:2] = True
    s0_dev = s0.masked_fill(pad, -1).to(dev)
    ring_dev = ring.masked_fill(pad, -1).to(dev)
    acc = torch.ones(B, dtype=torch.int32)
    lanes = gdp_recur.cake_lanes(T)
    tiles = [(1, lanes), (2, lanes)] + ([(4, 8)] if lanes == 8 else [])
    reps = {t: rep.clone() for t in tiles}
    graph_pool = rep.clone()
    # The kernel-problem entry point with a ring pool of its own (not a view of
    # the state pool, and another slot stride): the layout a standalone kernel
    # problem passes.
    sep = rep.clone()
    sep_ring = torch.zeros(P, K, heads, gdp_replay.RING_ENTRY, dtype=torch.bfloat16, device=dev)
    static = None
    for step in range(steps):
        wins = [[rand_token(g, heads) for _ in range(T)] for _ in range(B)]
        q, k, v, a, b = be._window(wins)
        read = slots.gather(1, (acc.long() - 1)[:, None]).squeeze(1).masked_fill(pad, -1)
        out_s = torch.zeros(B, T, heads, DV, dtype=torch.bfloat16, device=dev)
        gdp_recur.gdp_recur_mtp_cuda(
            q=q, k=k, v=v, initial_state=snap, initial_state_indices=read.to(dev),
            A_log=A_log, a=a, dt_bias=dt_bias, b=b, output=out_s,
            ssm_state_indices=slots.masked_fill(pad[:, None], -1).to(dev),
        )
        acc_dev = acc.to(dev)
        for tile, p in reps.items():
            out_r = torch.zeros_like(out_s)
            gdp_replay.gdp_recur_replay(q, k, v, p, s0_dev, ring_dev, acc_dev, A_log, a,
                                        dt_bias, b, out_r, config=tile)
            assert torch.equal(out_r[2:], out_s[2:]), (step, tile)
            assert not out_r[:2].any(), "padded rows"
            assert torch.equal(p[s0[2:].long()], snap[slots[2:, 0].long()]), (step, tile)
        out_p = torch.full_like(out_s, float("nan"))  # poisoned, as a kernel-problem harness passes it
        gdp_replay_kf.problem_run(q, k, v, a, b, A_log, dt_bias, sep, sep_ring, s0_dev, ring_dev,
                                  acc_dev, out_p)
        assert torch.equal(out_p[2:], out_s[2:]), ("problem_run", step)
        assert torch.equal(out_p[:2], torch.zeros_like(out_p[:2])), "padded rows: zero outputs"
        assert torch.equal(sep[s0[2:].long()], snap[slots[2:, 0].long()]), ("problem_run", step)
        aliased = gdp_replay.ring_pool_view(reps[tiles[0]], K)
        assert torch.equal(sep_ring[ring[2:].long()], aliased[ring[2:].long()]), ("ring", step)
        # The same step as a CUDA-graph replay on static buffers.
        if static is None:
            static = [t.clone() for t in (q, k, v, a, b, acc_dev)]
            static.append(torch.zeros_like(out_s))
            # Warm up on a throwaway pool (the replay writes in place).
            scratch = graph_pool.clone()
            gdp_replay.gdp_recur_replay(*static[:3], scratch, s0_dev, ring_dev, static[5],
                                        A_log, static[3], dt_bias, static[4], static[6])
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                gdp_replay.gdp_recur_replay(*static[:3], graph_pool, s0_dev, ring_dev,
                                            static[5], A_log, static[3], dt_bias,
                                            static[4], static[6])
        for dst, src in zip(static, (q, k, v, a, b, acc_dev)):
            dst.copy_(src)
        static[6].zero_()
        graph.replay()
        assert torch.equal(static[6][2:], out_s[2:]), ("graph", step)
        assert torch.equal(graph_pool[s0[2:].long()], snap[slots[2:, 0].long()])
        acc = torch.randint(1, T + 1, (B,), generator=g, dtype=torch.int32)
        acc[2] = 1  # nothing accepted
        if B > 3:
            acc[3] = T  # every draft accepted
    for p in [*reps.values(), graph_pool]:
        assert (p[NULL] == 7.0).all()


def main(argv: list[str]) -> int:
    steps = int(argv[argv.index("--steps") + 1]) if "--steps" in argv else 150
    for pooled in (False, True):
        for K, bs, seed in CPU_CASES:
            c = _cpu_case(K, bs, seed, steps, pooled=pooled)
            print(f"cpu pooled={pooled} K={K} bs={bs} seed={seed}: OK {c}", flush=True)
    if "--cuda" in argv:
        for pooled in (False, True):
            for K, heads, layers, strided in [(2, 8, 2, True), (3, 8, 2, False),
                                              (5, 8, 1, True), (3, 40, 1, True)]:
                c = run_scenario("cuda", K=K, heads=heads, bs=16, steps=200,
                                 seed=K * 7 + heads, layers=layers, strided=strided,
                                 pooled=pooled)
                _assert_coverage(c)
                print(f"cuda pooled={pooled} K={K} H={heads} layers={layers}: OK {c}",
                      flush=True)
        for K in (2, 3, 5, 7):
            for batch, heads in ((3, 8), (40, 40)):
                _kernel_steps(K, batch, heads)
                print(f"cuda kernel steps K={K} B={batch} H={heads}: OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

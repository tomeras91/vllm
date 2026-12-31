# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-step timestamps for checking cross-rank skew without a profiler.

Diagnostic, off unless VLLM_NS_STEP_TRACE_DIR is set. Each worker then appends
one JSON line per executed step to
`<dir>/step_trace_dev<device>_pid<pid>.jsonl`:

- "t": host CLOCK_MONOTONIC ns at the points below (0 where the step did not
  reach one). CLOCK_MONOTONIC is shared by the processes of a node, so the
  ranks of one node compare directly.
  x0 execute_model entry; g0 / g1 just before / after the main forward launch;
  s0 sample_tokens entry; d0 / d1 just before / after the drafter launch;
  s1 sample_tokens exit.
- "idle": whether the compute stream had no pending work when the host reached
  g0 / d0, i.e. whether the GPU was waiting for this host there.
- "gpu_ms": CUDA event times on the compute stream. "main" g0 -> g1 (the main
  forward, waits inside its collectives included), "post" g1 -> d0, "draft"
  d0 -> d1, "period" g0 -> the next step's g0.
- "n": the step's scheduled tokens; "full": whether the forward replayed a
  FULL CUDA graph.

Nothing synchronizes: a step's line is written once its events and the next
step's g0 event have completed; lines are flushed every 64 steps.
"""

import atexit
import json
import os
import time
from typing import Any

import torch

import vllm.envs as envs

POINTS = ("x0", "g0", "g1", "s0", "d0", "d1", "s1")
_INDEX = {name: i for i, name in enumerate(POINTS)}
_EVENT_POINTS = ("g0", "g1", "d0", "d1")
_IDLE_POINTS = {"g0": 0, "d0": 1}
_FLUSH_EVERY = 64


class StepTrace:
    def __init__(self, directory: str) -> None:
        self.directory = directory
        self.path: str | None = None
        self.step = 0
        self.current: dict[str, Any] | None = None
        self.pending: list[dict[str, Any]] = []
        self.lines: list[str] = []
        self.pool: list[torch.cuda.Event] = []
        atexit.register(self.flush)

    def _event(self) -> torch.cuda.Event:
        event = self.pool.pop() if self.pool else torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def begin(self) -> None:
        """execute_model entry of a real (non-dummy) step."""
        now = time.monotonic_ns()
        if self.current is not None:
            self.pending.append(self.current)
        self.current = {
            "k": self.step,
            "t": [0] * len(POINTS),
            "idle": [None, None],
            "ev": {},
            "n": 0,
            "full": False,
        }
        self.current["t"][0] = now
        self.step += 1
        self._resolve()

    def mark(
        self, point: str, num_tokens: int | None = None, full: bool | None = None
    ) -> None:
        record = self.current
        if record is None:
            return
        now = time.monotonic_ns()
        slot = _IDLE_POINTS.get(point)
        if slot is not None:
            record["idle"][slot] = bool(torch.cuda.current_stream().query())
        if point in _EVENT_POINTS:
            record["ev"][point] = self._event()
        record["t"][_INDEX[point]] = now
        if num_tokens is not None:
            record["n"] = int(num_tokens)
        if full is not None:
            record["full"] = bool(full)
        if point == "s1":
            self.pending.append(record)
            self.current = None

    def _resolve(self) -> None:
        # Oldest first; stop at the first record whose events are not done.
        while len(self.pending) >= 2 or (
            self.pending and self.current is not None and self.current["ev"]
        ):
            record = self.pending[0]
            following = self.pending[1] if len(self.pending) > 1 else self.current
            assert following is not None
            events = record["ev"]
            if any(not e.query() for e in events.values()):
                return
            next_g0 = following["ev"].get("g0")
            if next_g0 is not None and not next_g0.query():
                return
            self.pending.pop(0)
            gpu: dict[str, float] = {}
            for name, (a, b) in (
                ("main", ("g0", "g1")),
                ("post", ("g1", "d0")),
                ("draft", ("d0", "d1")),
            ):
                if a in events and b in events:
                    gpu[name] = round(events[a].elapsed_time(events[b]), 4)
            if "g0" in events and next_g0 is not None:
                gpu["period"] = round(events["g0"].elapsed_time(next_g0), 4)
            self.lines.append(
                json.dumps(
                    {
                        "k": record["k"],
                        "t": record["t"],
                        "idle": record["idle"],
                        "gpu_ms": gpu,
                        "n": record["n"],
                        "full": record["full"],
                    }
                )
            )
            self.pool.extend(events.values())
            if len(self.lines) >= _FLUSH_EVERY:
                self.flush()

    def flush(self) -> None:
        if not self.lines:
            return
        if self.path is None:
            os.makedirs(self.directory, exist_ok=True)
            device = torch.cuda.current_device() if torch.cuda.is_available() else -1
            self.path = os.path.join(
                self.directory, f"step_trace_dev{device}_pid{os.getpid()}.jsonl"
            )
        with open(self.path, "a") as f:
            f.write("\n".join(self.lines) + "\n")
        self.lines = []


_TRACE: StepTrace | None = None


def get_step_trace() -> StepTrace | None:
    """The worker's step trace, or None when VLLM_NS_STEP_TRACE_DIR is unset."""
    global _TRACE
    if _TRACE is None and envs.VLLM_NS_STEP_TRACE_DIR:
        _TRACE = StepTrace(envs.VLLM_NS_STEP_TRACE_DIR)
    return _TRACE

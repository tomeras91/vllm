# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import inspect
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.spec_decode.eagle.utils import load_eagle_model
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)

# Position of `dp_sync_state` in propose(), for callers that pass it by position.
_DP_SYNC_ARG = (
    list(inspect.signature(TargetDependentARSpeculator.propose).parameters).index(
        "dp_sync_state"
    )
    - 1
)


class MTPSpeculator(TargetDependentARSpeculator):
    share_mtp_topk_indices: bool = False
    # A draft model whose greedy top-token reduction exchanges a fixed number
    # of rows across DP ranks learns that bound before every proposal.
    _draft_rows_hook: Callable[..., None] | None = None

    def load_draft_model(
        self,
        target_model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> nn.Module:
        draft_model = load_eagle_model(target_model, self.vllm_config)
        if hasattr(draft_model.model, "set_prefill_rows"):
            # bind before capture; replay reads the indices updated in place
            # by prepare_prefill_inputs, including rejected and padded rows.
            draft_model.model.set_prefill_rows(self.last_token_indices)
        spec_config = self.vllm_config.speculative_config
        if (
            spec_config is not None
            and spec_config.use_local_argmax_reduction is None
            and not self.use_draft_logits
            and not self.use_acceptance_estimator
        ):
            self.use_local_argmax_reduction = getattr(
                draft_model, "prefer_local_argmax_reduction", False
            )
        self._draft_rows_hook = (
            getattr(draft_model, "set_draft_rows_bound", None)
            if self.use_local_argmax_reduction
            else None
        )
        draft_hf_config = (
            spec_config.draft_model_config.hf_config
            if spec_config is not None
            else None
        )
        # Detect index_share_for_mtp_iteration. When True, the proposer
        # toggles skip_topk so step 0 computes MTP's own indices and
        # steps 1+ reuse them.
        self.share_mtp_topk_indices = (
            self.vllm_config.parallel_config.prefill_context_parallel_size == 1
            and getattr(draft_hf_config, "index_share_for_mtp_iteration", False)
            and hasattr(draft_model.model, "set_skip_topk")
            and hasattr(draft_model.model, "compact_topk_indices")
        )
        self.set_prefill_read_rows = getattr(
            draft_model.model, "set_prefill_read_rows", None
        )
        return draft_model

    def _prefill(
        self,
        num_reqs: int,
        num_tokens: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        **kwargs,
    ) -> None:
        args = (
            num_reqs,
            num_tokens,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        if self.set_prefill_read_rows is None:
            return super()._prefill(*args, **kwargs)
        # A view of the buffer that prepare_prefill_inputs updates in place
        # (0s past the batch's requests). A capture passes the graph's request
        # bound, so replays read every row. With DP, every rank must pass the
        # same count, so an eager or piecewise step passes the request cap.
        bound = num_reqs
        if self.dp_size > 1 and cudagraph_runtime_mode != CUDAGraphMode.FULL:
            bound = self.max_num_reqs
        self.set_prefill_read_rows(self.last_token_indices[:bound])
        try:
            super()._prefill(*args, **kwargs)
        finally:
            self.set_prefill_read_rows(None)

    def capture(self) -> None:
        # Graphs are captured in lockstep, with the same rows on every rank.
        if self._draft_rows_hook is not None:
            self._draft_rows_hook(None, capturing=True)
        try:
            super().capture()
        finally:
            if self._draft_rows_hook is not None:
                self._draft_rows_hook(None)

    def propose(self, *args, **kwargs) -> torch.Tensor:
        if self._draft_rows_hook is not None:
            if "dp_sync_state" in kwargs:
                dp_sync_state = kwargs["dp_sync_state"]
            else:
                dp_sync_state = (
                    args[_DP_SYNC_ARG] if len(args) > _DP_SYNC_ARG else None
                )
            # The DP-agreed bound on any rank's real requests; None without
            # a DP sync.
            self._draft_rows_hook(
                dp_sync_state.num_reqs if dp_sync_state is not None else None
            )
        return super().propose(*args, **kwargs)

    def on_prefill_begin(self, num_reqs: int) -> None:
        # Step 0 computes its own top-k. Unconditional, so a step that died
        # midway cannot leave reuse mode on.
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(False)

    def on_prefill_end(self, num_reqs: int) -> None:
        # Step 0 (prefill) wrote topk indices for every query token in the
        # multi-token batch. Compact them down to each request's last token so
        # steps 1+ can reuse them from the shared buffer.
        if self.share_mtp_topk_indices and self.num_speculative_steps > 1:
            self.model.model.compact_topk_indices(self.last_token_indices[:num_reqs])

    def on_multi_step_decode_begin(self, num_reqs: int) -> None:
        # Switch to reuse mode so draft steps 1+ skip the indexer op and read
        # the indices that step 0 wrote into the shared buffer.
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(True)

    def on_multi_step_decode_end(self, num_reqs: int) -> None:
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(False)

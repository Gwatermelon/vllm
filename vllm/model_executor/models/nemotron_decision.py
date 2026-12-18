# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bidirectional Ministral backbone for NemotronForDecision checkpoints, and
its packed read: FlashAttention over the sequences of `nemotron_packed_layout`
and the model state that feeds it."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.models.llama import (
    LlamaDecoderLayer,
    LlamaForCausalLM,
    LlamaModel,
)
from vllm.model_executor.models.mistral import MistralAttention
from vllm.model_executor.models.nemotron_packed_layout import (
    MAX_KEY_ROWS,
    cannot_pack,
    packed_sequences,
    segment_lengths,
    segment_positions,
    sequence_groups,
)
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import AttentionCGSupport, AttentionType
from vllm.v1.attention.backends import flash_attn
from vllm.v1.attention.backends.flash_attn import (
    FlashAttentionBackend,
    FlashAttentionImpl,
    FlashAttentionMetadata,
)
from vllm.v1.attention.ops.merge_attn_states import merge_attn_states
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_states.encoder_only import EncoderOnlyModelState
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.states import RequestState


@dataclass(slots=True)
class PackedAttention:
    """One attention call of a step that holds packed reads: consecutive
    sequences, each with its own keys."""

    rows: slice
    """The call's query rows."""
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    kv_rows: torch.Tensor
    """The key and value rows of every sequence, one sequence after another."""
    max_seqlen_q: int
    max_seqlen_k: int


@dataclass(slots=True)
class SharedStateAttention:
    """One self-attention per segment and one state read per packed request."""

    cu_seqlens: torch.Tensor
    max_seqlen: int
    # State rows, question rows, and their local cumulative lengths.
    spans: list[tuple[slice, slice, torch.Tensor, torch.Tensor]]

    def run(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        scale: float,
        softcap: float,
        fa_version: int,
    ) -> torch.Tensor:
        # Each token first attends only to its own contiguous segment.
        _, local_lse = flash_attn.flash_attn_varlen_func(
            q=query,
            k=key,
            v=value,
            out=output,
            cu_seqlens_q=self.cu_seqlens,
            cu_seqlens_k=self.cu_seqlens,
            max_seqlen_q=self.max_seqlen,
            max_seqlen_k=self.max_seqlen,
            softmax_scale=scale,
            softcap=softcap,
            causal=False,
            fa_version=fa_version,
            return_softmax_lse=True,
        )
        for state, questions, cu_q, cu_k in self.spans:
            # All questions read the same K/V view. Merge only the question rows.
            shared, shared_lse = flash_attn.flash_attn_varlen_func(
                q=query[questions],
                k=key[state],
                v=value[state],
                cu_seqlens_q=cu_q,
                cu_seqlens_k=cu_k,
                max_seqlen_q=questions.stop - questions.start,
                max_seqlen_k=state.stop - state.start,
                softmax_scale=scale,
                softcap=softcap,
                causal=False,
                fa_version=fa_version,
                return_softmax_lse=True,
            )
            merge_attn_states(
                output[questions],
                output[questions],
                local_lse[:, questions].contiguous(),
                shared,
                shared_lse,
            )
        return output


def packed_attention(
    query_start_loc: list[int],
    layouts: list[list[int] | None],
    device: torch.device,
    max_key_rows: int = MAX_KEY_ROWS,
    *,
    share_state: bool = False,
) -> list[PackedAttention] | SharedStateAttention:
    """Plan shared reads or bound each gather by `max_key_rows`."""
    # The extra attention and merge launches pay off for many short questions
    # on a long state. Keep a mixed step on the gather path if any read is small.
    reads = [layout for layout in layouts if layout is not None]
    if (
        share_state
        and reads
        and all(
            len(layout) - 1 >= 16 and layout[0] >= 1024 and max(layout[1:]) <= 32
            for layout in reads
        )
    ):
        lens = []
        spans = []
        for start, end, layout in zip(query_start_loc, query_start_loc[1:], layouts):
            if layout is None:
                lens.append(end - start)
                continue
            lens.extend(layout)
            split = start + layout[0]
            spans.append(
                (
                    slice(start, split),
                    slice(split, end),
                    _cu_seqlens([end - split], device),
                    _cu_seqlens([layout[0]], device),
                )
            )
        return SharedStateAttention(_cu_seqlens(lens, device), max(lens), spans)

    q_lens, k_lens, kv_rows = packed_sequences(query_start_loc, layouts)
    q_ends = np.cumsum([0, *q_lens])
    k_ends = np.cumsum([0, *k_lens])
    calls = []
    for first, last in sequence_groups(k_lens, max_key_rows):
        calls.append(
            PackedAttention(
                rows=slice(int(q_ends[first]), int(q_ends[last])),
                cu_seqlens_q=_cu_seqlens(q_lens[first:last], device),
                cu_seqlens_k=_cu_seqlens(k_lens[first:last], device),
                kv_rows=async_tensor_h2d(kv_rows[k_ends[first] : k_ends[last]], device),
                max_seqlen_q=max(q_lens[first:last]),
                max_seqlen_k=max(k_lens[first:last]),
            )
        )
    return calls


def _cu_seqlens(lens: list[int], device: torch.device) -> torch.Tensor:
    return async_tensor_h2d(np.cumsum([0, *lens], dtype=np.int32), device)


class NemotronPackedReadImpl(FlashAttentionImpl):
    def _forward_encoder_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        layer: torch.nn.Module,
    ) -> torch.Tensor:
        packed = getattr(attn_metadata, "packed", None)
        if packed is None:
            return super()._forward_encoder_attention(
                query, key, value, output, attn_metadata, layer
            )
        assert self.vllm_flash_attn_version is not None
        if isinstance(packed, SharedStateAttention):
            return packed.run(
                query,
                key,
                value,
                output,
                self.scale,
                self.logits_soft_cap,
                self.vllm_flash_attn_version,
            )
        # The call of the base class, with each sequence's own keys.
        for call in packed:
            descale_shape = (call.cu_seqlens_q.shape[0] - 1, self.num_kv_heads)
            flash_attn.flash_attn_varlen_func(
                q=query[call.rows],
                k=key.index_select(0, call.kv_rows),
                v=value.index_select(0, call.kv_rows),
                out=output[call.rows],
                cu_seqlens_q=call.cu_seqlens_q,
                cu_seqlens_k=call.cu_seqlens_k,
                max_seqlen_q=call.max_seqlen_q,
                max_seqlen_k=call.max_seqlen_k,
                softmax_scale=self.scale,
                causal=False,
                alibi_slopes=self.alibi_slopes,
                window_size=None,
                softcap=self.logits_soft_cap,
                fa_version=self.vllm_flash_attn_version,
                q_descale=layer._q_scale.expand(descale_shape)  # type: ignore[operator]
                if self.supports_quant_query_input
                else None,
                k_descale=layer._k_scale.expand(descale_shape),  # type: ignore[operator]
                v_descale=layer._v_scale.expand(descale_shape),  # type: ignore[operator]
                num_splits=1 if self.batch_invariant_enabled else 0,
                s_aux=self.sinks,
            )
        return output


class NemotronPackedReadBackend(FlashAttentionBackend):
    """FlashAttention whose encoder attention also runs packed reads."""

    @staticmethod
    def get_impl_cls() -> type[FlashAttentionImpl]:
        return NemotronPackedReadImpl


class NemotronPackedReadModelState(EncoderOnlyModelState):
    """Encoder-only state that also runs packed reads: restarts each
    question's positions and gives the attention its sequences."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        layers = get_layers_from_vllm_config(self.vllm_config, Attention)
        self.share_state = (
            self.device.type == "cuda"
            and bool(layers)
            and all(
                isinstance(layer.impl, NemotronPackedReadImpl)
                and layer.impl.vllm_flash_attn_version == 2
                and layer.impl.sinks is None
                and layer.impl.alibi_slopes is None
                and not layer.impl.batch_invariant_enabled
                for layer in layers.values()
            )
        )
        # req_id -> segment lengths and the position of every prompt token
        self.layouts: dict[str, tuple[list[int], torch.Tensor]] = {}

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        lengths = segment_lengths(
            new_req_data.sampling_params, new_req_data.prompt_token_ids
        )
        if lengths is not None:
            self.layouts[new_req_data.req_id] = (lengths, segment_positions(lengths))

    def remove_request(self, req_id: str) -> None:
        super().remove_request(req_id)
        self.layouts.pop(req_id, None)

    def get_additional_cg_support(self) -> tuple[AttentionCGSupport, str | None]:
        support, backend = super().get_additional_cg_support()
        if support == AttentionCGSupport.ALWAYS:
            # A full graph replays the sequences of its capture.
            return AttentionCGSupport.UNIFORM_BATCH, NemotronPackedReadBackend.__name__
        return support, backend

    def _scheduled_layouts(
        self, input_batch: InputBatch
    ) -> list[tuple[list[int], torch.Tensor] | None] | None:
        """The layout of each request of the step that runs a whole packed
        prompt; None when the step has no such request."""
        if not self.layouts:
            return None
        layouts = [
            layout
            if (layout := self.layouts.get(req_id)) is not None
            and input_batch.num_computed_tokens_np[i] == 0
            and input_batch.num_scheduled_tokens[i] == len(layout[1])
            else None
            for i, req_id in enumerate(input_batch.req_ids)
        ]
        return layouts if any(layout is not None for layout in layouts) else None

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, torch.Tensor | None]:
        model_inputs = super().prepare_inputs(input_batch, req_states)
        layouts = self._scheduled_layouts(input_batch)
        if layouts is not None:
            # In place: CUDA graphs replay the address of the runner's buffer.
            for start, layout in zip(input_batch.query_start_loc_np, layouts):
                if layout is not None:
                    positions = layout[1]
                    async_tensor_h2d(
                        positions,
                        out=input_batch.positions[start : start + len(positions)],
                    )
        return model_inputs

    def _build_encoder_attn_metadata(
        self, input_batch: InputBatch, cudagraph_mode: CUDAGraphMode, for_capture: bool
    ) -> dict[str, Any]:
        attn_metadata = super()._build_encoder_attn_metadata(
            input_batch, cudagraph_mode, for_capture
        )
        layouts = None if for_capture else self._scheduled_layouts(input_batch)
        if layouts is None:
            return attn_metadata
        assert cudagraph_mode != CUDAGraphMode.FULL, "a packed read in a full graph"
        packed = packed_attention(
            input_batch.query_start_loc_np[: input_batch.num_reqs + 1].tolist(),
            [None if layout is None else layout[0] for layout in layouts],
            self.device,
            share_state=self.share_state,
        )
        for metadata in attn_metadata.values():
            metadata.packed = packed
        return attn_metadata


class NemotronDecisionAttention(MistralAttention):
    def _get_llama_4_attn_scale(self, positions: torch.Tensor) -> torch.Tensor:
        # Ministral3 rounds the scale to the query dtype before multiplying.
        return super()._get_llama_4_attn_scale(positions).to(self.rotary_emb.dtype)


class NemotronPackedReadAttention(NemotronDecisionAttention):
    def __init__(self, **kwargs: Any) -> None:
        if kwargs.get("attn_type") == AttentionType.ENCODER_ONLY:
            kwargs["attn_backend"] = NemotronPackedReadBackend
        super().__init__(**kwargs)


class NemotronDecisionDecoderLayer(LlamaDecoderLayer):
    def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None:
        # Without packed reads the layer has the backend the selector chooses.
        packs = cannot_pack(vllm_config) is None
        super().__init__(
            vllm_config,
            prefix=prefix,
            attn_layer_type=(
                NemotronPackedReadAttention if packs else NemotronDecisionAttention
            ),
        )


class NemotronForDecision(LlamaForCausalLM):
    """Score the final prompt position with the checkpoint's vocabulary head."""

    hf_to_vllm_mapper = LlamaModel.hf_to_vllm_mapper | WeightsMapper(
        orig_to_new_prefix={"encoder.": "model.", "diffusion_head.": "lm_head."}
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(
            vllm_config=vllm_config,
            prefix=prefix,
            layer_type=NemotronDecisionDecoderLayer,
        )
        if cannot_pack(vllm_config) is None:
            # Otherwise the model runner resolves the stock encoder-only state.
            self.get_model_state_cls = self._packed_read_model_state_cls

    @staticmethod
    def _packed_read_model_state_cls() -> type[ModelState]:
        return NemotronPackedReadModelState

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return AutoWeightsLoader(self).load_weights(
            weights, mapper=self.hf_to_vllm_mapper
        )

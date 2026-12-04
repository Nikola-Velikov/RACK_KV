"""Hugging Face integration for verified compression-only Llama execution.

The cache stores complete historical blocks with the V1 independent codec and
keeps the configured tail exact. It reconstructs historical tensors before the
stock attention kernel, so this adapter reduces persistent cache storage but
does not claim fewer attention operations or physical payload omission.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import types
from typing import Any

import numpy as np

from ..codec import CompressedBlock, encode_block
from ..config import ExecutionMode, OmissionMode, RACKKVConfig
from ..diagnostics import RACKKVStats
from ..errors import OptionalDependencyError, UnsupportedConfigurationError, UnsupportedModelError

try:
    import torch
    from transformers.cache_utils import Cache
except Exception as exc:  # pragma: no cover - optional dependency boundary
    raise OptionalDependencyError(
        'The Transformers integration requires `pip install "rack-kv[transformers]"`.'
    ) from exc


@dataclass
class _LayerState:
    recent_keys: Any | None = None
    recent_values: Any | None = None
    blocks: list[list[list[CompressedBlock]]] = field(default_factory=list)
    sequence_length: int = 0


class RACKKVCache(Cache):
    """Transformers cache with independent historical block compression.

    Historical data are reconstructed for the stock attention implementation.
    The class therefore makes a storage claim only.
    """

    is_compileable = False

    def __init__(self, config: RACKKVConfig | None = None) -> None:
        self.rack_config = config or RACKKVConfig()
        if self.rack_config.execution_mode is not ExecutionMode.COMPRESSION:
            raise UnsupportedConfigurationError(
                "RACKKVCache integrates compression-only execution; certified skipping uses the explicit certificate API."
            )
        if self.rack_config.omission is not OmissionMode.NONE:
            raise UnsupportedConfigurationError(
                "The stock Transformers attention path cannot claim logical or physical omission."
            )
        self.layers: list[_LayerState] = []
        self.stats = RACKKVStats()
        self._seen_tokens = 0

    def _ensure_layer(self, layer_idx: int) -> _LayerState:
        while len(self.layers) <= layer_idx:
            self.layers.append(_LayerState())
        return self.layers[layer_idx]

    @staticmethod
    def _to_numpy(tensor: Any) -> np.ndarray:
        return tensor.detach().to(device="cpu", dtype=torch.float64).numpy()

    def _initialize_blocks(self, state: _LayerState, batch: int, heads: int) -> None:
        if not state.blocks:
            state.blocks = [[[] for _ in range(heads)] for _ in range(batch)]
        elif len(state.blocks) != batch or any(len(row) != heads for row in state.blocks):
            raise ValueError("batch size and KV head count must remain stable within a cache")

    def _compress_ready_blocks(self, state: _LayerState) -> None:
        limit = self.rack_config.recent_window + self.rack_config.block_size - 1
        while int(state.recent_keys.shape[-2]) > limit:
            width = self.rack_config.block_size
            old_keys = state.recent_keys[..., :width, :]
            old_values = state.recent_values[..., :width, :]
            key_np = self._to_numpy(old_keys)
            value_np = self._to_numpy(old_values)
            block_start = sum(block.block_len for block in state.blocks[0][0])
            for batch_idx in range(key_np.shape[0]):
                for head_idx in range(key_np.shape[1]):
                    block = encode_block(
                        key_np[batch_idx, head_idx], value_np[batch_idx, head_idx],
                        block_start=block_start, precision=self.rack_config.arithmetic_precision,
                    )
                    state.blocks[batch_idx][head_idx].append(block)
                    self.stats.original_bytes += int(old_keys[batch_idx, head_idx].numel() * old_keys.element_size())
                    self.stats.original_bytes += int(old_values[batch_idx, head_idx].numel() * old_values.element_size())
                    self.stats.compressed_payload_bytes += len(block.serialize())
                    self.stats.blocks_encoded += 1
            state.recent_keys = state.recent_keys[..., width:, :]
            state.recent_values = state.recent_values[..., width:, :]

    def _materialize(self, state: _LayerState) -> tuple[Any, Any]:
        if state.recent_keys is None or state.recent_values is None:
            raise RuntimeError("cache layer has not been initialized")
        if not state.blocks or not state.blocks[0][0]:
            return state.recent_keys, state.recent_values
        device = state.recent_keys.device
        key_dtype = state.recent_keys.dtype
        value_dtype = state.recent_values.dtype
        batch_keys: list[Any] = []
        batch_values: list[Any] = []
        for batch_idx, head_rows in enumerate(state.blocks):
            head_keys: list[Any] = []
            head_values: list[Any] = []
            for head_idx, blocks in enumerate(head_rows):
                decoded = [block.decode_block() for block in blocks]
                self.stats.blocks_decoded += len(decoded)
                historical_keys = np.concatenate([item[0] for item in decoded], axis=0)
                historical_values = np.concatenate([item[1] for item in decoded], axis=0)
                key_tensor = torch.as_tensor(historical_keys, device=device, dtype=key_dtype)
                value_tensor = torch.as_tensor(historical_values, device=device, dtype=value_dtype)
                head_keys.append(torch.cat((key_tensor, state.recent_keys[batch_idx, head_idx]), dim=0))
                head_values.append(torch.cat((value_tensor, state.recent_values[batch_idx, head_idx]), dim=0))
            batch_keys.append(torch.stack(head_keys, dim=0))
            batch_values.append(torch.stack(head_values, dim=0))
        return torch.stack(batch_keys, dim=0), torch.stack(batch_values, dim=0)

    def update(
        self, key_states: Any, value_states: Any, layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[Any, Any]:
        if key_states.ndim != 4 or value_states.ndim != 4:
            raise ValueError("expected cache tensors shaped [batch, kv_heads, tokens, head_dim]")
        if key_states.shape[:3] != value_states.shape[:3]:
            raise ValueError("key and value cache tensors must share batch/head/token dimensions")
        state = self._ensure_layer(int(layer_idx))
        self._initialize_blocks(state, int(key_states.shape[0]), int(key_states.shape[1]))
        if state.recent_keys is None:
            state.recent_keys, state.recent_values = key_states, value_states
        else:
            state.recent_keys = torch.cat((state.recent_keys, key_states), dim=-2)
            state.recent_values = torch.cat((state.recent_values, value_states), dim=-2)
        state.sequence_length += int(key_states.shape[-2])
        if layer_idx == 0:
            self._seen_tokens += int(key_states.shape[-2])
        self._compress_ready_blocks(state)
        return self._materialize(state)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return 0 if layer_idx >= len(self.layers) else self.layers[layer_idx].sequence_length

    def get_max_cache_shape(self) -> None:
        return None

    def get_max_length(self) -> None:
        return None

    def get_usable_length(self, new_seq_length: int, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx)

    def get_mask_sizes(self, query_length: int, layer_idx: int = 0) -> tuple[int, int]:
        """Return the post-update KV length expected by Transformers 5 masks."""

        return self.get_seq_length(layer_idx) + int(query_length), 0

    @property
    def seen_tokens(self) -> int:
        return self._seen_tokens

    def reorder_cache(self, beam_idx: Any) -> None:
        indices = [int(item) for item in beam_idx.detach().cpu().tolist()]
        for state in self.layers:
            if state.recent_keys is not None:
                state.recent_keys = state.recent_keys.index_select(0, beam_idx.to(state.recent_keys.device))
                state.recent_values = state.recent_values.index_select(0, beam_idx.to(state.recent_values.device))
                state.blocks = [[list(items) for items in state.blocks[index]] for index in indices]

    def reset(self) -> None:
        self.layers.clear()
        self.stats = RACKKVStats()
        self._seen_tokens = 0

    def __len__(self) -> int:
        return len(self.layers)

    def __getitem__(self, layer_idx: int) -> tuple[Any, Any]:
        return self._materialize(self.layers[layer_idx])

    def __iter__(self):
        for layer in self.layers:
            yield self._materialize(layer)


def _validate_model(model: Any) -> None:
    model_config = getattr(model, "config", None)
    if model_config is None:
        raise UnsupportedModelError("model must expose a Hugging Face configuration")
    if getattr(model_config, "model_type", None) != "llama":
        raise UnsupportedModelError(
            f"verified integration is limited to Llama; got {getattr(model_config, 'model_type', None)!r}"
        )
    if not getattr(model_config, "num_key_value_heads", None):
        raise UnsupportedModelError("Llama configuration must declare num_key_value_heads")


def optimize_model(model: Any, config: RACKKVConfig | None = None) -> Any:
    """Attach RACK-KV cache construction to a verified Llama model in place."""

    selected = config or RACKKVConfig()
    _validate_model(model)
    if selected.execution_mode is not ExecutionMode.COMPRESSION or selected.omission is not OmissionMode.NONE:
        raise UnsupportedConfigurationError(
            "The verified Llama adapter is compression-only; use certificate and physical APIs explicitly."
        )
    if hasattr(model, "_rack_kv_original_generate"):
        model._rack_kv_config = selected
        return model
    model._rack_kv_config = selected
    model._rack_kv_original_generate = model.generate

    def new_cache(self) -> RACKKVCache:
        return RACKKVCache(self._rack_kv_config)

    def generate_with_rack(self, *args: Any, **kwargs: Any):
        kwargs.setdefault("use_cache", True)
        kwargs.setdefault("past_key_values", self.rack_kv_new_cache())
        return self._rack_kv_original_generate(*args, **kwargs)

    model.rack_kv_new_cache = types.MethodType(new_cache, model)
    model.generate = types.MethodType(generate_with_rack, model)
    return model


def restore_model(model: Any) -> Any:
    """Restore a model modified by :func:`optimize_model`."""

    original = getattr(model, "_rack_kv_original_generate", None)
    if original is not None:
        model.generate = original
        delattr(model, "_rack_kv_original_generate")
        for name in ("_rack_kv_config", "rack_kv_new_cache"):
            if hasattr(model, name):
                delattr(model, name)
    return model

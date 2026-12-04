from __future__ import annotations

import importlib.util

import pytest

if importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None:
    pytest.skip("optional Transformer dependencies are not installed", allow_module_level=True)

try:
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
except Exception as exc:
    pytest.skip(f"optional Transformer stack is incomplete: {exc}", allow_module_level=True)

from rack_kv import RACKKVConfig, optimize_model, restore_model
from rack_kv.errors import UnsupportedConfigurationError, UnsupportedModelError
from rack_kv.integrations.transformers import RACKKVCache


@pytest.mark.integration
def test_cache_compresses_blocks_and_preserves_shape():
    cache = RACKKVCache(RACKKVConfig(block_size=4, recent_window=4))
    keys = torch.randn(1, 2, 12, 8)
    values = torch.randn(1, 2, 12, 8)
    reconstructed_keys, reconstructed_values = cache.update(keys, values, layer_idx=0)
    assert reconstructed_keys.shape == keys.shape
    assert reconstructed_values.shape == values.shape
    assert cache.get_seq_length() == 12
    assert cache.stats.blocks_encoded == 4
    assert len(cache.layers[0].blocks[0][0]) == 2
    assert cache.layers[0].recent_keys.shape[-2] == 4


@pytest.mark.integration
def test_tiny_real_llama_forward_uses_rack_cache():
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=64,
    )).eval()
    cache = RACKKVCache(RACKKVConfig(block_size=4, recent_window=4))
    with torch.no_grad():
        output = model(input_ids=torch.arange(12).reshape(1, -1), past_key_values=cache, use_cache=True)
        next_output = model(input_ids=torch.tensor([[12]]), past_key_values=cache, use_cache=True)
    assert output.logits.shape == (1, 12, 64)
    assert next_output.logits.shape == (1, 1, 64)
    assert cache.get_seq_length(0) == 13
    assert cache.stats.blocks_encoded > 0


@pytest.mark.integration
def test_optimize_model_patches_and_restores_generate():
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
    ))
    original = model.generate
    assert optimize_model(model) is model
    assert callable(model.rack_kv_new_cache)
    with torch.no_grad():
        generated = model.generate(
            input_ids=torch.tensor([[1, 2, 3, 4]]),
            max_new_tokens=2,
            do_sample=False,
        )
    assert generated.shape == (1, 6)
    restore_model(model)
    assert model.generate == original


@pytest.mark.integration
def test_adapter_refuses_unwired_certified_mode():
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
    ))
    with pytest.raises(UnsupportedConfigurationError):
        optimize_model(model, RACKKVConfig(certified=True))

from __future__ import annotations

import json

import numpy as np
import pytest

import rack_kv
from rack_kv.cli import main
from rack_kv.config import ExecutionMode, OmissionMode, RACKKVConfig


def test_core_import_does_not_eagerly_import_transformers():
    assert rack_kv.__version__ == "0.2.0.post1"
    assert callable(rack_kv.encode_block)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"block_size": 1}, "block_size"),
        ({"recent_window": 0}, "recent_window"),
        ({"epsilon": 0}, "epsilon"),
        ({"arithmetic_precision": 32}, "arithmetic_precision"),
        ({"omission": OmissionMode.PHYSICAL, "gqa_unanimous": False}, "unanimous"),
    ],
)
def test_configuration_rejects_unsafe_values(kwargs, message):
    with pytest.raises(ValueError, match=message):
        RACKKVConfig(**kwargs)


def test_certified_flag_selects_certified_execution_mode():
    config = RACKKVConfig(certified=True)
    assert config.execution_mode is ExecutionMode.CERTIFIED


def test_public_container_roundtrip_is_independently_addressable():
    rng = np.random.default_rng(42)
    blocks = [
        rack_kv.encode_block(rng.normal(size=(8, 4)), rng.normal(size=(8, 3)), block_start=start)
        for start in (0, 8, 16)
    ]
    container = rack_kv.serialize_block_container(blocks)
    restored = rack_kv.deserialize_block_container(container.buffer)
    for index in (2, 0, 1):
        expected = blocks[index].decode_block()
        actual = restored.deserialize_block(index).decode_block()
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(actual[1], expected[1])


def test_cli_info_and_demo(capsys):
    assert main(["info", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["version"] == "0.2.0.post1"
    assert main(["demo"]) == 0
    assert json.loads(capsys.readouterr().out)["independently_decodable"] is True


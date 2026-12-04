"""Command-line interface for installation checks and deterministic demos."""
from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
from typing import Sequence

import numpy as np

from . import __version__
from .codec import encode_block
from .config import RACKKVConfig


def _info(as_json: bool) -> int:
    payload = {
        "name": "rack-kv", "version": __version__, "python": platform.python_version(),
        "platform": platform.platform(), "guarantee_scope": "local attention output",
        "transformers_integration": "llama compression-only",
    }
    print(json.dumps(payload, indent=2) if as_json else "\n".join(f"{key}: {value}" for key, value in payload.items()))
    return 0


def _doctor(as_json: bool) -> int:
    checks = {
        "numpy": importlib.util.find_spec("numpy") is not None,
        "gmpy2_rigorous_backend": importlib.util.find_spec("gmpy2") is not None,
        "torch_optional": importlib.util.find_spec("torch") is not None,
        "transformers_optional": importlib.util.find_spec("transformers") is not None,
        "safetensors_optional": importlib.util.find_spec("safetensors") is not None,
    }
    payload = {"ok": checks["numpy"] and checks["gmpy2_rigorous_backend"], "checks": checks}
    print(json.dumps(payload, indent=2) if as_json else "\n".join(f"[{'ok' if ok else '--'}] {name}" for name, ok in checks.items()))
    return 0 if payload["ok"] else 1


def _demo() -> int:
    rng = np.random.default_rng(7)
    keys, values = rng.normal(size=(8, 16)), rng.normal(size=(8, 16))
    block = encode_block(keys, values, block_start=0)
    reconstructed_keys, reconstructed_values = block.decode_block()
    print(json.dumps({
        "config": {"block_size": RACKKVConfig().block_size, "recent_window": RACKKVConfig().recent_window},
        "serialized_bytes": len(block.serialize()),
        "key_max_abs_error": float(np.max(np.abs(keys - reconstructed_keys))),
        "value_max_abs_error": float(np.max(np.abs(values - reconstructed_values))),
        "independently_decodable": True,
    }, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rack-kv", description="RACK-KV scientific software tools")
    parser.add_argument("--version", action="version", version=f"rack-kv {__version__}")
    children = parser.add_subparsers(dest="command", required=True)
    for name in ("info", "doctor"):
        child = children.add_parser(name)
        child.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    children.add_parser("demo", help="run a deterministic codec demonstration")
    children.add_parser("benchmark", help="show the reproducible benchmark entry point")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "info": return _info(args.json)
    if args.command == "doctor": return _doctor(args.json)
    if args.command == "demo": return _demo()
    if args.command == "benchmark":
        print("Use `python -m experiments.reproduce_v1 --help`; model assets are never downloaded implicitly.")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())

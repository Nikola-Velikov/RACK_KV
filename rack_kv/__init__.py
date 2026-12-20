"""Stable public API for RACK-KV.

Optional Transformer dependencies are imported lazily so compression and
certification primitives remain usable in a small scientific environment.
"""
from __future__ import annotations

from .accounting import HistoricalMemoryReport, compressed_block_bytes, original_block_bytes
from .certificate import CertificateMode, CertificationResult, certify_progressive_skipping, exact_reference_output
from .codec import (
    BlockHeader,
    CompressedBlock,
    SerializedBlockContainer,
    deserialize_block_container,
    encode_block,
    serialize_block_container,
)
from .config import CompressionRepresentation, ExecutionMode, OmissionMode, RACKKVConfig
from .diagnostics import RACKKVStats
from .errors import (
    CertificationBackendError,
    OptionalDependencyError,
    RACKKVError,
    UnsupportedConfigurationError,
    UnsupportedModelError,
)
from .types import DecodeSchedule, ModelGeometry

__version__ = "0.2.0.post1"


def optimize_model(model, config: RACKKVConfig | None = None):
    """Optimize a verified model using the optional Transformers adapter."""

    from .integrations.transformers import optimize_model as _optimize_model

    return _optimize_model(model, config=config)


def restore_model(model):
    """Undo :func:`optimize_model` on a model instance."""

    from .integrations.transformers import restore_model as _restore_model

    return _restore_model(model)


def load_attention_trace(*args, **kwargs):
    from .llama_trace import load_attention_trace as implementation
    return implementation(*args, **kwargs)


def query_head_to_kv_head(*args, **kwargs):
    from .llama_trace import query_head_to_kv_head as implementation
    return implementation(*args, **kwargs)


def replay_compact_trace_outputs(*args, **kwargs):
    from .llama_trace import replay_compact_trace_outputs as implementation
    return implementation(*args, **kwargs)


def run_minimal_llama31_capture(*args, **kwargs):
    from .llama_trace import run_minimal_llama31_capture as implementation
    return implementation(*args, **kwargs)


def __getattr__(name: str):
    if name in {"DEFAULT_LLAMA31_BASE_REPO", "DEFAULT_PROMPT", "MinimalTraceCaptureResult"}:
        from . import llama_trace
        return getattr(llama_trace, name)
    raise AttributeError(name)

__all__ = [
    "BlockHeader",
    "CertificateMode",
    "CertificationResult",
    "CompressedBlock",
    "CompressionRepresentation",
    "DecodeSchedule",
    "ExecutionMode",
    "HistoricalMemoryReport",
    "DEFAULT_LLAMA31_BASE_REPO",
    "DEFAULT_PROMPT",
    "ModelGeometry",
    "MinimalTraceCaptureResult",
    "OmissionMode",
    "OptionalDependencyError",
    "RACKKVConfig",
    "RACKKVError",
    "RACKKVStats",
    "SerializedBlockContainer",
    "UnsupportedConfigurationError",
    "UnsupportedModelError",
    "CertificationBackendError",
    "certify_progressive_skipping",
    "compressed_block_bytes",
    "deserialize_block_container",
    "encode_block",
    "exact_reference_output",
    "load_attention_trace",
    "optimize_model",
    "original_block_bytes",
    "query_head_to_kv_head",
    "replay_compact_trace_outputs",
    "restore_model",
    "serialize_block_container",
    "run_minimal_llama31_capture",
]

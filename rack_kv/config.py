"""Validated public configuration for RACK-KV."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class CompressionRepresentation(str, Enum):
    """Historical block representation exposed by the stable API."""

    V1_INT8 = "v1-int8"
    NONE = "none"


class ExecutionMode(str, Enum):
    """Execution contract, ordered from least to most restrictive."""

    COMPRESSION = "compression"
    CERTIFIED = "certified"
    EXPERIMENTAL = "experimental"


class OmissionMode(str, Enum):
    """Where an authorized omission takes effect."""

    NONE = "none"
    LOGICAL = "logical"
    PHYSICAL = "physical"


@dataclass(frozen=True, slots=True)
class RACKKVConfig:
    """Configuration shared by public integrations and scientific components.

    The Hugging Face adapter currently supports ``COMPRESSION`` with
    ``V1_INT8``. Certified and physical execution remain available through the
    lower-level certificate and payload APIs; requesting those modes from an
    unsupported adapter fails explicitly.
    """

    block_size: int = 8
    recent_window: int = 16
    representation: CompressionRepresentation | str = CompressionRepresentation.V1_INT8
    anisotropic_rank: int = 8
    epsilon: float = 0.05
    certified: bool = False
    arithmetic_precision: int = 256
    omission: OmissionMode | str = OmissionMode.NONE
    gqa_unanimous: bool = True
    device: str | None = None
    diagnostics: bool = True
    execution_mode: ExecutionMode | str = ExecutionMode.COMPRESSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "representation", CompressionRepresentation(self.representation))
        object.__setattr__(self, "omission", OmissionMode(self.omission))
        object.__setattr__(self, "execution_mode", ExecutionMode(self.execution_mode))
        if self.certified and self.execution_mode is ExecutionMode.COMPRESSION:
            object.__setattr__(self, "execution_mode", ExecutionMode.CERTIFIED)
        if self.block_size < 2:
            raise ValueError("block_size must be at least 2")
        if self.recent_window < 1:
            raise ValueError("recent_window must be positive")
        if self.anisotropic_rank < 0:
            raise ValueError("anisotropic_rank cannot be negative")
        if not 0.0 < float(self.epsilon):
            raise ValueError("epsilon must be finite and positive")
        if self.arithmetic_precision < 64:
            raise ValueError("arithmetic_precision must be at least 64 bits")
        if self.omission is OmissionMode.PHYSICAL and not self.gqa_unanimous:
            raise ValueError("physical omission requires unanimous GQA authorization")
        if self.execution_mode is ExecutionMode.CERTIFIED and not self.certified:
            object.__setattr__(self, "certified", True)

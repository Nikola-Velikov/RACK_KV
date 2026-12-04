"""Runtime statistics with separate logical and physical counters."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(slots=True)
class RACKKVStats:
    original_bytes: int = 0
    compressed_payload_bytes: int = 0
    metadata_bytes: int = 0
    blocks_encoded: int = 0
    blocks_decoded: int = 0
    logical_blocks_omitted: int = 0
    physical_blocks_omitted: int = 0
    payload_bytes_read: int = 0
    certification_calls: int = 0
    certification_fallbacks: int = 0

    @property
    def representation_bytes(self) -> int:
        return self.compressed_payload_bytes + self.metadata_bytes

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

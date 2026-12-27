"""MemoryBackendAdapter contract used by every Phase 3 backend."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal


@dataclass
class Turn:
    session_id: str
    turn_id: str
    role: str
    speaker: str
    text: str
    timestamp: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class IngestReceipt:
    n_turns: int
    tokens: int
    calls: int
    cost_usd: float
    latency_ns: int
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchHit:
    text: str
    score: float
    source_ids: list[str]
    valid_from: int | None = None
    valid_to: int | None = None
    recorded_at_ns: int | None = None
    superseded_at_ns: int | None = None
    participants: list[str] = field(default_factory=list)


@dataclass
class SearchResult:
    contexts: list[SearchHit]
    latency_ns: int
    e2e_latency_ns: int
    tokens: int


@dataclass
class BackendStats:
    ingest_tokens: int = 0
    ingest_calls: int = 0
    ingest_cost_usd: float = 0.0
    search_latencies_ns: list[int] = field(default_factory=list)
    e2e_latencies_ns: list[int] = field(default_factory=list)
    storage_bytes: int = 0
    rss_bytes: int = 0
    known_at_supported: bool = False
    extras: dict[str, Any] = field(default_factory=dict)


class MemoryBackendAdapter(ABC):
    name: str
    mode: Literal["controlled", "native_default"] = "controlled"

    @abstractmethod
    def reset(self, *, run_id: str, storage_dir: Path) -> None: ...

    @abstractmethod
    def ingest_turn(self, turn: Turn) -> IngestReceipt: ...

    def ingest_batch(self, turns: Sequence[Turn]) -> IngestReceipt:
        tokens = calls = latency = 0
        cost = 0.0
        extras: dict[str, Any] = {}
        for turn in turns:
            receipt = self.ingest_turn(turn)
            tokens += receipt.tokens
            calls += receipt.calls
            cost += receipt.cost_usd
            latency += receipt.latency_ns
            extras.update(receipt.extras)
        return IngestReceipt(len(turns), tokens, calls, cost, latency, extras)

    @abstractmethod
    def search(
        self,
        query: str,
        *,
        as_of: int | None = None,
        known_at: int | None = None,
        top_k: int = 10,
    ) -> SearchResult: ...

    @abstractmethod
    def get_stats(self) -> BackendStats: ...

    def close(self) -> None:
        return None

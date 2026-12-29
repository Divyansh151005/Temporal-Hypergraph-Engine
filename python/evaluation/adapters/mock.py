"""In-memory mock backend for adapter-contract tests. No engine, no network."""

from __future__ import annotations

import time
from pathlib import Path

from .base import BackendStats, IngestReceipt, MemoryBackendAdapter, SearchHit, SearchResult, Turn


class MockBackend(MemoryBackendAdapter):
    name = "mock"
    mode = "controlled"

    def __init__(self) -> None:
        self._turns: list[Turn] = []
        self._stats = BackendStats(known_at_supported=True)

    def reset(self, *, run_id: str, storage_dir: Path) -> None:
        self._turns = []
        self._stats = BackendStats(known_at_supported=True)
        self._run_id = run_id
        self._storage_dir = storage_dir

    def ingest_turn(self, turn: Turn) -> IngestReceipt:
        start = time.perf_counter_ns()
        self._turns.append(turn)
        ns = time.perf_counter_ns() - start
        self._stats.ingest_tokens += len(turn.text.split())
        return IngestReceipt(1, len(turn.text.split()), 0, 0.0, ns)

    def search(
        self,
        query: str,
        *,
        as_of: int | None = None,
        known_at: int | None = None,
        top_k: int = 10,
        session_id: str | None = None,
    ) -> SearchResult:
        del session_id
        start = time.perf_counter_ns()
        hits = []
        q = query.lower()
        for turn in self._turns:
            if as_of is not None and turn.timestamp > as_of:
                continue
            if q in turn.text.lower() or any(tok in turn.text.lower() for tok in q.split()):
                hits.append(
                    SearchHit(
                        text=turn.text,
                        score=1.0,
                        source_ids=[turn.turn_id],
                        valid_from=turn.timestamp,
                    )
                )
        hits = hits[:top_k]
        ns = time.perf_counter_ns() - start
        self._stats.search_latencies_ns.append(ns)
        self._stats.e2e_latencies_ns.append(ns)
        return SearchResult(hits, ns, ns, sum(len(h.text.split()) for h in hits))

    def get_stats(self) -> BackendStats:
        return self._stats

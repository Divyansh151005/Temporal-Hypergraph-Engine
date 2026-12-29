"""Full-context baseline: return every ingested turn, truncated by token budget."""

from __future__ import annotations

import time
from pathlib import Path

from .base import BackendStats, IngestReceipt, MemoryBackendAdapter, SearchHit, SearchResult, Turn

_ENCODING = None


def _o200k_tokens(text: str) -> int:
    global _ENCODING
    if _ENCODING is None:
        import tiktoken

        _ENCODING = tiktoken.get_encoding("o200k_base")
    return len(_ENCODING.encode(text or "", disallowed_special=()))


class FullContextAdapter(MemoryBackendAdapter):
    name = "full_context"
    mode = "controlled"

    def __init__(self, *, max_turns: int = 10_000) -> None:
        self.max_turns = max_turns
        self._turns: list[Turn] = []
        self._stats = BackendStats(known_at_supported=False)

    def reset(self, *, run_id: str, storage_dir: Path) -> None:
        self._turns = []
        self._stats = BackendStats(known_at_supported=False)

    def ingest_turn(self, turn: Turn) -> IngestReceipt:
        start = time.perf_counter_ns()
        self._turns.append(turn)
        ns = time.perf_counter_ns() - start
        tokens = _o200k_tokens(turn.text)
        self._stats.ingest_tokens += tokens
        return IngestReceipt(1, tokens, 0, 0.0, ns)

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
        chosen = [t for t in self._turns if as_of is None or t.timestamp <= as_of][-self.max_turns :]
        hits = [SearchHit(t.text, 1.0, [t.turn_id], valid_from=t.timestamp) for t in chosen]
        ns = time.perf_counter_ns() - start
        self._stats.search_latencies_ns.append(ns)
        self._stats.e2e_latencies_ns.append(ns)
        return SearchResult(hits, ns, ns, sum(_o200k_tokens(h.text) for h in hits))

    def get_stats(self) -> BackendStats:
        return self._stats

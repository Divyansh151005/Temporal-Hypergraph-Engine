"""JSON-RPC-style subprocess adapter for isolated competitor workers."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from .base import BackendStats, IngestReceipt, MemoryBackendAdapter, SearchHit, SearchResult, Turn


class SubprocessBackend(MemoryBackendAdapter):
    mode: Literal["controlled", "native_default"] = "controlled"

    def __init__(self, *, name: str, worker: Path, python: str | None = None) -> None:
        self.name = name
        self.worker = Path(worker)
        self.python = python or sys.executable
        self._stats = BackendStats(known_at_supported=False)
        self._storage_dir: Path | None = None

    def self_test(self) -> dict[str, Any]:
        if not self.worker.exists():
            return {"status": "not_run", "reason": f"worker missing: {self.worker}"}
        try:
            proc = subprocess.run(
                [self.python, str(self.worker), "--self-test"],
                capture_output=True,
                text=True,
                timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            return {"status": "not_run", "reason": str(error)}
        if proc.returncode != 0:
            reason = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
            return {"status": "not_run", "reason": reason[:500]}
        try:
            payload = json.loads(proc.stdout.strip().splitlines()[-1])
        except (json.JSONDecodeError, IndexError):
            payload = {"status": "ok", "raw": proc.stdout[-200:]}
        payload.setdefault("status", "ok")
        return payload

    def reset(self, *, run_id: str, storage_dir: Path) -> None:
        self._storage_dir = storage_dir
        storage_dir.mkdir(parents=True, exist_ok=True)
        self._rpc({"op": "reset", "run_id": run_id, "storage_dir": str(storage_dir)})
        self._stats = BackendStats(known_at_supported=False)

    def ingest_turn(self, turn: Turn) -> IngestReceipt:
        start = time.perf_counter_ns()
        reply = self._rpc({"op": "ingest_turn", "turn": turn.__dict__})
        e2e = time.perf_counter_ns() - start
        core = int(reply.get("latency_ns") or e2e)
        self._stats.ingest_tokens += int(reply.get("tokens") or 0)
        self._stats.ingest_calls += int(reply.get("calls") or 0)
        return IngestReceipt(1, int(reply.get("tokens") or 0), int(reply.get("calls") or 0), 0.0, core)

    def ingest_batch(self, turns: Sequence[Turn]) -> IngestReceipt:
        start = time.perf_counter_ns()
        reply = self._rpc({"op": "ingest_batch", "turns": [t.__dict__ for t in turns]})
        core = int(reply.get("latency_ns") or (time.perf_counter_ns() - start))
        return IngestReceipt(
            len(turns),
            int(reply.get("tokens") or 0),
            int(reply.get("calls") or 0),
            float(reply.get("cost_usd") or 0.0),
            core,
        )

    def search(
        self,
        query: str,
        *,
        as_of: int | None = None,
        known_at: int | None = None,
        top_k: int = 10,
    ) -> SearchResult:
        start = time.perf_counter_ns()
        reply = self._rpc({"op": "search", "query": query, "as_of": as_of, "known_at": known_at, "top_k": top_k})
        e2e = time.perf_counter_ns() - start
        core = int(reply.get("latency_ns") or e2e)
        hits = [
            SearchHit(
                text=h.get("text", ""),
                score=float(h.get("score") or 0.0),
                source_ids=list(h.get("source_ids") or []),
                valid_from=h.get("valid_from"),
                valid_to=h.get("valid_to"),
                recorded_at_ns=h.get("recorded_at_ns"),
                superseded_at_ns=h.get("superseded_at_ns"),
                participants=list(h.get("participants") or []),
            )
            for h in reply.get("contexts") or []
        ]
        self._stats.search_latencies_ns.append(core)
        self._stats.e2e_latencies_ns.append(e2e)
        return SearchResult(hits, core, e2e, int(reply.get("tokens") or 0))

    def get_stats(self) -> BackendStats:
        try:
            reply = self._rpc({"op": "stats"})
            self._stats.storage_bytes = int(reply.get("storage_bytes") or 0)
            self._stats.known_at_supported = bool(reply.get("known_at_supported"))
            self._stats.extras.update(reply.get("extras") or {})
        except RuntimeError:
            pass
        return self._stats

    def _rpc(self, request: dict[str, Any]) -> dict[str, Any]:
        proc = subprocess.run(
            [self.python, str(self.worker), "--request", json.dumps(request)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr or proc.stdout or f"{self.name} worker failed")
        return json.loads(proc.stdout.strip().splitlines()[-1])

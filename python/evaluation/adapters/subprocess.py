"""JSON-RPC-style subprocess adapter for isolated competitor workers."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from .base import BackendStats, IngestReceipt, MemoryBackendAdapter, SearchHit, SearchResult, Turn


def _worker_env() -> dict[str, str]:
    env = os.environ.copy()
    env["OPENAI_API_KEY"] = "dummy"
    try:
        from hypergraph_evaluation.harness.proxy import active_proxy_url
    except ImportError:
        proxy_url = (os.getenv("PHASE3_METERING_PROXY_URL") or "").strip()
    else:
        proxy_url = active_proxy_url() or ""
    if proxy_url:
        env["OPENAI_BASE_URL"] = proxy_url
        env["OPENAI_API_BASE"] = proxy_url
        env["LLM_BASE_URL"] = proxy_url
    return env


class SubprocessBackend(MemoryBackendAdapter):
    mode: Literal["controlled", "native_default"] = "controlled"

    def __init__(self, *, name: str, worker: Path, python: str | None = None) -> None:
        self.name = name
        self.worker = Path(worker)
        self.python = python or sys.executable
        self._stats = BackendStats(known_at_supported=False)
        self._storage_dir: Path | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_tail = ""
        self._stderr_thread: threading.Thread | None = None

    def self_test(self) -> dict[str, Any]:
        if not self.worker.exists():
            return {"status": "not_run", "reason": f"worker missing: {self.worker}"}
        try:
            proc = subprocess.run(
                [self.python, str(self.worker), "--self-test"],
                capture_output=True,
                text=True,
                timeout=30,
                env=_worker_env(),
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
        self.close()
        self._storage_dir = storage_dir
        storage_dir.mkdir(parents=True, exist_ok=True)
        self._proc = subprocess.Popen(
            [self.python, str(self.worker), "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=_worker_env(),
        )
        self._stderr_tail = ""
        self._stderr_thread = threading.Thread(target=self._drain_stderr, name=f"{self.name}-stderr", daemon=True)
        self._stderr_thread.start()
        self._rpc({"op": "reset", "run_id": run_id, "storage_dir": str(storage_dir)})
        self._stats = BackendStats(known_at_supported=False)

    def ingest_turn(self, turn: Turn) -> IngestReceipt:
        start = time.perf_counter_ns()
        reply = self._rpc({"op": "ingest_turn", "turn": turn.__dict__})
        e2e = time.perf_counter_ns() - start
        core = int(reply.get("latency_ns") or e2e)
        self._stats.ingest_tokens += int(reply.get("tokens") or 0)
        self._stats.ingest_calls += int(reply.get("calls") or 0)
        self._stats.ingest_cost_usd += float(reply.get("cost_usd") or 0.0)
        return IngestReceipt(
            1,
            int(reply.get("tokens") or 0),
            int(reply.get("calls") or 0),
            float(reply.get("cost_usd") or 0.0),
            core,
            extras={"extract_calls": int(reply.get("calls") or 0)},
        )

    def ingest_batch(self, turns: Sequence[Turn]) -> IngestReceipt:
        start = time.perf_counter_ns()
        reply = self._rpc({"op": "ingest_batch", "turns": [t.__dict__ for t in turns]})
        core = int(reply.get("latency_ns") or (time.perf_counter_ns() - start))
        calls = int(reply.get("calls") or 0)
        self._stats.ingest_calls += calls
        self._stats.ingest_cost_usd += float(reply.get("cost_usd") or 0.0)
        return IngestReceipt(
            len(turns),
            int(reply.get("tokens") or 0),
            calls,
            float(reply.get("cost_usd") or 0.0),
            core,
            extras={"extract_calls": calls, "n_units": int(reply.get("n_units") or len(turns))},
        )

    def search(
        self,
        query: str,
        *,
        as_of: int | None = None,
        known_at: int | None = None,
        top_k: int = 10,
        session_id: str | None = None,
    ) -> SearchResult:
        start = time.perf_counter_ns()
        reply = self._rpc({
            "op": "search",
            "query": query,
            "as_of": as_of,
            "known_at": known_at,
            "top_k": top_k,
            "session_id": session_id,
        })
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
            self._stats.ingest_calls = int(reply.get("calls") or self._stats.ingest_calls)
            self._stats.ingest_cost_usd = float(reply.get("cost_usd") or self._stats.ingest_cost_usd)
        except RuntimeError:
            pass
        return self._stats

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.poll() is None:
                self._rpc({"op": "close"})
        except Exception:
            pass
        try:
            self._proc.kill()
        except Exception:
            pass
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=1)
            self._stderr_thread = None
        self._proc = None

    def _drain_stderr(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        try:
            for line in proc.stderr:
                self._stderr_tail = (self._stderr_tail + line)[-4000:]
        except Exception:
            return

    def _rpc(self, request: dict[str, Any]) -> dict[str, Any]:
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError(f"{self.name} worker is not running")
        self._proc.stdin.write(json.dumps(request) + "\n")
        self._proc.stdin.flush()
        line = ""
        payload = None
        while True:
            line = self._proc.stdout.readline()
            if not line:
                err = self._stderr_tail[-800:]
                raise RuntimeError(err or f"{self.name} worker exited")
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
                break
            except json.JSONDecodeError:
                continue
        if not isinstance(payload, dict):
            raise RuntimeError(f"{self.name} worker returned non-object JSON")
        if payload.get("status") == "error":
            raise RuntimeError(payload.get("reason") or f"{self.name} worker error")
        return payload

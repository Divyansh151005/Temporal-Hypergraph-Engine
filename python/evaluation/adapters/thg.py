"""Temporal Hypergraph adapters: PyO3, gRPC UDS, gRPC TCP.

PyO3 ``known_at`` is Unix epoch seconds (converted to end-of-second ns in the
bindings). Same-second Track 5 probes must use raw gRPC ``known_at_ns``.
"""

from __future__ import annotations

import os
import re
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
from hypergraph_client import HypergraphClient, to_f32_bytes
from hypergraph_client._proto import pb, pb_grpc
from hypergraph_client.server import LocalServer, find_server_binary
from hypergraph_client.types import Hyperedge, channel_options
from hypergraph_engine_native import NativeHypergraphEngine
from hypergraph_evaluation.embedder import shared_embedder

from .base import BackendStats, IngestReceipt, MemoryBackendAdapter, SearchHit, SearchResult, Turn

Transport = Literal["pyo3", "grpc_tcp", "grpc_uds"]
TemporalMode = Literal["none", "valid_only", "bitemporal"]
DEFAULT_DECAY_LAMBDA = 1e-6
_NORM = re.compile(r"[^a-z0-9]+")


def normalize_surface(text: str) -> str:
    return _NORM.sub(" ", text.lower()).strip()


def surface_from_entity_id(entity_id: str) -> str:
    raw = entity_id[4:] if entity_id.startswith("ent:") else entity_id
    return normalize_surface(raw.replace("_", " "))


def require_release_server(binary: Path | None = None) -> Path:
    """Fail closed unless a release hypergraph-server is available for benchmarks."""
    explicit = os.environ.get("HYPERGRAPH_SERVER_BIN")
    resolved = Path(explicit) if explicit else (binary or find_server_binary())
    if resolved is None or not resolved.exists():
        raise FileNotFoundError("hypergraph-server not found; cargo build --release -p grpc-server")
    if "target/debug" in str(resolved.resolve()) or resolved.parent.name == "debug":
        raise RuntimeError(
            f"benchmarks refuse debug hypergraph-server {resolved}; "
            "build target/release/hypergraph-server or set HYPERGRAPH_SERVER_BIN to a release binary"
        )
    return resolved


def _rss() -> int:
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except Exception:
        return 0


def _dir_bytes(path: Path | None) -> int:
    if path is None or not path.exists():
        return 0
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                pass
    return total


class TcpLocalServer:
    """Harness-side TCP launcher. Does not modify python-client LocalServer."""

    def __init__(self, *, embedding_dim: int = 0, host: str = "127.0.0.1") -> None:
        self.binary = require_release_server()
        self.embedding_dim = embedding_dim
        self.host = host
        self._workdir: tempfile.TemporaryDirectory | None = None
        self._process: subprocess.Popen | None = None
        self.port = 0

    @property
    def endpoint(self) -> str:
        return f"{self.host}:{self.port}"

    def start(self) -> TcpLocalServer:
        sock = socket.socket()
        sock.bind((self.host, 0))
        self.port = int(sock.getsockname()[1])
        sock.close()
        self._workdir = tempfile.TemporaryDirectory(prefix="hg-tcp-", dir="/tmp")
        command = [
            str(self.binary),
            "--data-dir",
            str(Path(self._workdir.name) / "data"),
            "--listen",
            f"tcp://{self.host}:{self.port}",
            "--sync",
            "buffered",
            "--embedding-dim",
            str(self.embedding_dim),
        ]
        env = {k: v for k, v in os.environ.items() if k != "HYPERGRAPH_API_KEY"}
        self._process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                output = self._process.stdout.read().decode() if self._process.stdout else ""
                raise RuntimeError(f"hypergraph-server TCP did not start:\n{output}")
            probe = socket.socket()
            try:
                probe.settimeout(0.2)
                probe.connect((self.host, self.port))
                probe.close()
                return self
            except OSError:
                probe.close()
                time.sleep(0.05)
        self.stop()
        raise RuntimeError("hypergraph-server TCP startup timed out")

    def stop(self) -> None:
        if self._process is not None:
            if self._process.poll() is None:
                self._process.terminate()
                try:
                    self._process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    self._process.wait()
            if self._process.stdout:
                self._process.stdout.close()
            self._process = None
        if self._workdir is not None:
            self._workdir.cleanup()
            self._workdir = None

    def __enter__(self) -> TcpLocalServer:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()


class ThgAdapter(MemoryBackendAdapter):
    mode = "controlled"

    def __init__(
        self,
        *,
        transport: Transport = "pyo3",
        temporal: TemporalMode = "valid_only",
        embedding_dim: int = 256,
        decay_lambda: float = DEFAULT_DECAY_LAMBDA,
        k_hops: int = 3,
        bulk: bool = False,
        seed_mode: str = "alias",
        token_budget: int | None = None,
    ) -> None:
        self.transport = transport
        self.temporal = temporal
        self.embedding_dim = embedding_dim
        self.decay_lambda = decay_lambda
        self.k_hops = k_hops
        self.bulk = bulk
        self.seed_mode = seed_mode
        self.token_budget = token_budget
        self.name = {"pyo3": "thg_pyo3", "grpc_uds": "thg_grpc_uds", "grpc_tcp": "thg_grpc_tcp"}[transport]
        self._embedder = shared_embedder(embedding_dim)
        if self._embedder.dim != embedding_dim:
            self.embedding_dim = self._embedder.dim
        self._engine: NativeHypergraphEngine | None = None
        self._client: HypergraphClient | None = None
        self._server: Any = None
        self._storage_dir: Path | None = None
        self._stats = BackendStats(known_at_supported=temporal == "bitemporal")
        self._ledger: list[dict[str, Any]] = []
        self._turns: list[Turn] = []
        self._seeds_from_query = True
        self._aliases: dict[str, str] = {}
        self._session_id: str | None = None

    def set_session_scope(self, session_id: str | None) -> None:
        self._session_id = session_id

    def register_alias(self, surface: str, entity_id: str) -> None:
        key = normalize_surface(surface)
        if key:
            self._aliases[key] = entity_id
        derived = surface_from_entity_id(entity_id)
        if derived:
            self._aliases.setdefault(derived, entity_id)

    def reset(self, *, run_id: str, storage_dir: Path) -> None:
        self.close()
        if storage_dir.exists():
            shutil.rmtree(storage_dir)
        storage_dir.mkdir(parents=True, exist_ok=True)
        self._storage_dir = storage_dir
        self._ledger = []
        self._turns = []
        self._aliases = {}
        self._session_id = None
        self._stats = BackendStats(known_at_supported=self.temporal == "bitemporal")
        if self.transport == "pyo3":
            self._engine = NativeHypergraphEngine(str(storage_dir / "db"), self.embedding_dim, sync="buffered")
            if self.bulk:
                self._engine.begin_bulk()
        elif self.transport == "grpc_uds":
            self._server = LocalServer(binary=require_release_server(), embedding_dim=self.embedding_dim)
            self._server.start()
            self._client = HypergraphClient(self._server.endpoint, timeout=30.0)
            if self.bulk:
                self._bulk_rpc("begin")
        else:
            self._server = TcpLocalServer(embedding_dim=self.embedding_dim)
            self._server.start()
            self._client = HypergraphClient(self._server.endpoint, timeout=30.0)
            if self.bulk:
                self._bulk_rpc("begin")

    def ingest_fact(
        self,
        *,
        event_type: str,
        participants: list[str],
        valid_from: int,
        valid_to: int | None,
        text: str,
        fact_id: str,
        supersedes_edge_id: str | None = None,
        aliases: dict[str, str] | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        if valid_to is not None and valid_to <= valid_from:
            valid_to = None
        vector = self._embedder.embed(text)
        start = time.perf_counter_ns()
        recorded_at_ns = time.time_ns()
        for part in participants:
            self.register_alias(part, part)
            self.register_alias(surface_from_entity_id(part), part)
        if aliases:
            for surface, entity_id in aliases.items():
                self.register_alias(surface, entity_id)
        if session_id:
            self.register_alias(session_id, session_id)
        if self._engine is not None:
            edge_id = self._engine.insert_hyperedge_fast(
                event_type,
                participants,
                valid_from,
                valid_to,
                to_f32_bytes(vector),
                1.0,
                text,
                supersedes_edge_id=supersedes_edge_id,
            )
            recorded_at_ns = int(self._engine.hyperedge_belief(edge_id)[0])
        else:
            assert self._client is not None
            edge = Hyperedge(event_type, participants, valid_from, valid_to, text, 1.0, vector)
            edge_id = self._insert_grpc(edge, supersedes_edge_id)
            recorded_at_ns = self._payload_recorded_at(edge_id, vector, valid_from) or recorded_at_ns
        latency = time.perf_counter_ns() - start
        row = {
            "id": edge_id,
            "fact_id": fact_id,
            "event_type": event_type,
            "participants": participants,
            "valid_from": valid_from,
            "valid_to": valid_to,
            "text": text,
            "recorded_at_ns": recorded_at_ns,
            "latency_ns": latency,
            "session_id": session_id,
            "aliases": aliases or {},
        }
        self._ledger.append(row)
        return row

    def commit_ingest(self) -> None:
        if not self.bulk:
            return
        if self._engine is not None:
            self._engine.commit_bulk()
        elif self._client is not None:
            self._bulk_rpc("commit")
        self.bulk = False

    def ingest_turn(self, turn: Turn) -> IngestReceipt:
        self._turns.append(turn)
        labels = [turn.speaker] if turn.speaker else [turn.session_id]
        labels.append(turn.session_id)
        row = self.ingest_fact(
            event_type="TURN",
            participants=labels[:2] if len(labels) >= 2 else labels + [turn.turn_id],
            valid_from=turn.timestamp,
            valid_to=None,
            text=turn.text,
            fact_id=turn.turn_id,
        )
        self._stats.ingest_tokens += max(1, len(turn.text.split()))
        return IngestReceipt(1, max(1, len(turn.text.split())), 0, 0.0, int(row["latency_ns"]), {"recorded_at_ns": row["recorded_at_ns"]})

    def search(
        self,
        query: str,
        *,
        as_of: int | None = None,
        known_at: int | None = None,
        top_k: int = 10,
        known_at_ns: int | None = None,
        seeds: list[str] | None = None,
        event_types: list[str] | None = None,
        k_hops: int | None = None,
        session_id: str | None = None,
    ) -> SearchResult:
        if self.bulk:
            self.commit_ingest()
        target = as_of if as_of is not None else int(time.time())
        vector = self._embedder.embed(query)
        qbytes = to_f32_bytes(vector)
        seed_labels = seeds or self._link_with_fallback(query)
        hops = self.k_hops if k_hops is None else k_hops
        scope = session_id if session_id is not None else self._session_id
        e2e_start = time.perf_counter_ns()
        core_start = time.perf_counter_ns()
        hits: list[SearchHit] = []
        kwargs: dict[str, Any] = {}
        if self.temporal == "bitemporal" and known_at is not None:
            kwargs["known_at"] = known_at
        if self._engine is not None:
            if self.temporal == "none":
                rows = self._engine.query_temporal(qbytes, target, self.decay_lambda, top_k, **kwargs)
            elif seed_labels:
                rows = self._engine.traverse(
                    seed_labels, hops, target, qbytes, self.decay_lambda, top_k, False, event_types, **kwargs
                )
            else:
                rows = self._engine.query_temporal(qbytes, target, self.decay_lambda, top_k, **kwargs)
            core = time.perf_counter_ns() - core_start
            hits = self._hits_from_engine_rows(rows)
        else:
            hits, core = self._search_grpc(seed_labels, target, vector, top_k, known_at, known_at_ns, event_types, hops)
        hits = self._scope_hits(hits, scope)
        if not hits and seed_labels:
            # Empty traverse or session scoping can drop WAL facts; retry unseeded with the same clocks.
            if self._engine is not None:
                rows = self._engine.query_temporal(qbytes, target, self.decay_lambda, top_k, **kwargs)
                hits = self._hits_from_engine_rows(rows)
            else:
                hits, core = self._search_grpc([], target, vector, top_k, known_at, known_at_ns, event_types, hops)
            hits = self._scope_hits(hits, scope)
        hits = self._trim_token_budget(hits)
        e2e = time.perf_counter_ns() - e2e_start
        self._stats.search_latencies_ns.append(core)
        self._stats.e2e_latencies_ns.append(e2e)
        tokens = sum(max(1, len(h.text.split())) for h in hits)
        return SearchResult(hits, core, e2e, tokens)

    def search_known_at_ns(
        self,
        query: str,
        *,
        as_of: int,
        known_at_ns: int,
        top_k: int = 10,
        seeds: list[str] | None = None,
        session_id: str | None = None,
    ) -> SearchResult:
        if self.transport == "pyo3":
            raise RuntimeError("same-second known_at_ns probes require gRPC; PyO3 known_at is epoch seconds")
        return self.search(query, as_of=as_of, top_k=top_k, known_at_ns=known_at_ns, seeds=seeds, session_id=session_id)

    def last_recorded_at_ns(self) -> int | None:
        for row in reversed(self._ledger):
            if row.get("recorded_at_ns"):
                return int(row["recorded_at_ns"])
        return None

    def ledger(self) -> list[dict[str, Any]]:
        return list(self._ledger)

    def reopen(self) -> float:
        if self._storage_dir is None or self.transport != "pyo3":
            return 0.0
        path = str(self._storage_dir / "db")
        start = time.perf_counter()
        self._engine = NativeHypergraphEngine(path, self.embedding_dim, sync="buffered")
        return time.perf_counter() - start

    def get_stats(self) -> BackendStats:
        self._stats.rss_bytes = _rss()
        self._stats.storage_bytes = _dir_bytes(self._storage_dir)
        if self._engine is not None:
            stats = self._engine.stats()
            self._stats.extras["hyperedges"] = stats["hyperedges"]
            self._stats.extras["nodes"] = stats["nodes"]
        self._stats.known_at_supported = self.temporal == "bitemporal" or self.transport != "pyo3"
        self._stats.extras["subsecond_known_at_supported"] = self.transport != "pyo3"
        self._stats.extras["decay_lambda"] = self.decay_lambda
        return self._stats

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
        if self._server is not None:
            self._server.stop()
            self._server = None
        self._engine = None

    def _render_hit_text(
        self,
        edge_id: str,
        summary: str,
        event_type: str,
        participants: list[str],
        *,
        valid_from: int | None = None,
        valid_to: int | None = None,
        recorded_at_ns: int | None = None,
    ) -> str:
        """Summary first so Track 5 ``fact["text"][:40]`` scoring still matches."""
        del edge_id
        parts = [summary or ""]
        extras: list[str] = []
        if participants:
            extras.append("participants: " + ", ".join(participants))
        if event_type:
            extras.append("relation: " + event_type)
        if valid_from is not None:
            extras.append(f"valid_from: {valid_from}")
        if valid_to is not None:
            extras.append(f"valid_to: {valid_to}")
        if recorded_at_ns is not None:
            extras.append(f"recorded_at: {recorded_at_ns}")
        if extras:
            parts.append(" | ".join(extras))
        return " | ".join(p for p in parts if p)

    def _hits_from_engine_rows(self, rows: list[dict[str, Any]]) -> list[SearchHit]:
        ledger_by_id = {item["id"]: item for item in self._ledger}
        hits: list[SearchHit] = []
        for row in rows:
            meta = ledger_by_id.get(row["id"], {})
            participants = list(row.get("participants") or [])
            recorded_at_ns = row.get("recorded_at_ns")
            if recorded_at_ns is None:
                recorded_at_ns = meta.get("recorded_at_ns")
            superseded_at_ns = row.get("superseded_at_ns")
            if superseded_at_ns is None:
                superseded_at_ns = meta.get("superseded_at_ns")
            hits.append(
                SearchHit(
                    text=self._render_hit_text(
                        row["id"],
                        row.get("summary") or "",
                        row.get("event_type") or "",
                        participants,
                        valid_from=row.get("valid_from"),
                        valid_to=row.get("valid_to"),
                        recorded_at_ns=recorded_at_ns,
                    ),
                    score=float(row.get("score") or 0.0),
                    source_ids=[row["id"]],
                    valid_from=row.get("valid_from"),
                    valid_to=row.get("valid_to"),
                    recorded_at_ns=recorded_at_ns,
                    superseded_at_ns=superseded_at_ns,
                    participants=participants,
                )
            )
        return hits

    def _scope_hits(self, hits: list[SearchHit], session_id: str | None) -> list[SearchHit]:
        if not session_id:
            return hits
        allowed = {row["id"] for row in self._ledger if row.get("session_id") == session_id}
        if not allowed:
            return hits
        return [hit for hit in hits if hit.source_ids and hit.source_ids[0] in allowed]

    def _link(self, query: str) -> list[str]:
        q = f" {normalize_surface(query)} "
        occupied = [False] * len(q)
        found: list[str] = []
        for surface, entity_id in sorted(self._aliases.items(), key=lambda kv: len(kv[0]), reverse=True):
            needle = f" {surface} "
            start = 0
            while True:
                idx = q.find(needle, start)
                if idx < 0:
                    break
                span = range(idx + 1, idx + len(needle) - 1)
                if any(occupied[i] for i in span):
                    start = idx + 1
                    continue
                for i in span:
                    occupied[i] = True
                if entity_id not in found:
                    found.append(entity_id)
                break
        return found[:8]

    def _trim_token_budget(self, hits: list[SearchHit]) -> list[SearchHit]:
        if not self.token_budget:
            return hits
        from hypergraph_evaluation.metrics_phase3 import context_token_count

        kept: list[SearchHit] = []
        for hit in hits:
            candidate = kept + [hit]
            if context_token_count([item.text for item in candidate]) > int(self.token_budget) and kept:
                break
            kept.append(hit)
        return kept

    def _link_with_fallback(self, query: str) -> list[str]:
        seeds = self._link(query)
        if self.seed_mode != "hybrid" and len(seeds) >= 2:
            return seeds
        extra = self._hybrid_fallback_seeds(query)
        for entity_id in extra:
            if entity_id not in seeds:
                seeds.append(entity_id)
            if len(seeds) >= 8:
                break
        return seeds[:8]

    def _hybrid_fallback_seeds(self, query: str) -> list[str]:
        """BM25-style token overlap + dense cosine over aliases and live hyperedges."""
        from .hybrid_rag import rrf

        docs: list[tuple[str, str, list[str]]] = []
        for surface, entity_id in self._aliases.items():
            docs.append((f"alias:{surface}", surface, [entity_id]))
        for row in self._ledger:
            participants = [str(p) for p in (row.get("participants") or [])]
            text = " ".join([str(row.get("text") or ""), *participants])
            docs.append((str(row.get("id") or row.get("fact_id") or len(docs)), text, participants))
        if not docs:
            return []
        q_tokens = set(normalize_surface(query).split())
        bm25: list[tuple[str, float]] = []
        for doc_id, text, _parts in docs:
            tokens = normalize_surface(text).split()
            overlap = len(q_tokens.intersection(tokens))
            if overlap:
                bm25.append((doc_id, overlap / max(1, len(tokens))))
        bm25_ids = [doc_id for doc_id, _score in sorted(bm25, key=lambda kv: -kv[1])[:16]]
        q = np.asarray(self._embedder.embed(query), dtype=np.float32)
        dense_scores: list[tuple[str, float]] = []
        for doc_id, text, _parts in docs:
            vec = np.asarray(self._embedder.embed(text), dtype=np.float32)
            dense_scores.append((doc_id, float(vec @ q)))
        dense_ids = [doc_id for doc_id, _score in sorted(dense_scores, key=lambda kv: -kv[1])[:16]]
        by_id = {doc_id: parts for doc_id, _text, parts in docs}
        seeds: list[str] = []
        for doc_id, _score in rrf([bm25_ids, dense_ids]):
            for entity_id in by_id.get(doc_id) or []:
                if entity_id and entity_id not in seeds:
                    seeds.append(entity_id)
                if len(seeds) >= 8:
                    return seeds
        return seeds

    def _bulk_rpc(self, which: str) -> None:
        assert self._client is not None
        stub = self._client._stub
        meta = self._client._metadata
        timeout = self._client.timeout
        if which == "begin":
            stub.BeginBulkLoad(pb.BeginBulkLoadRequest(), timeout=timeout, metadata=meta)
        elif which == "commit":
            stub.CommitBulkLoad(pb.CommitBulkLoadRequest(), timeout=timeout, metadata=meta)
        else:
            stub.AbortBulkLoad(pb.AbortBulkLoadRequest(), timeout=timeout, metadata=meta)

    def _insert_grpc(self, edge: Hyperedge, supersedes: str | None) -> str:
        assert self._client is not None
        request = pb.InsertHyperedgeRequest(hyperedge=edge.to_pb())
        if supersedes:
            request.supersedes_edge_id = supersedes
        response = self._client._stub.InsertHyperedge(
            request, timeout=self._client.timeout, metadata=self._client._metadata
        )
        return response.hyperedge_id

    def _payload_recorded_at(self, edge_id: str, vector: Any, as_of: int) -> int | None:
        assert self._client is not None
        request = pb.QueryTemporalRequest(
            query_embedding_raw=to_f32_bytes(vector),
            target_timestamp_epoch=as_of,
            top_k=32,
        )
        response = self._client._stub.QueryTemporalContext(
            request, timeout=self._client.timeout, metadata=self._client._metadata
        )
        for payload in response.matched_edges:
            if payload.id == edge_id and payload.HasField("recorded_at_ns"):
                return int(payload.recorded_at_ns)
        if response.matched_edges and response.matched_edges[0].HasField("recorded_at_ns"):
            return int(response.matched_edges[0].recorded_at_ns)
        return None

    def _search_grpc(
        self,
        seeds: list[str],
        as_of: int,
        vector: Any,
        top_k: int,
        known_at: int | None,
        known_at_ns: int | None,
        event_types: list[str] | None = None,
        k_hops: int | None = None,
    ) -> tuple[list[SearchHit], int]:
        assert self._client is not None
        start = time.perf_counter_ns()
        hops = self.k_hops if k_hops is None else k_hops
        if seeds and self.temporal != "none":
            request = pb.TraverseTemporalRequest(
                seed_entity_ids=seeds,
                k_hops=hops,
                as_of_epoch=as_of,
                query_embedding_raw=to_f32_bytes(vector),
                decay_lambda=self.decay_lambda,
                top_k=top_k,
                event_types=event_types or [],
            )
            if known_at_ns is not None:
                request.known_at_ns = int(known_at_ns)
            elif self.temporal == "bitemporal" and known_at is not None:
                request.known_at_ns = int(known_at) * 1_000_000_000 + 999_999_999
            response = self._client._stub.TraverseTemporalContext(
                request, timeout=self._client.timeout, metadata=self._client._metadata
            )
        else:
            request = pb.QueryTemporalRequest(
                query_embedding_raw=to_f32_bytes(vector),
                target_timestamp_epoch=as_of,
                decay_lambda=self.decay_lambda,
                top_k=top_k,
            )
            if known_at_ns is not None:
                request.known_at_ns = int(known_at_ns)
            elif self.temporal == "bitemporal" and known_at is not None:
                request.known_at_ns = int(known_at) * 1_000_000_000 + 999_999_999
            response = self._client._stub.QueryTemporalContext(
                request, timeout=self._client.timeout, metadata=self._client._metadata
            )
        core = time.perf_counter_ns() - start
        hits = []
        scores = list(response.decay_scores)
        for i, payload in enumerate(response.matched_edges):
            boundary = payload.temporal_boundary
            participants = [p.entity_id for p in payload.participants]
            hits.append(
                SearchHit(
                    text=self._render_hit_text(
                        payload.id,
                        payload.summary,
                        payload.event_type,
                        participants,
                        valid_from=boundary.valid_from_epoch if boundary.HasField("valid_from_epoch") else None,
                        valid_to=boundary.valid_to_epoch if boundary.HasField("valid_to_epoch") else None,
                        recorded_at_ns=int(payload.recorded_at_ns) if payload.HasField("recorded_at_ns") else None,
                    ),
                    score=float(scores[i]) if i < len(scores) else 0.0,
                    source_ids=[payload.id],
                    valid_from=boundary.valid_from_epoch if boundary.HasField("valid_from_epoch") else None,
                    valid_to=boundary.valid_to_epoch if boundary.HasField("valid_to_epoch") else None,
                    recorded_at_ns=int(payload.recorded_at_ns) if payload.HasField("recorded_at_ns") else None,
                    superseded_at_ns=int(payload.superseded_at_ns) if payload.HasField("superseded_at_ns") else None,
                    participants=participants,
                )
            )
        return hits, core

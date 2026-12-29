"""Hybrid BM25 (SQLite FTS5) + dense retrieval with reciprocal rank fusion."""

from __future__ import annotations

import re
import sqlite3
import time
from pathlib import Path

import numpy as np

from hypergraph_evaluation.embedder import shared_embedder
from hypergraph_evaluation.extract.pipeline import split_text_tokens, token_count_text

from .base import BackendStats, IngestReceipt, MemoryBackendAdapter, SearchHit, SearchResult, Turn

try:
    import faiss
except ImportError:
    faiss = None

HYBRID_CHUNK_TOKENS = 768
HYBRID_CHUNK_OVERLAP = 64
_FTS_TOKEN = re.compile(r"[A-Za-z0-9]+")


def rrf(rank_lists: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranks in rank_lists:
        for rank, doc_id in enumerate(ranks, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])


def sanitize_fts_query(query: str, *, max_terms: int = 16) -> str:
    """Turn a natural-language question into a safe FTS5 MATCH string."""
    tokens = [tok for tok in _FTS_TOKEN.findall(query or "") if len(tok) > 1][:max_terms]
    if not tokens:
        return ""
    return " OR ".join(f'"{tok}"' for tok in tokens)


class HybridRagAdapter(MemoryBackendAdapter):
    name = "hybrid_rag"
    mode = "controlled"

    def __init__(self, *, embedding_dim: int = 256) -> None:
        self.embedding_dim = embedding_dim
        self._embedder = shared_embedder(embedding_dim)
        self._db: sqlite3.Connection | None = None
        self._docs: dict[str, Turn] = {}
        self._vectors: list[np.ndarray] = []
        self._ids: list[str] = []
        self._index = None
        self._stats = BackendStats(known_at_supported=False)
        self._storage_dir: Path | None = None
        self._session_id: str | None = None
        self._recorded_at_ns: dict[str, int] = {}

    def set_session_scope(self, session_id: str | None) -> None:
        self._session_id = session_id
        self._index = None

    def reset(self, *, run_id: str, storage_dir: Path) -> None:
        storage_dir.mkdir(parents=True, exist_ok=True)
        self._storage_dir = storage_dir
        if self._db is not None:
            self._db.close()
        db_path = storage_dir / "fts.db"
        if db_path.exists():
            db_path.unlink()
        self._db = sqlite3.connect(db_path)
        self._db.execute("CREATE VIRTUAL TABLE docs USING fts5(id, text)")
        self._docs = {}
        self._vectors = []
        self._ids = []
        self._index = None
        self._session_id = None
        self._recorded_at_ns = {}
        self._stats = BackendStats(known_at_supported=False)

    def ingest_turn(self, turn: Turn) -> IngestReceipt:
        assert self._db is not None
        start = time.perf_counter_ns()
        recorded_at_ns = time.time_ns()
        pieces = split_text_tokens(
            turn.text, max_tokens=HYBRID_CHUNK_TOKENS, overlap=HYBRID_CHUNK_OVERLAP
        )
        n_units = 0
        tokens = 0
        for i, piece in enumerate(pieces):
            doc_id = turn.turn_id if len(pieces) == 1 else f"{turn.turn_id}-c{i}"
            chunk = Turn(
                turn.session_id,
                doc_id,
                turn.role,
                turn.speaker,
                piece,
                turn.timestamp,
                dict(turn.metadata),
            )
            self._db.execute("INSERT INTO docs(id, text) VALUES (?, ?)", (doc_id, piece))
            vec = np.asarray(self._embedder.embed(piece), dtype=np.float32)
            self._docs[doc_id] = chunk
            self._ids.append(doc_id)
            self._vectors.append(vec)
            self._recorded_at_ns[doc_id] = recorded_at_ns
            n_units += 1
            tokens += max(1, token_count_text(piece) or len(piece.split()))
        self._db.commit()
        self._index = None
        ns = time.perf_counter_ns() - start
        self._stats.ingest_tokens += tokens
        return IngestReceipt(n_units, tokens, 0, 0.0, ns, {"recorded_at_ns": recorded_at_ns})

    def search(
        self,
        query: str,
        *,
        as_of: int | None = None,
        known_at: int | None = None,
        top_k: int = 10,
        session_id: str | None = None,
    ) -> SearchResult:
        assert self._db is not None
        scope = session_id if session_id is not None else self._session_id
        start = time.perf_counter_ns()
        allowed = None
        if scope is not None:
            allowed = {doc_id for doc_id, turn in self._docs.items() if turn.session_id == scope}
        if as_of is not None:
            visible = {doc_id for doc_id, turn in self._docs.items() if int(turn.timestamp) <= int(as_of)}
            allowed = visible if allowed is None else (allowed & visible)
        bm25_ids: list[str] = []
        match = sanitize_fts_query(query)
        if match:
            try:
                rows = self._db.execute(
                    "SELECT id FROM docs WHERE docs MATCH ? ORDER BY rank LIMIT ?",
                    (match, max(len(self._ids), top_k * 4, 10)),
                ).fetchall()
                bm25_ids = [r[0] for r in rows if allowed is None or r[0] in allowed][: max(top_k * 4, 10)]
            except sqlite3.OperationalError:
                bm25_ids = []
        dense_ids: list[str] = []
        scoped_ids = [doc_id for doc_id in self._ids if allowed is None or doc_id in allowed]
        scoped_vectors = [self._vectors[i] for i, doc_id in enumerate(self._ids) if allowed is None or doc_id in allowed]
        if scoped_vectors:
            matrix = np.stack(scoped_vectors)
            q = np.asarray(self._embedder.embed(query), dtype=np.float32)
            if faiss is not None:
                index = faiss.IndexFlatIP(matrix.shape[1])
                norms = np.linalg.norm(matrix, axis=1, keepdims=True)
                index.add(matrix / np.maximum(norms, 1e-12))
                qn = q / max(float(np.linalg.norm(q)), 1e-12)
                _, idx = index.search(qn[None, :], min(len(scoped_ids), max(top_k * 4, 10)))
                dense_ids = [scoped_ids[int(i)] for i in idx[0] if i >= 0]
            else:
                scores = matrix @ q
                order = np.argsort(-scores)[: max(top_k * 4, 10)]
                dense_ids = [scoped_ids[int(i)] for i in order]
        fused = rrf([bm25_ids, dense_ids])[:top_k]
        hits = []
        for doc_id, score in fused:
            turn = self._docs[doc_id]
            hits.append(
                SearchHit(
                    turn.text,
                    float(score),
                    [doc_id],
                    valid_from=turn.timestamp,
                    recorded_at_ns=self._recorded_at_ns.get(doc_id),
                )
            )
        ns = time.perf_counter_ns() - start
        self._stats.search_latencies_ns.append(ns)
        self._stats.e2e_latencies_ns.append(ns)
        return SearchResult(hits, ns, ns, sum(max(1, len(h.text.split())) for h in hits))

    def get_stats(self) -> BackendStats:
        if self._storage_dir is not None:
            db = self._storage_dir / "fts.db"
            self._stats.storage_bytes = db.stat().st_size if db.exists() else 0
        return self._stats

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None

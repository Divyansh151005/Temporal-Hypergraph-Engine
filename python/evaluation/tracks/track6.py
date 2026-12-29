"""Track 6: storage-layer / oracle-seed head-to-head. Zero LLM calls."""

from __future__ import annotations

import hashlib
import json
import random
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np
from hypergraph_client import HashingEmbedder, to_f32_bytes

from hypergraph_evaluation.adapters.thg import DEFAULT_DECAY_LAMBDA, ThgAdapter
from hypergraph_evaluation.cache import LEDGER
from hypergraph_evaluation.competitor_bench import (
    HashEmbedder,
    NetworkXContender,
    TokenCounter,
    WorldBuilder,
    build_articles,
    generate_queries,
    render_fact,
)
from hypergraph_evaluation.harness.fingerprint import capture_fingerprint
from hypergraph_evaluation.harness.pricing import pricing_table_record
from hypergraph_evaluation.harness.schema import SCHEMA_VERSION, config_sha256, empty_result, validate_result
from hypergraph_evaluation.metrics_phase3 import bootstrap_ci, latency_summary_ns, precision_recall_f1

try:
    import faiss
except ImportError:
    faiss = None

SMOKE = {"entities": 400, "facts": 2000, "queries": 200, "hops": 3, "top_k": 16}
DEV = {"entities": 20_000, "facts": 100_000, "queries": 400, "hops": 3, "top_k": 16}
FULL = {"entities": 100_000, "facts": 500_000, "queries": 1000, "hops": 3, "top_k": 16}
PROFILES = {"smoke": SMOKE, "dev": DEV, "full": FULL}
WARMUP_QUERIES = 50
TRACK6_DECAY_LAMBDA = DEFAULT_DECAY_LAMBDA

ALL_BACKENDS = (
    "thg_pyo3",
    "thg_grpc_uds",
    "thg_grpc_tcp",
    "networkx",
    "networkx_temporal",
    "faiss",
    "faiss_hnsw",
    "bm25_dense",
    "falkor",
    "lancedb",
)


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _recall_f1(retrieved: list[int], gold: tuple[int, ...]) -> dict[str, float]:
    return precision_recall_f1([str(i) for i in retrieved], [str(i) for i in gold])


def _jaccard(left: list[int], right: list[int]) -> float:
    a, b = set(left), set(right)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _stale_rate(world, retrieved: list[int], as_of: int) -> float:
    if not retrieved:
        return 0.0
    stale = sum(1 for fid in retrieved if not world.facts[fid].valid_at(as_of))
    return stale / len(retrieved)


def _warmup_pairs(queries, qvecs, n: int = WARMUP_QUERIES):
    if not queries:
        return []
    pairs = list(zip(queries, qvecs))
    out = []
    while len(out) < n:
        out.extend(pairs)
    return out[:n]


class _FaissStore:
    def __init__(self, world, vectors: np.ndarray, hnsw: bool) -> None:
        if faiss is None:
            raise RuntimeError("faiss is not installed")
        self.world = world
        matrix = np.ascontiguousarray(vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12), dtype=np.float32)
        started = time.perf_counter()
        if hnsw:
            index = faiss.IndexHNSWFlat(matrix.shape[1], 32)
            index.hnsw.efSearch = 64
        else:
            index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        self.index = index
        self.ingest_secs = time.perf_counter() - started
        self.name = "faiss_hnsw" if hnsw else "faiss"

    def retrieve(self, qvec: np.ndarray, top_k: int) -> tuple[list[int], str, int]:
        q = np.ascontiguousarray(qvec[None, :] / max(float(np.linalg.norm(qvec)), 1e-12), dtype=np.float32)
        start = time.perf_counter_ns()
        _, idx = self.index.search(q, top_k)
        ns = time.perf_counter_ns() - start
        hits = [int(i) for i in idx[0] if i >= 0]
        text = "\n".join(render_fact(self.world, self.world.facts[i]) for i in hits)
        return hits, text, ns


class _Bm25Dense:
    def __init__(self, world, vectors: np.ndarray) -> None:
        self.world = world
        self.vectors = vectors
        started = time.perf_counter()
        self.db = sqlite3.connect(":memory:")
        self.db.execute("CREATE VIRTUAL TABLE facts USING fts5(id, text)")
        for fact in world.facts:
            self.db.execute("INSERT INTO facts(id, text) VALUES (?, ?)", (str(fact.id), fact.text))
        self.db.commit()
        self.ingest_secs = time.perf_counter() - started
        self.name = "bm25_dense"

    def retrieve(self, query: str, qvec: np.ndarray, top_k: int) -> tuple[list[int], str, int]:
        start = time.perf_counter_ns()
        bm25: list[int] = []
        try:
            rows = self.db.execute(
                "SELECT id FROM facts WHERE facts MATCH ? ORDER BY rank LIMIT ?",
                (query, top_k * 4),
            ).fetchall()
            bm25 = [int(r[0]) for r in rows]
        except sqlite3.OperationalError:
            bm25 = []
        scores = self.vectors @ qvec
        dense = list(np.argsort(-scores)[: top_k * 4])
        fused: dict[int, float] = {}
        for rank, fid in enumerate(bm25, start=1):
            fused[fid] = fused.get(fid, 0.0) + 1.0 / (60 + rank)
        for rank, fid in enumerate(dense, start=1):
            fused[int(fid)] = fused.get(int(fid), 0.0) + 1.0 / (60 + rank)
        hits = [fid for fid, _ in sorted(fused.items(), key=lambda kv: -kv[1])[:top_k]]
        ns = time.perf_counter_ns() - start
        text = "\n".join(render_fact(self.world, self.world.facts[i]) for i in hits)
        return hits, text, ns


def _query_row(world, query, retrieved: list[int], scores: dict[str, float], latency_ns: int) -> dict[str, Any]:
    return {
        "id": query.id,
        "f1": scores["f1"],
        "precision": scores["precision"],
        "recall": scores["recall"],
        "stale": _stale_rate(world, retrieved, query.as_of),
        "latency_ns": latency_ns,
        "retrieved": retrieved,
        "gold": list(query.gold),
        "hops": query.hops,
        "as_of": query.as_of,
        "seeds": list(query.seeds),
        "event_types": list(query.event_types),
    }


def _thg_run(backend: str, world, queries, fact_vectors, qvecs, profile, storage: Path) -> dict[str, Any]:
    transport = {"thg_pyo3": "pyo3", "thg_grpc_uds": "grpc_uds", "thg_grpc_tcp": "grpc_tcp"}[backend]
    adapter = ThgAdapter(
        transport=transport,
        temporal="valid_only",
        embedding_dim=fact_vectors.shape[1],
        k_hops=profile["hops"],
        decay_lambda=TRACK6_DECAY_LAMBDA,
    )
    adapter.reset(run_id="track6", storage_dir=storage)
    ingest_start = time.perf_counter()
    id_map: dict[str, int] = {}
    for fact, vector in zip(world.facts, fact_vectors):
        row = adapter.ingest_fact(
            event_type=fact.event_type,
            participants=[world.label(p) for p in fact.participants],
            valid_from=fact.valid_from,
            valid_to=fact.valid_to,
            text=fact.text,
            fact_id=str(fact.id),
        )
        id_map[row["id"]] = fact.id
    adapter.commit_ingest()
    ingest_secs = time.perf_counter() - ingest_start
    for query, _qvec in _warmup_pairs(queries, qvecs):
        seeds = [world.label(s) for s in query.seeds]
        adapter.search(
            query.text,
            as_of=query.as_of,
            top_k=profile["top_k"],
            seeds=seeds,
            event_types=list(query.event_types),
            k_hops=query.hops,
        )
    per_query = []
    latencies = []
    e2e = []
    retrieved_by_id: dict[str, list[int]] = {}
    for query, qvec in zip(queries, qvecs):
        seeds = [world.label(s) for s in query.seeds]
        result = adapter.search(
            query.text,
            as_of=query.as_of,
            top_k=profile["top_k"],
            seeds=seeds,
            event_types=list(query.event_types),
            k_hops=query.hops,
        )
        retrieved = [id_map[h.source_ids[0]] for h in result.contexts if h.source_ids and h.source_ids[0] in id_map]
        scores = _recall_f1(retrieved, query.gold)
        latencies.append(result.latency_ns)
        e2e.append(result.e2e_latency_ns)
        retrieved_by_id[query.id] = retrieved
        per_query.append(_query_row(world, query, retrieved, scores, result.latency_ns))
    reopen = adapter.reopen() if transport == "pyo3" else 0.0
    stats = adapter.get_stats()
    adapter.close()
    return {
        "ingest_secs": ingest_secs,
        "reopen_secs": reopen,
        "latencies": latencies,
        "e2e": e2e,
        "per_query": per_query,
        "retrieved_by_id": retrieved_by_id,
        "stats": stats,
        "known_at_supported": True,
    }


def run_track6(
    *,
    mode: str,
    backends: list[str],
    run_dir: Path,
    run_id: str,
    seed: int = 3,
) -> list[dict[str, Any]]:
    profile = dict(PROFILES[mode])
    world = WorldBuilder(profile["entities"], profile["facts"], seed).build()
    build_articles(world, TokenCounter(), random.Random(seed + 1))
    queries = generate_queries(world, profile["queries"], profile["hops"], seed + 2)
    embedder = HashEmbedder(256)
    fact_vectors = embedder.encode([f.text for f in world.facts])
    qvecs = embedder.encode([q.text for q in queries])
    fingerprint = capture_fingerprint()
    pricing = pricing_table_record()
    dataset = {
        "name": "competitor_world",
        "split": mode,
        "sha256": _sha({"entities": profile["entities"], "facts": len(world.facts), "seed": seed, "queries": len(queries)}),
        "n_items": len(queries),
    }
    outputs = []
    retrieved_maps: dict[str, dict[str, list[int]]] = {}
    pending: list[tuple[str, dict[str, Any] | None, str, str | None, dict[str, Any]]] = []
    for backend in backends:
        LEDGER.set_slice("6", backend)
        storage = run_dir / "stores" / backend
        notes = ["storage-layer oracle-seed Track 6; not a Tracks 1-5 headline"]
        status = "ok"
        reason = None
        payload: dict[str, Any] | None = None
        try:
            if backend in {"thg_pyo3", "thg_grpc_uds", "thg_grpc_tcp"}:
                payload = _thg_run(backend, world, queries, fact_vectors, qvecs, profile, storage)
            elif backend in {"networkx", "networkx_temporal"}:
                contender = NetworkXContender(
                    world, fact_vectors, profile["hops"], profile["top_k"], backend == "networkx_temporal", True
                )
                for query, qvec in _warmup_pairs(queries, qvecs):
                    contender.retrieve(query, qvec)
                per_query, latencies = [], []
                retrieved_by_id: dict[str, list[int]] = {}
                for query, qvec in zip(queries, qvecs):
                    retrieval = contender.retrieve(query, qvec)
                    scores = _recall_f1(retrieval.facts, query.gold)
                    latencies.append(retrieval.ns)
                    retrieved_by_id[query.id] = list(retrieval.facts)
                    per_query.append(_query_row(world, query, list(retrieval.facts), scores, retrieval.ns))
                payload = {
                    "ingest_secs": contender.ingest_secs,
                    "reopen_secs": 0.0,
                    "latencies": latencies,
                    "e2e": latencies,
                    "per_query": per_query,
                    "retrieved_by_id": retrieved_by_id,
                    "stats": None,
                    "known_at_supported": False,
                }
            elif backend in {"faiss", "faiss_hnsw"}:
                store = _FaissStore(world, fact_vectors, backend == "faiss_hnsw")
                for _query, qvec in _warmup_pairs(queries, qvecs):
                    store.retrieve(qvec, profile["top_k"])
                per_query, latencies = [], []
                retrieved_by_id = {}
                for query, qvec in zip(queries, qvecs):
                    hits, _text, ns = store.retrieve(qvec, profile["top_k"])
                    scores = _recall_f1(hits, query.gold)
                    latencies.append(ns)
                    retrieved_by_id[query.id] = hits
                    per_query.append(_query_row(world, query, hits, scores, ns))
                payload = {
                    "ingest_secs": store.ingest_secs,
                    "reopen_secs": 0.0,
                    "latencies": latencies,
                    "e2e": latencies,
                    "per_query": per_query,
                    "retrieved_by_id": retrieved_by_id,
                    "stats": None,
                    "known_at_supported": False,
                }
            elif backend == "bm25_dense":
                store = _Bm25Dense(world, fact_vectors)
                for query, qvec in _warmup_pairs(queries, qvecs):
                    store.retrieve(query.text, qvec, profile["top_k"])
                per_query, latencies = [], []
                retrieved_by_id = {}
                for query, qvec in zip(queries, qvecs):
                    hits, _text, ns = store.retrieve(query.text, qvec, profile["top_k"])
                    scores = _recall_f1(hits, query.gold)
                    latencies.append(ns)
                    retrieved_by_id[query.id] = hits
                    per_query.append(_query_row(world, query, hits, scores, ns))
                payload = {
                    "ingest_secs": store.ingest_secs,
                    "reopen_secs": 0.0,
                    "latencies": latencies,
                    "e2e": latencies,
                    "per_query": per_query,
                    "retrieved_by_id": retrieved_by_id,
                    "stats": None,
                    "known_at_supported": False,
                }
            elif backend == "falkor":
                payload = _falkor_run(world, queries, fact_vectors, qvecs, profile)
            elif backend == "lancedb":
                status, reason = _lancedb_status()
            else:
                status, reason = "not_run", f"unknown backend {backend}"
        except Exception as error:  # noqa: BLE001 - record skip, never invent a score
            status, reason = "not_run", f"{type(error).__name__}: {error}"

        config = {
            "mode": mode,
            "backend": backend,
            "profile": profile,
            "seed": seed,
            "embedder": "hashing-256",
            "decay_lambda": TRACK6_DECAY_LAMBDA,
            "planned_hops": True,
            "warmup_queries": WARMUP_QUERIES,
            "query_plan": "query.hops + oracle event_types",
        }
        if payload is not None:
            retrieved_maps[backend] = payload["retrieved_by_id"]
        pending.append((backend, payload, status, reason, {"notes": notes, "config": config}))

    nx = retrieved_maps.get("networkx", {})
    nxt = retrieved_maps.get("networkx_temporal", {})
    for backend, payload, status, reason, extra in pending:
        LEDGER.set_slice("6", backend)
        notes = extra["notes"]
        config = extra["config"]
        record = empty_result(
            run_id=run_id,
            track="6",
            backend=backend,
            mode=mode,
            oracle=True,
            storage_layer=True,
            known_at_supported=bool(payload and payload["known_at_supported"]),
            status=status,
            fingerprint=fingerprint,
            config=config,
            config_sha256=config_sha256(config),
            dataset=dataset,
            models={"extract": None, "embed": "hashing-256", "answer": None, "judge": None},
            pricing_table=pricing,
            cost_ledger=LEDGER.result_ledger(),
            notes=notes,
        )
        if status != "ok" or payload is None:
            record["notes"].append(reason or "not_run")
            record["metrics"] = {}
            record["per_query"] = []
            record["stages"] = {"ingest": {"status": status, "reason": reason}}
        else:
            j_nx = []
            j_nxt = []
            for row in payload["per_query"]:
                retrieved = row["retrieved"]
                if nx:
                    row["jaccard_vs_networkx"] = _jaccard(retrieved, nx.get(row["id"], []))
                    j_nx.append(row["jaccard_vs_networkx"])
                if nxt:
                    row["jaccard_vs_networkx_temporal"] = _jaccard(retrieved, nxt.get(row["id"], []))
                    j_nxt.append(row["jaccard_vs_networkx_temporal"])
            f1s = [row["f1"] for row in payload["per_query"]]
            recalls = [row["recall"] for row in payload["per_query"]]
            stales = [row["stale"] for row in payload["per_query"]]
            record["metrics"] = {
                "f1": bootstrap_ci(f1s, resamples=1000, seed=7),
                "recall": bootstrap_ci(recalls, resamples=1000, seed=7),
                "stale": bootstrap_ci(stales, resamples=1000, seed=7),
                "latency_ns": latency_summary_ns(payload["latencies"]),
                "e2e_latency_ns": latency_summary_ns(payload["e2e"]),
                "ingest_secs": payload["ingest_secs"],
                "reopen_secs": payload["reopen_secs"],
                "warmup_queries": WARMUP_QUERIES,
            }
            if j_nx:
                record["metrics"]["jaccard_vs_networkx"] = bootstrap_ci(j_nx, resamples=1000, seed=7)
            if j_nxt:
                record["metrics"]["jaccard_vs_networkx_temporal"] = bootstrap_ci(j_nxt, resamples=1000, seed=7)
            record["per_query"] = payload["per_query"]
            record["stages"] = {
                "ingest": {"secs": payload["ingest_secs"], "errors": 0},
                "search": {"n": len(payload["per_query"]), "errors": 0, "warmup": WARMUP_QUERIES},
            }
            raw_path = run_dir / f"track6_{backend}.latency_ns.json"
            raw_path.write_text(json.dumps(payload["latencies"]) + "\n")
        problems = validate_result(record)
        if problems:
            raise RuntimeError(f"{backend} result schema: {problems}")
        out = run_dir / f"track6_{backend}.json"
        out.write_text(json.dumps(record, indent=2) + "\n")
        outputs.append(record)
    return outputs


def _falkor_python() -> Path | None:
    root = Path(__file__).resolve().parents[3] / "benchmarks" / "envs" / "falkor"
    for candidate in (root / ".venv" / "bin" / "python", root / ".venv" / "bin" / "python3"):
        if candidate.exists():
            return candidate
    return None


def _falkor_status() -> tuple[str, str]:
    import subprocess

    python = _falkor_python()
    if python is None:
        return "not_run", "isolated Falkor env is missing; uv sync --project benchmarks/envs/falkor --python 3.12"
    worker = Path(__file__).resolve().parents[3] / "benchmarks" / "envs" / "falkor" / "worker.py"
    proc = subprocess.run([str(python), str(worker), "--self-test"], capture_output=True, text=True)
    if proc.returncode != 0:
        return "not_run", (proc.stderr or proc.stdout or "falkor self-test failed")[:400]
    return "ok", ""


def _world_payload(world) -> dict[str, Any]:
    return {
        "names": list(world.names),
        "kinds": list(world.kinds),
        "facts": [
            {
                "id": fact.id,
                "event_type": fact.event_type,
                "participants": list(fact.participants),
                "valid_from": fact.valid_from,
                "valid_to": fact.valid_to,
                "text": fact.text,
            }
            for fact in world.facts
        ],
    }


def _falkor_rpc(proc, payload: dict[str, Any]) -> dict[str, Any]:
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(json.dumps(payload) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        err = proc.stderr.read() if proc.stderr is not None else ""
        raise RuntimeError(f"falkor worker closed stdout: {err[:400]}")
    return json.loads(line)


def _falkor_run(world, queries, fact_vectors, qvecs, profile) -> dict[str, Any]:
    import subprocess

    status, reason = _falkor_status()
    if status != "ok":
        raise RuntimeError(reason)
    python = _falkor_python()
    worker = Path(__file__).resolve().parents[3] / "benchmarks" / "envs" / "falkor" / "worker.py"
    proc = subprocess.Popen(
        [str(python), str(worker), "--serve"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        ingest = _falkor_rpc(
            proc,
            {
                "op": "ingest",
                "world": _world_payload(world),
                "fact_vectors": fact_vectors.astype(float).tolist(),
                "top_k": profile["top_k"],
            },
        )
        if ingest.get("status") != "ok":
            raise RuntimeError(ingest.get("reason") or "falkor ingest failed")
        query_payloads = []
        for query, qvec in zip(queries, qvecs):
            query_payloads.append((
                {
                    "id": query.id,
                    "seeds": list(query.seeds),
                    "as_of": query.as_of,
                    "hops": query.hops,
                    "event_types": list(query.event_types),
                    "top_k": profile["top_k"],
                },
                qvec.astype(float).tolist(),
                query,
            ))
        warmup = []
        while len(warmup) < WARMUP_QUERIES and query_payloads:
            warmup.extend(query_payloads)
        for spec, qvec, _query in warmup[:WARMUP_QUERIES]:
            _falkor_rpc(proc, {"op": "query", "query": spec, "qvec": qvec})
        per_query, latencies, e2e = [], [], []
        retrieved_by_id: dict[str, list[int]] = {}
        for spec, qvec, query in query_payloads:
            started = time.perf_counter_ns()
            result = _falkor_rpc(proc, {"op": "query", "query": spec, "qvec": qvec})
            e2e_ns = time.perf_counter_ns() - started
            if result.get("status") != "ok":
                raise RuntimeError(result.get("reason") or "falkor query failed")
            retrieved = [int(i) for i in result["retrieved"]]
            scores = _recall_f1(retrieved, query.gold)
            latencies.append(int(result["latency_ns"]))
            e2e.append(e2e_ns)
            retrieved_by_id[query.id] = retrieved
            per_query.append(_query_row(world, query, retrieved, scores, int(result["latency_ns"])))
        _falkor_rpc(proc, {"op": "close"})
        return {
            "ingest_secs": float(ingest["ingest_secs"]),
            "reopen_secs": 0.0,
            "latencies": latencies,
            "e2e": e2e,
            "per_query": per_query,
            "retrieved_by_id": retrieved_by_id,
            "stats": None,
            "known_at_supported": False,
        }
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)


def _lancedb_status() -> tuple[str, str]:
    try:
        import lancedb  # noqa: F401
    except Exception as error:  # noqa: BLE001
        return "not_run", f"LanceDB import failed: {error}"
    return "not_run", "LanceDB imported but was not scored in this smoke run"

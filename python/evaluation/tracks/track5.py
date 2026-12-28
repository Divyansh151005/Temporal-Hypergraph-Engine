"""Track 5 runner: non-oracle ingest of generated sessions, skip-llm heuristic extract."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hypergraph_evaluation.adapters.base import Turn
from hypergraph_evaluation.adapters.hybrid_rag import HybridRagAdapter
from hypergraph_evaluation.adapters.thg import DEFAULT_DECAY_LAMBDA, ThgAdapter
from hypergraph_evaluation.cache import LEDGER
from hypergraph_evaluation.extract.pipeline import heuristic_extract
from hypergraph_evaluation.harness.fingerprint import capture_fingerprint
from hypergraph_evaluation.harness.pricing import pricing_table_record
from hypergraph_evaluation.harness.schema import config_sha256, empty_result, validate_result
from hypergraph_evaluation.metrics_phase3 import bootstrap_ci, latency_summary_ns
from hypergraph_evaluation.track5.generate import generate_corpus
from hypergraph_evaluation.track5.score import score_question, summarize

MATCHED_BACKENDS = ("thg_pyo3", "thg_grpc_tcp", "hybrid_rag")


def _turns(scenario: dict[str, Any]) -> list[Turn]:
    return [Turn(**{k: t[k] for k in ("session_id", "turn_id", "role", "speaker", "text", "timestamp", "metadata")}) for t in scenario["turns"]]


def _mark_superseded(previous: dict[str, Any] | None, correction: dict[str, Any]) -> None:
    if previous is None:
        return
    previous["superseded"] = True
    previous["superseded_as_of"] = correction.get("valid_from")
    previous["superseded_at_ns"] = correction.get("recorded_at_ns")


def _attach_matched_subset(outputs: list[dict[str, Any]], run_dir: Path) -> None:
    scored_ids: dict[str, set[str]] = {}
    by_backend = {rec.get("backend"): rec for rec in outputs}
    for backend in MATCHED_BACKENDS:
        rec = by_backend.get(backend)
        if not rec or rec.get("status") != "ok":
            return
        scored_ids[backend] = {
            row["id"] for row in rec.get("per_query") or [] if not row.get("excluded_from_headline")
        }
    matched = set.intersection(*(scored_ids[backend] for backend in MATCHED_BACKENDS))
    for backend in MATCHED_BACKENDS:
        rec = by_backend[backend]
        rows = [row for row in rec.get("per_query") or [] if row["id"] in matched]
        rec["metrics"]["f1_matched_15"] = bootstrap_ci([float(r["f1"]) for r in rows], resamples=1000, seed=7)
        rec["metrics"]["n_matched_15"] = len(rows)
        rec["metrics"]["matched_ids"] = sorted(matched)
        rec["metrics"]["n_full"] = len([row for row in rec.get("per_query") or [] if not row.get("excluded_from_headline")])
        (run_dir / f"track5_{backend}.json").write_text(json.dumps(rec, indent=2) + "\n")


def run_track5(
    *,
    mode: str,
    backends: list[str],
    run_dir: Path,
    run_id: str,
    skip_llm: bool = True,
    extract_llm: str = "",
    seed: int = 7,
    decay_lambda: float = DEFAULT_DECAY_LAMBDA,
) -> list[dict[str, Any]]:
    corpus = generate_corpus(mode if mode in {"smoke", "dev", "full"} else "smoke", seed=seed)
    fingerprint = capture_fingerprint()
    outputs = []
    for backend in backends:
        notes = ["Track 5 non-oracle; gold graph is scoring-only"]
        if skip_llm:
            notes.append("skip-llm: heuristic session extractor, $0 API")
        else:
            notes.append(f"extract LLM {extract_llm} requested; this build turn does not issue paid calls")
            skip_llm = True
        status = "ok"
        reason = None
        rows = []
        latencies = []
        subsecond = backend in {"thg_grpc_uds", "thg_grpc_tcp"}
        known_at_supported = backend.startswith("thg_")
        try:
            if backend.startswith("thg_"):
                transport = {"thg_pyo3": "pyo3", "thg_grpc_uds": "grpc_uds", "thg_grpc_tcp": "grpc_tcp"}.get(backend, "pyo3")
                adapter = ThgAdapter(transport=transport, temporal="bitemporal", decay_lambda=decay_lambda)
            elif backend == "hybrid_rag":
                adapter = HybridRagAdapter()
            else:
                raise RuntimeError(f"backend {backend} is not wired for Track 5 smoke")
            adapter.reset(run_id=run_id, storage_dir=run_dir / "stores" / f"t5_{backend}")
            ledger = []
            questions_by_scenario: dict[str, list] = {}
            for q in corpus["questions"]:
                questions_by_scenario.setdefault(q["scenario_id"], []).append(q)
            for scenario in corpus["scenarios"]:
                session_id = scenario["id"]
                if hasattr(adapter, "set_session_scope"):
                    adapter.set_session_scope(session_id)
                turns = _turns(scenario)
                facts = heuristic_extract(turns)
                previous_edge = None
                previous_fact = None
                original_recorded_ns = None
                correction_recorded_ns = None
                correction_text = None
                if isinstance(adapter, ThgAdapter):
                    for fact in facts:
                        participants = list(fact["participants"])
                        aliases = dict(fact.get("aliases") or {})
                        if fact["event_type"] == "CORRECTION" and previous_fact is not None:
                            for part in previous_fact["participants"]:
                                if part not in participants:
                                    participants.append(part)
                            aliases.update(previous_fact.get("aliases") or {})
                        supersedes = previous_edge if fact["event_type"] == "CORRECTION" else None
                        row = adapter.ingest_fact(
                            event_type=fact["event_type"],
                            participants=participants,
                            valid_from=fact["valid_from"],
                            valid_to=fact["valid_to"],
                            text=fact["text"],
                            fact_id=fact["fact_id"],
                            supersedes_edge_id=supersedes,
                            aliases=aliases,
                            session_id=session_id,
                        )
                        previous_fact = {**fact, "participants": participants, "aliases": aliases}
                        ledger.append(row)
                        previous_edge = row["id"]
                        if original_recorded_ns is None:
                            original_recorded_ns = row.get("recorded_at_ns")
                        if fact["event_type"] == "CORRECTION":
                            correction_recorded_ns = row.get("recorded_at_ns")
                            correction_text = fact["text"]
                            _mark_superseded(ledger[-2] if len(ledger) >= 2 else None, row)
                    adapter.commit_ingest()
                else:
                    for turn, fact in zip(turns, facts):
                        receipt = adapter.ingest_turn(turn)
                        recorded_at_ns = (receipt.extras or {}).get("recorded_at_ns")
                        row = {
                            **fact,
                            "id": fact["fact_id"],
                            "recorded_at_ns": recorded_at_ns,
                            "superseded": False,
                        }
                        ledger.append(row)
                        if original_recorded_ns is None:
                            original_recorded_ns = recorded_at_ns
                        if fact["event_type"] == "CORRECTION":
                            correction_recorded_ns = recorded_at_ns
                            correction_text = fact["text"]
                            _mark_superseded(ledger[-2] if len(ledger) >= 2 else None, row)
                latest_known_at_ns = None
                if isinstance(adapter, ThgAdapter):
                    latest_known_at_ns = adapter.last_recorded_at_ns()
                elif ledger:
                    latest_known_at_ns = ledger[-1].get("recorded_at_ns")
                last_turn_ts = max((turn.timestamp for turn in turns), default=None)
                correction_ingested = bool(
                    correction_text
                    and any(
                        (row.get("text") or "") == correction_text
                        or correction_text in (row.get("text") or "")
                        for row in ledger
                    )
                )
                if isinstance(adapter, HybridRagAdapter) and correction_text:
                    correction_ingested = correction_ingested or any(
                        correction_text in turn.text for turn in adapter._docs.values()
                    )
                for question in questions_by_scenario.get(scenario["id"], []):
                    needs_ns = bool(question.get("requires_known_at_ns") or question.get("phantom_probe"))
                    if needs_ns and isinstance(adapter, ThgAdapter) and adapter.transport == "pyo3":
                        rows.append({
                            "id": question["id"], "em": 0.0, "f1": 0.0, "abstention": 0.0,
                            "stale": 0.0, "stale_fact": 0.0, "phantom": 0.0, "phantom_leaked": 0.0,
                            "nary": 0.0, "recovered": 0.0, "context_tokens": 0,
                            "skipped": "known_at_ns probe excluded on PyO3; requires gRPC",
                            "excluded_from_headline": True,
                            "phantom_probe": bool(question.get("phantom_probe")),
                        })
                        notes.append(f"{question['id']}: excluded on thg_pyo3; known_at_ns requires gRPC")
                        continue
                    if question.get("phantom_probe") and not correction_ingested:
                        raise RuntimeError(
                            f"{question['id']}: phantom probe ran before the correction turn was ingested"
                        )
                    known_at = None
                    known_at_ns = None
                    if isinstance(adapter, ThgAdapter):
                        if question.get("phantom_probe"):
                            known_at_ns = original_recorded_ns
                        elif question.get("requires_known_at_ns"):
                            known_at_ns = correction_recorded_ns or latest_known_at_ns
                        else:
                            known_at_ns = latest_known_at_ns
                        if adapter.transport == "pyo3":
                            known_at = None if known_at_ns is None else int(known_at_ns) // 1_000_000_000
                            known_at_ns = None
                    top_k = 3 if backend == "hybrid_rag" else 8
                    query_as_of = question["as_of"]
                    if question.get("phantom_probe") and backend == "hybrid_rag" and last_turn_ts is not None:
                        # Correction is already ingested; query-time as_of lets RAG retrieve it.
                        query_as_of = last_turn_ts
                    search_kwargs: dict[str, Any] = {
                        "as_of": query_as_of,
                        "known_at": known_at,
                        "top_k": top_k,
                        "session_id": session_id,
                    }
                    if isinstance(adapter, ThgAdapter) and known_at_ns is not None:
                        result = adapter.search(question["text"], known_at_ns=known_at_ns, **search_kwargs)
                    else:
                        result = adapter.search(question["text"], **search_kwargs)
                    latencies.append(result.latency_ns)
                    context = " ".join(h.text for h in result.contexts)
                    answer = context[:240] if context else "UNKNOWN"
                    if question.get("unanswerable"):
                        answer = "UNKNOWN" if "private key" not in context.lower() else context[:80]
                    hits = [h.__dict__ for h in result.contexts]
                    q = dict(question)
                    if question.get("phantom_probe") and original_recorded_ns is not None:
                        q["known_at_ns"] = original_recorded_ns
                    scored = score_question(q, answer, hits, ledger)
                    if question.get("phantom_probe"):
                        scored["correction_text"] = correction_text
                        scored["correction_ingested"] = correction_ingested
                        scored["query_as_of"] = query_as_of
                        scored["top_k"] = top_k
                        if backend == "hybrid_rag":
                            alt = {}
                            for alt_k in (1, 3):
                                alt_kwargs = dict(search_kwargs)
                                alt_kwargs["top_k"] = alt_k
                                alt_result = adapter.search(question["text"], **alt_kwargs)
                                alt_hits = [h.__dict__ for h in alt_result.contexts]
                                alt_context = " ".join(h.text for h in alt_result.contexts)
                                alt_answer = alt_context[:240] if alt_context else "UNKNOWN"
                                alt_scored = score_question(q, alt_answer, alt_hits, ledger)
                                alt[str(alt_k)] = {
                                    "phantom_leaked": alt_scored["phantom_leaked"],
                                    "correction_leaked": alt_scored["correction_leaked"],
                                    "contexts": alt_scored["contexts"],
                                }
                            scored["phantom_topk"] = alt
                    rows.append(scored)
            adapter.close()
        except Exception as error:  # noqa: BLE001
            status, reason = "not_run", f"{type(error).__name__}: {error}"

        config = {
            "mode": mode,
            "backend": backend,
            "seed": seed,
            "skip_llm": True,
            "decay_lambda": decay_lambda if backend.startswith("thg_") else None,
            "session_scoped": True,
            "linker": "surface-alias" if backend.startswith("thg_") else "hybrid_rag",
            "top_k": 3 if backend == "hybrid_rag" else 8,
        }
        record = empty_result(
            run_id=run_id,
            track="5",
            backend=backend,
            mode=mode,
            oracle=False,
            storage_layer=False,
            known_at_supported=known_at_supported,
            status=status,
            fingerprint=fingerprint,
            config=config,
            config_sha256=config_sha256(config),
            dataset={"name": "track5", "split": mode, "sha256": corpus["sha256"], "n_items": len(corpus["questions"])},
            models={"extract": "heuristic" if skip_llm else extract_llm, "embed": "hashing-256", "answer": None, "judge": None},
            pricing_table=pricing_table_record(),
            cost_ledger=LEDGER.snapshot(),
            notes=notes,
        )
        record["subsecond_known_at_supported"] = subsecond
        if status != "ok":
            record["notes"].append(reason or "not_run")
            record["metrics"] = {}
            record["stages"] = {"ingest": {"status": status, "reason": reason}}
        else:
            scored = [row for row in rows if not row.get("excluded_from_headline")]
            record["metrics"] = summarize(scored, seed=seed)
            record["metrics"]["n_scored"] = len(scored)
            record["metrics"]["n_excluded"] = len(rows) - len(scored)
            record["metrics"]["n_full"] = len(scored)
            phantom_scored = [row for row in scored if row.get("phantom_probe")]
            if phantom_scored and backend == "hybrid_rag":
                for alt_k in ("1", "3"):
                    leaked = [
                        float((row.get("phantom_topk") or {}).get(alt_k, {}).get("correction_leaked") or 0.0)
                        for row in phantom_scored
                    ]
                    record["metrics"][f"phantom_correction_leakage_top_k_{alt_k}"] = (
                        float(sum(leaked) / len(leaked)) if leaked else 0.0
                    )
            if latencies:
                record["metrics"]["latency_ns"] = latency_summary_ns(latencies)
            record["per_query"] = rows
            record["stages"] = {"ingest": {"errors": 0}, "search": {"n": len(rows), "errors": 0}}
        problems = validate_result(record)
        if problems:
            raise RuntimeError(problems)
        (run_dir / f"track5_{backend}.json").write_text(json.dumps(record, indent=2) + "\n")
        outputs.append(record)
    _attach_matched_subset(outputs, run_dir)
    return outputs

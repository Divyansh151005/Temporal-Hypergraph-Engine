"""Tracks 1–4: load public data when present; otherwise record not_run. No fabricated scores."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hypergraph_evaluation.adapters.base import Turn
from hypergraph_evaluation.adapters.full_context import FullContextAdapter
from hypergraph_evaluation.adapters.hybrid_rag import HybridRagAdapter
from hypergraph_evaluation.adapters.subprocess import SubprocessBackend
from hypergraph_evaluation.adapters.thg import ThgAdapter
from hypergraph_evaluation.cache import LEDGER, SpendCapExceeded
from hypergraph_evaluation.harness.live import answer_question, judge_answer, live_llm, score_prediction
from hypergraph_evaluation.harness.run_order import backends_full_context_last
from hypergraph_evaluation.datasets.beam import load_beam
from hypergraph_evaluation.datasets.locomo import load_locomo
from hypergraph_evaluation.datasets.longmemeval import load_longmemeval, session_hash
from hypergraph_evaluation.datasets.mabench import load_mabench
from hypergraph_evaluation.embedder import shared_embedder
from hypergraph_evaluation.extract.pipeline import extract_session, turns_from_session
from hypergraph_evaluation.harness.fingerprint import capture_fingerprint
from hypergraph_evaluation.harness.pricing import pricing_table_record
from hypergraph_evaluation.harness.schema import config_sha256, empty_result, validate_result
from hypergraph_evaluation.metrics_phase3 import (
    abstention_correct,
    bootstrap_ci,
    exact_match,
    substring_exact_match,
    token_f1,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
CACHE = REPO_ROOT / ".cache" / "phase3-datasets"
FIXTURES = REPO_ROOT / "tests" / "python" / "evaluation" / "fixtures" / "phase3"

LOADERS = {
    "1": ("locomo10.json", load_locomo),
    "2": ("longmemeval_s_cleaned.json", load_longmemeval),
    "3": ("beam.json", load_beam),
    "4": ("memoryagentbench.json", load_mabench),
}


def _dataset_path(track: str) -> Path | None:
    name = LOADERS[track][0]
    for root in (CACHE, FIXTURES):
        path = root / name
        if path.exists():
            return path
    return None


def _item_sessions(item: dict[str, Any]) -> list[Any]:
    haystack = item.get("haystack_sessions") or item.get("sessions")
    if haystack:
        return list(haystack)
    turns = item.get("turns") or []
    if turns:
        grouped: dict[str, list[Any]] = {}
        for raw in turns:
            sid = str(raw.get("session_id") or "session") if isinstance(raw, dict) else "session"
            grouped.setdefault(sid, []).append(raw)
        return list(grouped.values())
    context = item.get("context")
    if context:
        if isinstance(context, list):
            return [context]
        return [[{"role": "user", "content": str(context)}]]
    return []


def _adapter(name: str):
    if name.startswith("thg_"):
        transport = {"thg_pyo3": "pyo3", "thg_grpc_uds": "grpc_uds", "thg_grpc_tcp": "grpc_tcp"}.get(name, "pyo3")
        return ThgAdapter(
            transport=transport,
            temporal="valid_only",
            seed_mode="hybrid",
            token_budget=2000,
        )
    if name == "hybrid_rag":
        return HybridRagAdapter()
    if name == "full_context":
        return FullContextAdapter()
    if name in {"graphiti", "cognee", "mem0"}:
        worker = REPO_ROOT / "benchmarks" / "envs" / name / "worker.py"
        python = REPO_ROOT / "benchmarks" / "envs" / name / ".venv" / "bin" / "python"
        return SubprocessBackend(name=name, worker=worker, python=str(python) if python.exists() else None)
    raise RuntimeError(f"backend {name} requires an isolated competitor env")


def run_public_track(
    *,
    track: str,
    mode: str,
    backends: list[str],
    run_dir: Path,
    run_id: str,
    skip_llm: bool,
    extract_llm: str = "",
    answer_llm: str = "",
    judge_llm: str = "",
) -> list[dict[str, Any]]:
    fingerprint = capture_fingerprint()
    path = _dataset_path(track)
    outputs = []
    backends = backends_full_context_last(list(backends))
    if path is None:
        for backend in backends:
            record = empty_result(
                run_id=run_id, track=track, backend=backend, mode=mode,
                fingerprint=fingerprint,
                dataset={"name": LOADERS[track][0], "split": mode, "sha256": "", "n_items": 0},
                pricing_table=pricing_table_record(),
                status="not_run",
                notes=[f"dataset not downloaded; run python/evaluation/datasets/download.py --tracks {track}"],
                config={"mode": mode},
                config_sha256=config_sha256({"mode": mode, "track": track}),
            )
            record["metrics"] = {}
            (run_dir / f"track{track}_{backend}.json").write_text(json.dumps(record, indent=2) + "\n")
            outputs.append(record)
        return outputs

    loader = LOADERS[track][1]
    corpus = loader(path, split=mode)
    items = corpus["items"]
    extract_client = None if skip_llm else live_llm(extract_llm, role="extract")
    answer_client = None if skip_llm else live_llm(answer_llm, role="answer")
    judge_client = None if skip_llm else live_llm(judge_llm, role="judge")
    embedder_name = shared_embedder().name
    fingerprint["embed"] = embedder_name
    isolate_items = track == "2"
    isolate_chats = track == "3"
    reuse_prefix = track in {"1", "3", "4"}
    for backend in backends:
        LEDGER.set_slice(track, backend)
        status = "ok"
        reason = None
        rows = []
        try:
            adapter = _adapter(backend)
            adapter.reset(run_id=run_id, storage_dir=run_dir / "stores" / f"t{track}_{backend}")
            extracted_sessions: set[str] = set()
            current_chat: str | None = None
            for item_index, item in enumerate(items):
                conv = str(item.get("conversation_id") or item.get("chat_id") or item["id"])
                if isolate_items:
                    adapter.reset(
                        run_id=run_id,
                        storage_dir=run_dir / "stores" / f"t{track}_{backend}" / f"item{item_index}",
                    )
                    extracted_sessions = set()
                elif isolate_chats and conv != current_chat:
                    safe_chat = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in conv) or "chat"
                    adapter.reset(
                        run_id=run_id,
                        storage_dir=run_dir / "stores" / f"t{track}_{backend}" / safe_chat,
                    )
                    extracted_sessions = set()
                    current_chat = conv
                if isolate_chats and hasattr(adapter, "set_session_scope"):
                    adapter.set_session_scope(conv)
                pending_turns: list[Turn] = []
                pending_facts: list[dict[str, Any]] = []
                dates = list(item.get("haystack_dates") or [])
                for session_index, session in enumerate(_item_sessions(item)):
                    key = session_hash(session)
                    if key in extracted_sessions:
                        continue
                    extracted_sessions.add(key)
                    session_date = dates[session_index] if session_index < len(dates) else None
                    pending_turns.extend(turns_from_session(
                        session, session_id=str(conv), session_date=str(session_date) if session_date else None
                    ))
                    if isinstance(adapter, ThgAdapter) or skip_llm:
                        pending_facts.extend(extract_session(
                            session,
                            session_id=str(conv),
                            llm=None if skip_llm else extract_client,
                            session_date=str(session_date) if session_date else None,
                        ))
                if pending_turns or pending_facts:
                    if isinstance(adapter, ThgAdapter):
                        for fact in pending_facts:
                            adapter.ingest_fact(
                                event_type=fact["event_type"],
                                participants=fact["participants"],
                                valid_from=fact["valid_from"],
                                valid_to=fact.get("valid_to"),
                                text=fact["text"],
                                fact_id=fact["fact_id"],
                                aliases=fact.get("aliases") or {},
                                session_id=fact.get("session_id"),
                            )
                        adapter.commit_ingest()
                    else:
                        adapter.ingest_batch(pending_turns)
                question = item.get("question") or ""
                top_k = 24 if isinstance(adapter, ThgAdapter) else 8
                try:
                    result = adapter.search(
                        question,
                        top_k=top_k,
                        session_id=conv if isolate_chats else None,
                    )
                except TypeError:
                    result = adapter.search(question, top_k=top_k)
                context = " ".join(h.text for h in result.contexts)
                if skip_llm:
                    pred = context[:240] if context else "UNKNOWN"
                else:
                    pred = answer_question(
                        answer_client,
                        question=question,
                        context=context,
                        full_context=backend == "full_context",
                        reuse_prefix=reuse_prefix and backend == "full_context",
                    )
                gold = str(item.get("gold") or "")
                verdict = None if skip_llm else judge_answer(
                    judge_client, question=question, gold=gold or "UNKNOWN", candidate=pred
                )
                if item.get("unanswerable"):
                    score = abstention_correct(pred, unanswerable=True)
                    rows.append({
                        "id": item["id"], "abstention": score, "category": item.get("category"),
                        "pred": pred, "judge": verdict, "context_tokens": result.tokens,
                    })
                else:
                    scored = score_prediction(pred, gold, metric=item.get("metric"))
                    rows.append({
                        "id": item["id"], **scored, "category": item.get("category"),
                        "pred": pred, "gold": gold, "judge": verdict, "context_tokens": result.tokens,
                    })
            adapter.close()
        except SpendCapExceeded:
            raise
        except Exception as error:  # noqa: BLE001
            status, reason = "not_run", f"{type(error).__name__}: {error}"

        config = {
            "mode": mode, "backend": backend, "skip_llm": skip_llm, "track": track,
            "extract_llm": extract_llm, "answer_llm": answer_llm, "judge_llm": judge_llm,
            "thg_seed_mode": "hybrid" if backend.startswith("thg_") else None,
            "thg_top_k": 24 if backend.startswith("thg_") else None,
            "thg_token_budget": 2000 if backend.startswith("thg_") else None,
        }
        record = empty_result(
            run_id=run_id, track=track, backend=backend, mode=mode,
            oracle=False, storage_layer=False,
            known_at_supported=backend.startswith("thg_"),
            status=status, fingerprint=fingerprint, config=config, config_sha256=config_sha256(config),
            dataset={"name": corpus["name"], "split": mode, "sha256": "", "n_items": corpus["n_items"]},
            models={
                "extract": "heuristic" if skip_llm else extract_llm,
                "embed": embedder_name,
                "answer": None if skip_llm else answer_llm,
                "judge": None if skip_llm else judge_llm,
            },
            pricing_table=pricing_table_record(),
            cost_ledger=LEDGER.result_ledger(),
            notes=["non-oracle public track", "skip-llm heuristic extract" if skip_llm else "live extract/answer/judge"],
        )
        if status != "ok":
            record["notes"].append(reason or "not_run")
            record["metrics"] = {}
        else:
            answered = [r for r in rows if "f1" in r]
            abstain = [r for r in rows if "abstention" in r]
            scored = [r.get("score", r.get("abstention", 0.0)) for r in rows]
            record["metrics"] = {"score": bootstrap_ci(scored, resamples=500, seed=7)}
            if answered:
                record["metrics"]["f1"] = bootstrap_ci([r["f1"] for r in answered], resamples=500, seed=7)
                record["metrics"]["em"] = bootstrap_ci([r["em"] for r in answered], resamples=500, seed=7)
            if abstain:
                record["metrics"]["abstention"] = bootstrap_ci([r["abstention"] for r in abstain], resamples=500, seed=7)
            judged = [1.0 if r.get("judge") == "correct" else 0.0 for r in rows if r.get("judge")]
            if judged:
                record["metrics"]["judge_correct"] = bootstrap_ci(judged, resamples=500, seed=7)
            if track == "1":
                non_adv = [r["f1"] for r in rows if r.get("category") != 5 and "f1" in r]
                record["metrics"]["non_adversarial_f1"] = bootstrap_ci(non_adv, resamples=500, seed=7)
                cat5 = [r["abstention"] for r in rows if r.get("category") == 5 and "abstention" in r]
                if cat5:
                    record["metrics"]["category5_abstention"] = bootstrap_ci(cat5, resamples=500, seed=7)
            record["per_query"] = rows
            stats = adapter.get_stats() if hasattr(adapter, "get_stats") else None
            record["stages"] = {
                "ingest": {
                    "errors": 0,
                    "calls": getattr(stats, "ingest_calls", 0) if stats else 0,
                    "cost_usd": getattr(stats, "ingest_cost_usd", 0.0) if stats else 0.0,
                    "n_units": len(extracted_sessions),
                },
                "search": {"n": len(rows), "errors": 0},
            }
        problems = validate_result(record)
        if problems:
            raise RuntimeError(problems)
        (run_dir / f"track{track}_{backend}.json").write_text(json.dumps(record, indent=2) + "\n")
        outputs.append(record)
    return outputs

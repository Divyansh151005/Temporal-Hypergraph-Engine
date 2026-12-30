#!/usr/bin/env python3
"""Re-answer three Track 5 hybrid_rag smoke queries on the d4a4a90 answer prompt.

The Stage A hybrid_rag Track 5 JSON still has empty contexts for
q-healthcare_policy-3-nary, q-healthcare_policy-3-abs, and
q-incident_timeline-4-abs. This runner re-ingests smoke with the current
HybridRagAdapter pre-fusion session_id/as_of filter, re-searches only those
three queries, and answers/judges with the old d4a4a90 prompt so the current
smoke table stays prompt-consistent.

    python benchmarks/phase3/patch_hybrid_rag_track5.py --retrieve-only
    python benchmarks/phase3/patch_hybrid_rag_track5.py --live --max-spend-usd 0.05
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python" / "evaluation"))

from hypergraph_evaluation.adapters.hybrid_rag import HybridRagAdapter
from hypergraph_evaluation.cache import LEDGER, SpendCapExceeded
from hypergraph_evaluation.extract.pipeline import heuristic_extract
from hypergraph_evaluation.harness.fingerprint import capture_fingerprint
from hypergraph_evaluation.harness.live import live_llm
from hypergraph_evaluation.harness.schema import config_sha256, validate_result
from hypergraph_evaluation.llm import require_live_keys
from hypergraph_evaluation.metrics_phase3 import bootstrap_ci, latency_summary_ns
from hypergraph_evaluation.track5.generate import generate_corpus
from hypergraph_evaluation.track5.score import score_question, summarize
from hypergraph_evaluation.tracks.track5 import _mark_superseded, _turns

PATCH_IDS = (
    "q-healthcare_policy-3-nary",
    "q-healthcare_policy-3-abs",
    "q-incident_timeline-4-abs",
)
D4A4A90_ANSWER_SYSTEM_PROMPT = (
    "Answer using only the provided context. Reply with JSON {\"answer\": ...}. "
    "Extract or synthesize the answer whenever the context contains supporting facts, "
    "including structured relation, participants, or summary lines. "
    "Abstain only when the context genuinely lacks the answer. "
    "When abstaining, prefer a short natural reply such as \"The context does not mention this.\" "
    "A bare UNKNOWN is also acceptable."
)
DEFAULT_SOURCE = REPO_ROOT / "results" / "phase3" / "stage_a_reanswer" / "track5_hybrid_rag.json"
DEFAULT_OUT = REPO_ROOT / "results" / "phase3" / "stage_a_hybrid_patch" / "track5_hybrid_rag.json"
ANSWER_LLM = "openai:gpt-6-luna"
JUDGE_LLM = "xai:grok-4.3"


def _ledger_for_scenario(adapter: HybridRagAdapter, scenario: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    session_id = scenario["id"]
    turns = _turns(scenario)
    facts = heuristic_extract(turns)
    ledger: list[dict[str, Any]] = []
    correction_text = None
    correction_turn = next((turn for turn in turns if (turn.metadata or {}).get("correction")), None)
    correction_ts = int(correction_turn.timestamp) if correction_turn is not None else None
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
        if fact["event_type"] == "CORRECTION":
            correction_text = fact["text"]
            _mark_superseded(
                ledger[-2] if len(ledger) >= 2 else None,
                row,
                superseded_as_of=correction_ts,
            )
    last_turn_ts = max((turn.timestamp for turn in turns), default=None)
    if correction_turn is not None and not correction_text:
        correction_text = correction_turn.text
    return ledger, {
        "session_id": session_id,
        "last_turn_ts": last_turn_ts,
        "correction_text": correction_text,
        "correction_ingested": correction_turn is not None,
    }


def _search_question(adapter: HybridRagAdapter, question: dict[str, Any], meta: dict[str, Any]):
    query_as_of = question["as_of"]
    if question.get("phantom_probe") and meta.get("last_turn_ts") is not None:
        query_as_of = meta["last_turn_ts"]
    result = adapter.search(
        question["text"],
        as_of=query_as_of,
        top_k=3,
        session_id=meta["session_id"],
    )
    return result, query_as_of


def _answer_d4a4a90(llm: Any, *, question: str, context: str) -> tuple[str, dict[str, Any]]:
    messages = [
        {"role": "system", "content": D4A4A90_ANSWER_SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}"},
        {"role": "user", "content": f"Question: {question}"},
    ]
    before_hits = LEDGER.cache_hits
    result, served = llm.complete_json_with_source(
        messages[0]["content"],
        messages[-1]["content"],
        "answer",
        temperature=0.0,
        messages=messages,
    )
    usage = dict(getattr(llm, "_last_usage", {}) or {})
    usage["served"] = served
    usage["cache_hit"] = LEDGER.cache_hits > before_hits
    return str(result.get("answer") or "UNKNOWN"), usage


def _judge(llm: Any, *, question: str, gold: str, candidate: str) -> tuple[str, dict[str, Any]]:
    before_hits = LEDGER.cache_hits
    result, served = llm.complete_json_with_source(
        "Judge the candidate. Reply with JSON only.",
        f"Question: {question}\nGold: {gold}\nCandidate: {candidate}\nReturn a verdict.",
        "judge",
    )
    usage = dict(getattr(llm, "_last_usage", {}) or {})
    usage["served"] = served
    usage["cache_hit"] = LEDGER.cache_hits > before_hits
    return str(result.get("verdict") or "wrong"), usage


def _check_usage(label: str, usage: dict[str, Any], expected_model: str) -> None:
    served = str(usage.get("served_model") or usage.get("served") or "")
    if expected_model not in served and served not in expected_model:
        raise RuntimeError(f"{label} served unexpected model {served!r}")
    if usage.get("cache_hit"):
        return
    reasoning = int(usage.get("reasoning_tokens") or 0)
    if reasoning != 0:
        raise RuntimeError(f"{label} reasoning_tokens={reasoning}, expected 0")


def retrieve_patch_rows() -> dict[str, dict[str, Any]]:
    corpus = generate_corpus("smoke", seed=7)
    questions = {q["id"]: q for q in corpus["questions"]}
    scenarios = {s["id"]: s for s in corpus["scenarios"]}
    needed = {questions[qid]["scenario_id"] for qid in PATCH_IDS}
    adapter = HybridRagAdapter()
    store = REPO_ROOT / "results" / "phase3" / "stage_a_hybrid_patch" / "stores" / "t5_hybrid_rag"
    adapter.reset(run_id="hybrid_rag_track5_patch", storage_dir=store)
    found: dict[str, dict[str, Any]] = {}
    try:
        for scenario in corpus["scenarios"]:
            if scenario["id"] not in needed:
                continue
            adapter.set_session_scope(scenario["id"])
            ledger, meta = _ledger_for_scenario(adapter, scenario)
            for qid in PATCH_IDS:
                question = questions[qid]
                if question["scenario_id"] != scenario["id"]:
                    continue
                result, query_as_of = _search_question(adapter, question, meta)
                hits = [hit.__dict__ for hit in result.contexts]
                context = " ".join(hit.text for hit in result.contexts)
                found[qid] = {
                    "question": question,
                    "ledger": ledger,
                    "hits": hits,
                    "context": context,
                    "query_as_of": query_as_of,
                    "latency_ns": result.latency_ns,
                    "correction_text": meta.get("correction_text"),
                    "correction_ingested": meta.get("correction_ingested"),
                }
    finally:
        adapter.close()
    missing = [qid for qid in PATCH_IDS if qid not in found]
    if missing:
        raise RuntimeError(f"patch search missed {missing}")
    empty = [qid for qid, row in found.items() if not row["hits"] or not str(row["context"]).strip()]
    if empty:
        raise RuntimeError(f"patched contexts still empty: {empty}")
    return found


def _recompute_metrics(record: dict[str, Any], rows: list[dict[str, Any]], seed: int) -> None:
    scored = [row for row in rows if not row.get("excluded_from_headline")]
    metrics = summarize(scored, seed=seed)
    metrics["n_scored"] = len(scored)
    metrics["n_excluded"] = len(rows) - len(scored)
    metrics["n_full"] = len(scored)
    phantom_scored = [row for row in scored if row.get("phantom_probe")]
    if phantom_scored:
        for alt_k in ("1", "3"):
            leaked = [
                float((row.get("phantom_topk") or {}).get(alt_k, {}).get("correction_leaked") or 0.0)
                for row in phantom_scored
            ]
            metrics[f"phantom_correction_leakage_top_k_{alt_k}"] = (
                float(sum(leaked) / len(leaked)) if leaked else 0.0
            )
    latencies = [int(row["latency_ns"]) for row in rows if row.get("latency_ns") is not None]
    if latencies:
        metrics["latency_ns"] = latency_summary_ns(latencies)
    matched_ids = list((record.get("metrics") or {}).get("matched_ids") or [])
    if matched_ids:
        matched_rows = [row for row in scored if row["id"] in set(matched_ids)]
        metrics["f1_matched_15"] = bootstrap_ci([float(r["f1"]) for r in matched_rows], resamples=1000, seed=seed)
        metrics["n_matched_15"] = len(matched_rows)
        metrics["matched_ids"] = matched_ids
    record["metrics"] = metrics
    record["per_query"] = rows


def patch_record(
    source: dict[str, Any],
    retrieved: dict[str, dict[str, Any]],
    *,
    answers: dict[str, dict[str, Any]] | None,
) -> dict[str, Any]:
    record = deepcopy(source)
    original_rows = {row["id"]: row for row in source.get("per_query") or []}
    new_rows = []
    for row in source.get("per_query") or []:
        qid = row["id"]
        if qid not in PATCH_IDS:
            new_rows.append(deepcopy(row))
            continue
        found = retrieved[qid]
        question = found["question"]
        if answers is None:
            answer = str(row.get("answer") or "")
            judge = row.get("judge")
        else:
            answer = answers[qid]["answer"]
            judge = answers[qid]["judge"]
        scored = score_question(question, answer, found["hits"], found["ledger"])
        scored["judge"] = judge
        scored["query_as_of"] = found["query_as_of"]
        scored["top_k"] = 3
        scored["latency_ns"] = found["latency_ns"]
        scored["patched"] = True
        scored["answer_prompt"] = "d4a4a90"
        new_rows.append(scored)
    untouched = [qid for qid in original_rows if qid not in PATCH_IDS]
    patched_untouched = [row["id"] for row in new_rows if row["id"] not in PATCH_IDS]
    if untouched != patched_untouched:
        raise RuntimeError("untouched query order changed")
    for qid in untouched:
        if original_rows[qid] != next(row for row in new_rows if row["id"] == qid):
            raise RuntimeError(f"untouched row mutated: {qid}")
    seed = int((record.get("config") or {}).get("seed") or 7)
    _recompute_metrics(record, new_rows, seed)
    notes = list(record.get("notes") or [])
    notes.append(
        "Patched 3 hybrid_rag Track 5 rows after pre-fusion session_id/as_of filtering; "
        "answers/judges use the d4a4a90 prompt. Other 18 rows unchanged."
    )
    record["notes"] = notes
    fingerprint = capture_fingerprint()
    fingerprint["embed"] = (record.get("fingerprint") or {}).get("embed") or fingerprint.get("embed")
    record["patch_fingerprint"] = fingerprint
    config = dict(record.get("config") or {})
    config["hybrid_rag_pre_fusion_filter"] = True
    config["patched_query_ids"] = list(PATCH_IDS)
    config["answer_prompt"] = "d4a4a90"
    record["config"] = config
    record["config_sha256"] = config_sha256(config)
    problems = validate_result(record)
    if problems:
        raise RuntimeError(problems)
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-spend-usd", type=float, default=0.05)
    parser.add_argument("--retrieve-only", action="store_true")
    parser.add_argument("--live", action="store_true", help="answer and judge the three patched queries")
    parser.add_argument("--answer-llm", default=ANSWER_LLM)
    parser.add_argument("--judge-llm", default=JUDGE_LLM)
    args = parser.parse_args()
    if args.live and args.retrieve_only:
        raise SystemExit("pass only one of --live or --retrieve-only")
    if not args.live:
        args.retrieve_only = True
    os.environ.setdefault("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    source_path = args.source if args.source.is_absolute() else REPO_ROOT / args.source
    out_path = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    source = json.loads(source_path.read_text())
    retrieved = retrieve_patch_rows()
    print("retrieve-only contexts:")
    for qid in PATCH_IDS:
        row = retrieved[qid]
        print(f"  {qid}: hits={len(row['hits'])} chars={len(row['context'])} as_of={row['query_as_of']}")
        print("   ", row["context"][:240].replace("\n", " | "))
    if args.retrieve_only:
        preview = patch_record(source, retrieved, answers=None)
        print(json.dumps({
            "retrieve_only": True,
            "patched_ids": list(PATCH_IDS),
            "empty_contexts": 0,
            "n_scored": preview["metrics"]["n_scored"],
        }, indent=2))
        return 0

    require_live_keys(args.answer_llm, args.judge_llm)
    LEDGER.set_max_spend(args.max_spend_usd)
    answer_client = live_llm(args.answer_llm, role="answer")
    judge_client = live_llm(args.judge_llm, role="judge")
    answers: dict[str, dict[str, Any]] = {}
    try:
        for qid in PATCH_IDS:
            found = retrieved[qid]
            question = found["question"]
            answer, answer_usage = _answer_d4a4a90(
                answer_client, question=question["text"], context=found["context"]
            )
            _check_usage(f"{qid} answer", answer_usage, "gpt-6-luna")
            verdict, judge_usage = _judge(
                judge_client,
                question=question["text"],
                gold=str(question.get("gold") or "UNKNOWN"),
                candidate=answer,
            )
            _check_usage(f"{qid} judge", judge_usage, "grok-4.3")
            answers[qid] = {
                "answer": answer,
                "judge": verdict,
                "answer_usage": answer_usage,
                "judge_usage": judge_usage,
            }
            print(f"{qid}: answer={answer!r} judge={verdict} spend=${LEDGER.live_usd:.4f}")
    except SpendCapExceeded:
        raise
    record = patch_record(source, retrieved, answers=answers)
    record["cost_ledger"] = LEDGER.result_ledger()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2) + "\n")
    sidecar = {
        "patched_ids": list(PATCH_IDS),
        "answer_prompt": "d4a4a90",
        "answer_llm": args.answer_llm,
        "judge_llm": args.judge_llm,
        "max_spend_usd": args.max_spend_usd,
        "live_usd": LEDGER.live_usd,
        "answers": answers,
        "source": str(source_path),
        "out": str(out_path),
    }
    (out_path.parent / "patch_hybrid_rag_track5.json").write_text(json.dumps(sidecar, indent=2) + "\n")
    print(f"wrote {out_path} live_usd={LEDGER.live_usd:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

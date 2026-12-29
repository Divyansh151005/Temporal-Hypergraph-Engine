#!/usr/bin/env python3
"""Offline Phase 3.5 retrieval: rebuild THG from cached extracts. No live LLM calls.

    python benchmarks/phase3/offline_retrieval.py --out results/phase3/phase35_offline
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python" / "evaluation"))

from hypergraph_evaluation.adapters.thg import ThgAdapter
from hypergraph_evaluation.datasets.beam import load_beam
from hypergraph_evaluation.datasets.locomo import load_locomo
from hypergraph_evaluation.datasets.longmemeval import load_longmemeval, session_hash
from hypergraph_evaluation.datasets.mabench import load_mabench
from hypergraph_evaluation.extract.pipeline import extract_session, reset_session_extract_cache
from hypergraph_evaluation.harness.cache_only import cache_only_extract_llm
from hypergraph_evaluation.metrics_phase3 import context_token_count, latency_summary_ns
from hypergraph_evaluation.track5.generate import generate_corpus
from hypergraph_evaluation.track5.score import fact_overlap, score_question
from hypergraph_evaluation.tracks.public import CACHE, FIXTURES, _item_sessions
from hypergraph_evaluation.tracks.track5 import _align_correction_facts, _mark_superseded, _turns

CONFIGS = [
    {"name": "default_k8", "seed_mode": "alias", "top_k": 8, "token_budget": None},
    {"name": "hybrid_k8", "seed_mode": "hybrid", "top_k": 8, "token_budget": None},
    {"name": "hybrid_k16_b1500", "seed_mode": "hybrid", "top_k": 16, "token_budget": 1500},
    {"name": "hybrid_k24_b2000", "seed_mode": "hybrid", "top_k": 24, "token_budget": 2000},
    {"name": "hybrid_k32_b2000", "seed_mode": "hybrid", "top_k": 32, "token_budget": 2000},
]


def _dataset_path(name: str) -> Path:
    for root in (CACHE, FIXTURES):
        path = root / name
        if path.exists():
            return path
    raise FileNotFoundError(name)


def _percentile(values: list[int], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
    return float(ordered[idx])


def _gold_tokens(text: str) -> set[str]:
    return {tok for tok in "".join(ch.lower() if ch.isalnum() else " " for ch in text).split() if len(tok) > 2}


def _coverage(context: str, gold: str) -> float:
    gold_toks = _gold_tokens(gold)
    if not gold_toks:
        return 1.0
    ctx = _gold_tokens(context)
    return len(gold_toks & ctx) / len(gold_toks)


def _ingest_facts(adapter: ThgAdapter, facts: list[dict[str, Any]]) -> None:
    for fact in facts:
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


def _extract_item_facts(
    item: dict[str, Any],
    conv: str,
    llm: Any,
    seen: set[str],
) -> list[dict[str, Any]]:
    facts: list[dict[str, Any]] = []
    dates = list(item.get("haystack_dates") or [])
    session_ids = list(item.get("haystack_session_ids") or [])
    for session_index, session in enumerate(_item_sessions(item)):
        key = session_hash(session)
        if key in seen:
            continue
        seen.add(key)
        session_date = dates[session_index] if session_index < len(dates) else None
        session_id = str(session_ids[session_index]) if session_index < len(session_ids) else str(conv)
        facts.extend(
            extract_session(
                session,
                session_id=session_id,
                llm=llm,
                session_date=str(session_date) if session_date else None,
            )
        )
    return facts


def _locomo_evidence_recall(item: dict[str, Any], context: str) -> float:
    evidence = item.get("evidence") or []
    if not evidence:
        return _coverage(context, str(item.get("gold") or ""))
    turns = {str(turn.get("turn_id")): str(turn.get("text") or "") for turn in item.get("turns") or [] if isinstance(turn, dict)}
    hits = 0
    for dia in evidence:
        text = turns.get(str(dia)) or ""
        if text and (text[:40] in context or fact_overlap(context, text) >= 0.4):
            hits += 1
    return hits / len(evidence)


def _lme_session_recall(item: dict[str, Any], adapter: ThgAdapter, hits: list[Any]) -> float:
    gold = {str(sid) for sid in (item.get("answer_session_ids") or [])}
    if not gold:
        return _coverage(" ".join(h.text for h in hits), str(item.get("gold") or ""))
    ledger = {row["id"]: row for row in adapter.ledger()}
    retrieved = set()
    for hit in hits:
        for source_id in hit.source_ids:
            row = ledger.get(source_id) or {}
            sid = str(row.get("session_id") or "")
            if sid:
                retrieved.add(sid)
    return len(gold & retrieved) / len(gold)


def run_public_track(track: str, llm: Any, store_root: Path) -> dict[str, Any]:
    loaders = {
        "1": ("locomo10.json", load_locomo),
        "2": ("longmemeval_s_cleaned.json", load_longmemeval),
        "3": ("beam.json", load_beam),
        "4": ("memoryagentbench.json", load_mabench),
    }
    name, loader = loaders[track]
    corpus = loader(_dataset_path(name), split="smoke")
    items = corpus["items"]
    isolate_items = track == "2"
    isolate_chats = track == "3"
    out: dict[str, Any] = {"track": track, "n_items": len(items), "configs": {}}
    reset_session_extract_cache()
    prepared: list[tuple[dict[str, Any], str, list[dict[str, Any]]]] = []
    extracted_sessions: set[str] = set()
    current_chat: str | None = None
    n_facts = 0
    for item in items:
        conv = str(item.get("conversation_id") or item.get("chat_id") or item["id"])
        if isolate_items:
            extracted_sessions = set()
        elif isolate_chats and conv != current_chat:
            extracted_sessions = set()
            current_chat = conv
        facts = _extract_item_facts(item, conv, llm, extracted_sessions)
        n_facts += len(facts)
        prepared.append((item, conv, facts))
        print(f"  extracted {track} {item['id']} facts={len(facts)}", flush=True)
    out["n_facts"] = n_facts
    per_config: dict[str, dict[str, Any]] = {
        config["name"]: {"rows": [], "latencies": []} for config in CONFIGS
    }
    adapter = ThgAdapter(transport="pyo3", temporal="valid_only")
    adapter.reset(run_id="phase35", storage_dir=store_root / f"t{track}")
    current_chat = None
    for item_index, (item, conv, facts) in enumerate(prepared):
        if isolate_items:
            adapter.reset(
                run_id="phase35",
                storage_dir=store_root / f"t{track}" / f"item{item_index}",
            )
        elif isolate_chats and conv != current_chat:
            safe_chat = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in conv) or "chat"
            adapter.reset(
                run_id="phase35",
                storage_dir=store_root / f"t{track}" / safe_chat,
            )
            current_chat = conv
        if isolate_chats:
            adapter.set_session_scope(conv)
        if facts:
            _ingest_facts(adapter, facts)
        for config in CONFIGS:
            adapter.seed_mode = config["seed_mode"]
            adapter.token_budget = config["token_budget"]
            result = adapter.search(
                item.get("question") or "",
                top_k=int(config["top_k"]),
                session_id=conv if isolate_chats else None,
            )
            per_config[config["name"]]["latencies"].append(result.latency_ns)
            context = "\n".join(hit.text for hit in result.contexts)
            if track == "1":
                recall = _locomo_evidence_recall(item, context)
                metric = "gold_evidence_recall"
            elif track == "2":
                recall = _lme_session_recall(item, adapter, result.contexts)
                metric = "gold_evidence_recall"
            else:
                recall = 1.0 if _coverage(context, str(item.get("gold") or "")) >= 0.5 else 0.0
                metric = "gold_answer_coverage"
            per_config[config["name"]]["rows"].append({
                "id": item["id"],
                "recall": recall,
                "metric": metric,
                "context_tokens": context_token_count([hit.text for hit in result.contexts]),
                "n_hits": len(result.contexts),
                "context": context[:500],
            })
        print(f"  searched {track} {item['id']}", flush=True)
    adapter.close()
    for config in CONFIGS:
        rows = per_config[config["name"]]["rows"]
        latencies = per_config[config["name"]]["latencies"]
        recalls = [float(row["recall"]) for row in rows]
        tokens = [int(row["context_tokens"]) for row in rows]
        out["configs"][config["name"]] = {
            "metric": rows[0]["metric"] if rows else "",
            "recall_at_k": float(sum(recalls) / len(recalls)) if recalls else 0.0,
            "mean_context_tokens": float(sum(tokens) / len(tokens)) if tokens else 0.0,
            "latency_p50_ns": _percentile(latencies, 0.50),
            "latency_p99_ns": _percentile(latencies, 0.99),
            "latency": latency_summary_ns(latencies) if latencies else {},
            "rows": rows,
        }
    return out


def run_track5(llm: Any, store_root: Path) -> dict[str, Any]:
    corpus = generate_corpus("smoke", seed=7)
    questions_by_scenario: dict[str, list[dict[str, Any]]] = {}
    for question in corpus["questions"]:
        questions_by_scenario.setdefault(question["scenario_id"], []).append(question)
    extracted = []
    reset_session_extract_cache()
    for scenario in corpus["scenarios"]:
        turns = _turns(scenario)
        session = [
            {
                "role": t.role,
                "content": t.text,
                "session_id": t.session_id,
                "turn_id": t.turn_id,
                "speaker": t.speaker,
                "timestamp": t.timestamp,
            }
            for t in turns
        ]
        facts = _align_correction_facts(
            extract_session(session, session_id=scenario["id"], llm=llm),
            turns,
        )
        extracted.append((scenario, turns, facts))
    out: dict[str, Any] = {"track": "5", "n_scenarios": len(extracted), "configs": {}}
    per_config: dict[str, dict[str, Any]] = {
        config["name"]: {"rows": [], "latencies": []} for config in CONFIGS
    }
    adapter = ThgAdapter(transport="grpc_tcp", temporal="bitemporal")
    for scenario, turns, facts in extracted:
        session_id = scenario["id"]
        adapter.reset(run_id="phase35", storage_dir=store_root / "t5" / session_id)
        adapter.set_session_scope(session_id)
        ledger: list[dict[str, Any]] = []
        previous_edge = None
        previous_fact = None
        original_recorded_ns = None
        correction_turn = next((turn for turn in turns if (turn.metadata or {}).get("correction")), None)
        correction_ts = int(correction_turn.timestamp) if correction_turn is not None else None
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
                _mark_superseded(ledger[-2] if len(ledger) >= 2 else None, row, superseded_as_of=correction_ts)
        adapter.commit_ingest()
        latest = adapter.last_recorded_at_ns()
        for config in CONFIGS:
            adapter.seed_mode = config["seed_mode"]
            adapter.token_budget = config["token_budget"]
            for question in questions_by_scenario.get(session_id, []):
                known_at_ns = original_recorded_ns if question.get("phantom_probe") else latest
                result = adapter.search(
                    question["text"],
                    as_of=question["as_of"],
                    top_k=int(config["top_k"]),
                    known_at_ns=known_at_ns,
                    session_id=session_id,
                )
                per_config[config["name"]]["latencies"].append(result.latency_ns)
                hits = [hit.__dict__ for hit in result.contexts]
                scored = score_question(question, "", hits, ledger)
                context = "\n".join(hit.text for hit in result.contexts)
                gold = str(question.get("gold") or "")
                gold_text_hit = bool(gold) and (
                    gold[:40] in context or fact_overlap(context, gold) >= 0.5
                )
                if question.get("unanswerable"):
                    recovered = 1.0
                elif question.get("type") == "nary":
                    recovered = float(scored.get("nary") or 0.0)
                    gold_text_hit = recovered >= 1.0
                else:
                    recovered = 1.0 if gold_text_hit else 0.0
                present_anywhere = (not gold) or any(
                    gold[:40] in (row.get("text") or "")
                    or fact_overlap(row.get("text") or "", gold) >= 0.5
                    or fact_overlap(gold, row.get("text") or "") >= 0.5
                    for row in ledger
                )
                miss_reason = None
                if recovered < 1.0:
                    if not present_anywhere:
                        miss_reason = "absent_from_graph"
                    elif not context:
                        miss_reason = "absent_from_top_k"
                    elif gold and gold[:40] not in context:
                        miss_reason = "mangled_rendering_or_paraphrase"
                    else:
                        miss_reason = "buried_or_unmatched"
                per_config[config["name"]]["rows"].append({
                    **scored,
                    "gold_text_overlap": recovered,
                    "miss_reason": miss_reason,
                    "context_tokens": context_token_count([hit.text for hit in result.contexts]),
                    "context": context[:500],
                })
        print(f"  searched 5 {session_id} facts={len(facts)}", flush=True)
    adapter.close()
    for config in CONFIGS:
        rows = per_config[config["name"]]["rows"]
        latencies = per_config[config["name"]]["latencies"]
        recalls = [float(row.get("gold_text_overlap") or 0.0) for row in rows]
        tokens = [int(row.get("context_tokens") or 0) for row in rows]
        stale = [float(row.get("stale_fact") or 0.0) for row in rows]
        phantom_rows = [row for row in rows if row.get("phantom_probe")]
        out["configs"][config["name"]] = {
            "metric": "gold_text_overlap",
            "recall_at_k": float(sum(recalls) / len(recalls)) if recalls else 0.0,
            "mean_context_tokens": float(sum(tokens) / len(tokens)) if tokens else 0.0,
            "latency_p50_ns": _percentile(latencies, 0.50),
            "latency_p99_ns": _percentile(latencies, 0.99),
            "stale_fact_rate": float(sum(stale) / len(stale)) if stale else 0.0,
            "phantom_correction_overlap_rate": (
                float(sum(float(r.get("correction_overlap_leaked") or 0.0) for r in phantom_rows) / len(phantom_rows))
                if phantom_rows else 0.0
            ),
            "phantom_turn_leakage_rate": (
                float(sum(float(r.get("phantom_leaked") or 0.0) for r in phantom_rows) / len(phantom_rows))
                if phantom_rows else 0.0
            ),
            "miss_reasons": {
                reason: sum(1 for row in rows if row.get("miss_reason") == reason)
                for reason in ("absent_from_graph", "absent_from_top_k", "mangled_rendering_or_paraphrase", "buried_or_unmatched")
            },
            "rows": rows,
        }
    return out


def render_table(results: list[dict[str, Any]]) -> str:
    lines = [
        "| Track | Config | Metric | Recall@k | Mean context tokens (o200k) | p50 ms | p99 ms | Track 5 stale | Track 5 phantom |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for result in results:
        track = result["track"]
        for name, cfg in result["configs"].items():
            stale = cfg.get("stale_fact_rate")
            phantom = cfg.get("phantom_correction_overlap_rate")
            lines.append(
                f"| {track} | {name} | {cfg.get('metric')} | {cfg['recall_at_k']:.3f} | "
                f"{cfg['mean_context_tokens']:.1f} | {cfg['latency_p50_ns']/1e6:.3f} | {cfg['latency_p99_ns']/1e6:.3f} | "
                f"{'—' if stale is None else f'{stale:.3f}'} | {'—' if phantom is None else f'{phantom:.3f}'} |"
            )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "phase3" / "phase35_offline")
    parser.add_argument("--tracks", default="1,2,3,4,5")
    args = parser.parse_args()
    os.environ.setdefault("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    args.out.mkdir(parents=True, exist_ok=True)
    llm = cache_only_extract_llm()
    results = []
    for track in [part.strip() for part in args.tracks.split(",") if part.strip()]:
        print(f"offline track {track}", flush=True)
        if track == "5":
            result = run_track5(llm, args.out / "stores")
        else:
            result = run_public_track(track, llm, args.out / "stores")
        (args.out / f"track{track}.json").write_text(json.dumps(result, indent=2) + "\n")
        results.append(result)
    wanted = [part.strip() for part in args.tracks.split(",") if part.strip()]
    for track in ("1", "2", "3", "4", "5"):
        path = args.out / f"track{track}.json"
        if track not in wanted and path.exists():
            results.append(json.loads(path.read_text()))
    results.sort(key=lambda row: str(row.get("track")))
    table = render_table(results)
    (args.out / "TABLE.md").write_text(table)
    print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

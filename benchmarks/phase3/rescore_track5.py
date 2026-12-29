#!/usr/bin/env python3
"""Re-score saved Track 5 JSONs with exact-prefix and paraphrase leakage metrics.

No live LLM calls. Default inputs are Stage B canary competitor runs plus
Stage A reanswer THG / hybrid_rag / full_context runs.

    python benchmarks/phase3/rescore_track5.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python" / "evaluation"))

from hypergraph_evaluation.track5.generate import generate_corpus
from hypergraph_evaluation.track5.score import score_question, summarize

BACKENDS = ("thg_grpc_tcp", "mem0", "cognee", "graphiti", "hybrid_rag", "full_context")
DEFAULT_SOURCES = (
    REPO_ROOT / "results" / "phase3" / "stage_b_canary",
    REPO_ROOT / "results" / "phase3" / "stage_a_reanswer",
)


def _point(metric: Any) -> str:
    if metric is None:
        return "—"
    if isinstance(metric, dict):
        if metric.get("unscored"):
            return "unscored"
        if "point" in metric:
            return f"{float(metric['point']):.3f}"
    try:
        return f"{float(metric):.3f}"
    except (TypeError, ValueError):
        return "—"


def _ledger_for(scenario: dict[str, Any]) -> list[dict[str, Any]]:
    ledger = []
    for fact in scenario.get("gold_facts") or []:
        row = dict(fact)
        row["fact_id"] = row.get("fact_id") or row.get("id")
        ledger.append(row)
    correction = next((row for row in ledger if row.get("supersedes")), None)
    correction_turn = next(
        (turn for turn in scenario.get("turns") or [] if (turn.get("metadata") or {}).get("correction")),
        None,
    )
    correction_ts = int(correction_turn["timestamp"]) if correction_turn is not None else None
    if correction is not None:
        correction["event_type"] = "CORRECTION"
        if correction_ts is not None:
            correction["timestamp"] = correction_ts
        for row in ledger:
            if row.get("id") == correction.get("supersedes"):
                row["superseded"] = True
                row["superseded_as_of"] = correction_ts if correction_ts is not None else correction.get("valid_from")
    return ledger


def _load_backend(sources: list[Path], backend: str) -> dict[str, Any] | None:
    for folder in sources:
        path = folder / f"track5_{backend}.json"
        if path.exists():
            return json.loads(path.read_text())
    return None


def rescore_record(record: dict[str, Any], corpus: dict[str, Any]) -> dict[str, Any]:
    questions = {q["id"]: q for q in corpus["questions"]}
    scenarios = {s["id"]: s for s in corpus["scenarios"]}
    rows = []
    for saved in record.get("per_query") or []:
        qid = saved.get("id")
        if saved.get("excluded_from_headline"):
            continue
        question = dict(questions.get(qid) or {})
        if not question:
            continue
        if saved.get("known_at_ns") is not None:
            question["known_at_ns"] = saved["known_at_ns"]
        scenario = scenarios[question["scenario_id"]]
        ledger = _ledger_for(scenario)
        hits = list(saved.get("contexts") or [])
        scored = score_question(question, str(saved.get("answer") or ""), hits, ledger, judge_leakage_check=False)
        scored["judge"] = saved.get("judge")
        rows.append(scored)
    summary = summarize(rows, seed=int((record.get("config") or {}).get("seed") or 7))
    saved_metrics = record.get("metrics") or {}
    judged = [1.0 if row.get("judge") == "correct" else 0.0 for row in rows if row.get("judge")]
    judge = (sum(judged) / len(judged)) if judged else None
    return {
        "backend": record.get("backend"),
        "known_at_supported": bool(record.get("known_at_supported")),
        "exact_prefix_leakage": (summary.get("exact_prefix_correction_leakage") or summary.get("phantom_correction_leakage_rate")),
        "paraphrase_correction_leakage_rate": summary.get("paraphrase_correction_leakage_rate"),
        "stale_fact_rate": saved_metrics.get("stale_fact_rate") or summary.get("stale_fact_rate"),
        "f1": saved_metrics.get("f1") or summary.get("f1"),
        "judge": judge,
        "n": len(rows),
        "summary": summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="*", type=Path, default=list(DEFAULT_SOURCES))
    args = parser.parse_args()
    corpus = generate_corpus("smoke", seed=7)
    print(
        "backend | known_at_supported | exact_prefix_leakage | "
        "paraphrase_correction_leakage_rate | stale_fact_rate | F1 | Judge"
    )
    mem0_hallucination = False
    for backend in BACKENDS:
        record = _load_backend(list(args.sources), backend)
        if record is None:
            print(f"{backend} | missing | — | — | — | — | —")
            continue
        scored = rescore_record(record, corpus)
        print(
            f"{backend} | {scored['known_at_supported']} | {_point(scored['exact_prefix_leakage'])} | "
            f"{_point(scored['paraphrase_correction_leakage_rate'])} | {_point(scored['stale_fact_rate'])} | "
            f"{_point(scored['f1'])} | {_point(scored['judge'])}"
        )
        if backend == "mem0":
            for row in record.get("per_query") or []:
                for hit in row.get("contexts") or []:
                    if "December 29, 2026" in str(hit.get("text") or ""):
                        mem0_hallucination = True
    print(
        "note: full_context and hybrid_rag can show 0.000 phantom correction leakage with a high "
        "stale_fact_rate. full_context phantom as_of excludes the later correction turn; hybrid_rag "
        "phantom as_of is the last turn, but top_k=3 can miss the correction. stale_fact_rate is "
        "over all 21 queries, so later as-of queries can still retrieve the superseded original turn."
    )
    print(
        "note: phantom_correction_overlap_rate is entity/topic overlap at the 0.5 token threshold, "
        "not a known_at timestamp leak. Offline Track 5 TABLE phantom=0.800 was that overlap rate."
    )
    if mem0_hallucination:
        print(
            'note: Mem0 retrieved "December 29, 2026" on Track 5; this is an observed hallucination, '
            "not a competitor prompt patch."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

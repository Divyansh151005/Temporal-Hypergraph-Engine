"""Track 5 scoring: bitemporal EM, stale leakage, phantom belief, N-ary preservation."""

from __future__ import annotations

from typing import Any

from hypergraph_evaluation.metrics_phase3 import (
    abstention_correct,
    bootstrap_ci,
    context_token_count,
    exact_match,
    nary_preserved,
    phantom_belief,
    phantom_leaked,
    stale_leakage,
    token_f1,
)


def _ledger_index(ledger: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for fact in ledger:
        for key in (fact.get("id"), fact.get("fact_id")):
            if key is not None:
                index[str(key)] = fact
    return index


def _hit_fact(hit: dict[str, Any], index: dict[str, dict[str, Any]], ledger: list[dict[str, Any]]) -> dict[str, Any] | None:
    for source_id in hit.get("source_ids") or []:
        fact = index.get(str(source_id))
        if fact is not None:
            return fact
    text = hit.get("text") or ""
    for fact in ledger:
        snippet = (fact.get("text") or "")[:40]
        if snippet and snippet in text:
            return fact
    return None


def stale_fact_returned(question: dict[str, Any], hits: list[dict[str, Any]], ledger: list[dict[str, Any]]) -> float:
    """1.0 when a returned fact was already superseded at the query as-of time."""
    as_of = question.get("as_of")
    index = _ledger_index(ledger)
    for hit in hits:
        fact = _hit_fact(hit, index, ledger)
        if not fact or not fact.get("superseded"):
            continue
        superseded_as_of = fact.get("superseded_as_of")
        if as_of is None or superseded_as_of is None or int(as_of) >= int(superseded_as_of):
            return 1.0
    return 0.0


def score_question(question: dict[str, Any], answer: str, hits: list[dict[str, Any]], ledger: list[dict[str, Any]]) -> dict[str, Any]:
    texts = [h.get("text", "") for h in hits]
    context = "\n".join(texts)
    mentioned = []
    for fact in ledger:
        if fact.get("text") and fact["text"][:40] in context:
            mentioned.append(fact.get("fact_id") or fact.get("id"))
    gold_ids = question.get("gold_ids") or []
    as_of = question.get("as_of")
    stale_ids = []
    for fact in ledger:
        if not fact.get("superseded"):
            continue
        superseded_as_of = fact.get("superseded_as_of")
        if as_of is None or superseded_as_of is None or int(as_of) >= int(superseded_as_of):
            stale_ids.append(fact.get("fact_id"))
    recorded = [h.get("recorded_at_ns") for h in hits]
    known_at_ns = question.get("known_at_ns")
    units = [h.get("participants") or h.get("text", "").split() for h in hits]
    correction_texts = [f.get("text") or "" for f in ledger if f.get("event_type") == "CORRECTION" or f.get("supersedes")]
    correction_leaked = any(
        corr and corr[:40] in context for corr in correction_texts
    ) if question.get("phantom_probe") else False
    row = {
        "id": question["id"],
        "query": question.get("text"),
        "gold": question.get("gold"),
        "as_of": question.get("as_of"),
        "known_at_ns": known_at_ns,
        "answer": answer,
        "contexts": [
            {
                "text": h.get("text"),
                "source_ids": h.get("source_ids"),
                "recorded_at_ns": h.get("recorded_at_ns"),
                "valid_from": h.get("valid_from"),
            }
            for h in hits
        ],
        "context_tokens": context_token_count(texts),
        "em": exact_match(answer, question["gold"]) if not question.get("unanswerable") else abstention_correct(answer, unanswerable=True),
        "f1": token_f1(answer, question["gold"]),
        "abstention": abstention_correct(answer, unanswerable=bool(question.get("unanswerable"))),
        "stale": stale_leakage(mentioned, stale_ids),
        "stale_fact": stale_fact_returned(question, hits, ledger),
        "phantom": phantom_belief(recorded, known_at_ns) if question.get("phantom_probe") else 0.0,
        "phantom_leaked": phantom_leaked(recorded, known_at_ns) if question.get("phantom_probe") else 0.0,
        "correction_leaked": 1.0 if correction_leaked else 0.0,
        "nary": nary_preserved(units, question.get("participants") or []) if question.get("type") == "nary" else 1.0,
        "recovered": 1.0 if set(gold_ids) & set(mentioned) or not gold_ids else 0.0,
        "phantom_probe": bool(question.get("phantom_probe")),
    }
    return row


def summarize(rows: list[dict[str, Any]], *, seed: int = 7) -> dict[str, Any]:
    keys = ("em", "f1", "abstention", "stale", "phantom", "nary", "recovered")
    summary = {key: bootstrap_ci([float(r[key]) for r in rows], resamples=1000, seed=seed) for key in keys}
    phantom_rows = [r for r in rows if r.get("phantom_probe")]
    summary["stale_fact_rate"] = bootstrap_ci(
        [float(r.get("stale_fact") or 0.0) for r in rows], resamples=1000, seed=seed
    )
    token_values = [float(r.get("context_tokens") or 0.0) for r in rows]
    summary["mean_context_tokens"] = float(sum(token_values) / len(token_values)) if token_values else 0.0
    summary["context_tokens"] = bootstrap_ci(token_values, resamples=1000, seed=seed)
    if phantom_rows:
        turn_leak = bootstrap_ci(
            [float(r.get("phantom_leaked") or 0.0) for r in phantom_rows], resamples=1000, seed=seed
        )
        corr_leak = bootstrap_ci(
            [float(r.get("correction_leaked") or 0.0) for r in phantom_rows], resamples=1000, seed=seed
        )
        summary["phantom_turn_leakage_rate"] = turn_leak
        summary["phantom_correction_leakage_rate"] = corr_leak
        summary["phantom_leakage_rate"] = turn_leak
        summary["phantom_f1"] = bootstrap_ci([float(r["f1"]) for r in phantom_rows], resamples=1000, seed=seed)
        summary["n_phantom"] = len(phantom_rows)
    return summary

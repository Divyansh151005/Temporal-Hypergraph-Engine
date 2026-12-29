"""Track 5 scoring: bitemporal EM, stale leakage, phantom belief, N-ary preservation."""

from __future__ import annotations

import re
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


_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {
    "the", "and", "for", "that", "with", "from", "this", "was", "were", "are",
    "recorded", "involving", "note", "earlier", "updated", "record", "filed",
}
OVERLAP_THRESHOLD = 0.5
_PARAPHRASE_MARKERS = re.compile(
    r"\b(retract(?:ed|ion|s)?|amend(?:ed|ment|s)?|correction|updated record|superseded)\b",
    re.IGNORECASE,
)


def _tokens(text: str) -> set[str]:
    return {tok for tok in _TOKEN.findall((text or "").lower()) if len(tok) > 2 and tok not in _STOP}


def fact_overlap(hit_text: str, fact_text: str) -> float:
    """Fraction of fact tokens present in the hit. LLM-free paraphrase diagnostic."""
    gold = _tokens(fact_text)
    if not gold:
        return 0.0
    return len(_tokens(hit_text) & gold) / len(gold)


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


def _overlap_fact(hit: dict[str, Any], ledger: list[dict[str, Any]]) -> dict[str, Any] | None:
    text = hit.get("text") or ""
    best: dict[str, Any] | None = None
    best_score = 0.0
    for fact in ledger:
        score = fact_overlap(text, fact.get("text") or "")
        if score > best_score:
            best = fact
            best_score = score
    if best is None or best_score < OVERLAP_THRESHOLD:
        return None
    return best


def _mentioned_ids(context: str, ledger: list[dict[str, Any]], *, overlap: bool) -> list[str]:
    mentioned: list[str] = []
    for fact in ledger:
        text = fact.get("text") or ""
        matched = bool(text) and text[:40] in context
        if overlap and not matched:
            matched = fact_overlap(context, text) >= OVERLAP_THRESHOLD
        if matched:
            mentioned.append(str(fact.get("fact_id") or fact.get("id")))
    return mentioned


def stale_fact_returned(question: dict[str, Any], hits: list[dict[str, Any]], ledger: list[dict[str, Any]]) -> float:
    """1.0 when a returned fact was already superseded at the query as-of time."""
    as_of = question.get("as_of")
    index = _ledger_index(ledger)
    for hit in hits:
        fact = _hit_fact(hit, index, ledger) or _overlap_fact(hit, ledger)
        if not fact or not fact.get("superseded"):
            continue
        superseded_as_of = fact.get("superseded_as_of")
        if as_of is None or superseded_as_of is None or int(as_of) >= int(superseded_as_of):
            return 1.0
    return 0.0


def _correction_ts(ledger: list[dict[str, Any]]) -> int | None:
    stamps: list[int] = []
    for fact in ledger:
        if fact.get("superseded_as_of") is not None:
            stamps.append(int(fact["superseded_as_of"]))
        elif fact.get("event_type") == "CORRECTION" or fact.get("supersedes"):
            for key in ("timestamp", "valid_from"):
                if fact.get(key) is not None:
                    stamps.append(int(fact[key]))
                    break
    return min(stamps) if stamps else None


def _scenario_targets(question: dict[str, Any], ledger: list[dict[str, Any]]) -> list[str]:
    targets: list[str] = []
    for value in question.get("participants") or []:
        if value:
            targets.append(str(value))
    gold_ids = {str(x) for x in (question.get("gold_ids") or [])}
    for fact in ledger:
        fid = str(fact.get("fact_id") or fact.get("id") or "")
        if gold_ids and fid not in gold_ids and str(fact.get("id")) not in gold_ids:
            continue
        for part in fact.get("participants") or []:
            targets.append(str(part))
        if fact.get("event_type") and fact.get("event_type") != "CORRECTION":
            targets.append(str(fact["event_type"]))
        text = fact.get("text") or ""
        if " at " in text and " recorded " in text:
            targets.append(text.split(" at ", 1)[1].split(" recorded ", 1)[0])
    if question.get("gold"):
        gold = str(question["gold"])
        if " at " in gold and " recorded " in gold:
            targets.append(gold.split(" at ", 1)[1].split(" recorded ", 1)[0])
        for token in ("APPOINTED", "APPROVED_TRANSFER", "AMENDED_CLAUSE", "UPDATED_PROTOCOL", "DECLARED_INCIDENT"):
            if token.lower() in gold.lower() or token in gold:
                targets.append(token)
    seen: set[str] = set()
    out: list[str] = []
    for item in targets:
        key = item.strip().lower()
        if key and key not in seen:
            seen.add(key)
            out.append(item.strip())
    return out


def paraphrase_correction_leaked(
    question: dict[str, Any],
    hits: list[dict[str, Any]],
    ledger: list[dict[str, Any]],
) -> bool:
    """Flag correction paraphrases that the 40-char prefix matcher misses."""
    if not question.get("phantom_probe"):
        return False
    correction_ts = _correction_ts(ledger)
    # Phantom probes are scored on scenario as_of. Wall-clock known_at_ns is ingest time, not scenario time.
    scenario_clock = question.get("as_of")
    if scenario_clock is None:
        known_at = question.get("known_at")
        if known_at is not None and int(known_at) < 10_000_000_000:
            scenario_clock = known_at
    if correction_ts is not None and scenario_clock is not None and int(scenario_clock) >= int(correction_ts):
        return False
    context = "\n".join(str(h.get("text") or "") for h in hits)
    if not _PARAPHRASE_MARKERS.search(context):
        return False
    lowered = context.lower()
    targets = _scenario_targets(question, ledger)
    if not targets:
        return True
    return any(target.lower() in lowered for target in targets)


def score_question(
    question: dict[str, Any],
    answer: str,
    hits: list[dict[str, Any]],
    ledger: list[dict[str, Any]],
    *,
    judge_leakage_check: bool = False,
) -> dict[str, Any]:
    texts = [h.get("text", "") for h in hits]
    context = "\n".join(texts)
    mentioned = _mentioned_ids(context, ledger, overlap=False)
    mentioned_overlap = _mentioned_ids(context, ledger, overlap=True)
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
    timestamps_present = (not hits) or any(t is not None for t in recorded)
    known_at_ns = question.get("known_at_ns")
    units = [h.get("participants") or h.get("text", "").split() for h in hits]
    correction_texts = [f.get("text") or "" for f in ledger if f.get("event_type") == "CORRECTION" or f.get("supersedes")]
    correction_leaked = any(
        corr and corr[:40] in context for corr in correction_texts
    ) if question.get("phantom_probe") else False
    correction_overlap_leaked = any(
        corr and (corr[:40] in context or fact_overlap(context, corr) >= OVERLAP_THRESHOLD)
        for corr in correction_texts
    ) if question.get("phantom_probe") else False
    paraphrase_leaked = paraphrase_correction_leaked(question, hits, ledger)
    index = _ledger_index(ledger)
    matcher_bound = any(_hit_fact(hit, index, ledger) is not None for hit in hits)
    overlap_bound = any(_overlap_fact(hit, ledger) is not None for hit in hits)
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
        "exact_prefix_stale": stale_leakage(mentioned, stale_ids),
        "stale_overlap": stale_leakage(mentioned_overlap, stale_ids),
        "stale_fact": stale_fact_returned(question, hits, ledger),
        "phantom": phantom_belief(recorded, known_at_ns) if question.get("phantom_probe") else 0.0,
        "phantom_leaked": phantom_leaked(recorded, known_at_ns) if question.get("phantom_probe") else 0.0,
        "phantom_timestamps_present": timestamps_present if question.get("phantom_probe") else True,
        "correction_leaked": 1.0 if correction_leaked else 0.0,
        "exact_prefix_correction_leakage": 1.0 if correction_leaked else 0.0,
        "correction_overlap_leaked": 1.0 if correction_overlap_leaked else 0.0,
        "paraphrase_correction_leakage": 1.0 if paraphrase_leaked else 0.0,
        "judge_leakage_check": bool(judge_leakage_check),
        "matcher_bound": 1.0 if matcher_bound else 0.0,
        "overlap_bound": 1.0 if overlap_bound else 0.0,
        "nary": nary_preserved(units, question.get("participants") or []) if question.get("type") == "nary" else 1.0,
        "recovered": 1.0 if set(gold_ids) & set(mentioned) or not gold_ids else 0.0,
        "recovered_overlap": 1.0 if set(gold_ids) & set(mentioned_overlap) or not gold_ids else 0.0,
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
    summary["exact_prefix_stale"] = bootstrap_ci(
        [float(r.get("exact_prefix_stale") or r.get("stale") or 0.0) for r in rows], resamples=1000, seed=seed
    )
    token_values = [float(r.get("context_tokens") or 0.0) for r in rows]
    summary["mean_context_tokens"] = float(sum(token_values) / len(token_values)) if token_values else 0.0
    summary["context_tokens"] = bootstrap_ci(token_values, resamples=1000, seed=seed)
    summary["stale_overlap_rate"] = bootstrap_ci(
        [float(r.get("stale_overlap") or 0.0) for r in rows], resamples=1000, seed=seed
    )
    summary["overlap_bound_rate"] = bootstrap_ci(
        [float(r.get("overlap_bound") or 0.0) for r in rows], resamples=1000, seed=seed
    )
    summary["matcher_bound_rate"] = bootstrap_ci(
        [float(r.get("matcher_bound") or 0.0) for r in rows], resamples=1000, seed=seed
    )
    if phantom_rows:
        timestamps_present = all(bool(r.get("phantom_timestamps_present", True)) for r in phantom_rows)
        corr_leak = bootstrap_ci(
            [float(r.get("correction_leaked") or 0.0) for r in phantom_rows], resamples=1000, seed=seed
        )
        corr_overlap = bootstrap_ci(
            [float(r.get("correction_overlap_leaked") or 0.0) for r in phantom_rows], resamples=1000, seed=seed
        )
        summary["phantom_correction_leakage_rate"] = corr_leak
        summary["exact_prefix_correction_leakage"] = corr_leak
        summary["phantom_correction_overlap_rate"] = corr_overlap
        summary["paraphrase_correction_leakage_rate"] = bootstrap_ci(
            [float(r.get("paraphrase_correction_leakage") or 0.0) for r in phantom_rows],
            resamples=1000,
            seed=seed,
        )
        summary["phantom_f1"] = bootstrap_ci([float(r["f1"]) for r in phantom_rows], resamples=1000, seed=seed)
        summary["n_phantom"] = len(phantom_rows)
        if timestamps_present:
            turn_leak = bootstrap_ci(
                [float(r.get("phantom_leaked") or 0.0) for r in phantom_rows], resamples=1000, seed=seed
            )
            summary["phantom_turn_leakage_rate"] = turn_leak
            summary["phantom_leakage_rate"] = turn_leak
        else:
            unscored = {
                "unscored": True,
                "reason": "hits lack recorded_at_ns; 40-char matcher cannot score paraphrased competitor memories",
                "n": len(phantom_rows),
            }
            summary["phantom_turn_leakage_rate"] = unscored
            summary["phantom_leakage_rate"] = unscored
            summary["phantom_timestamps_unscored"] = True
    return summary

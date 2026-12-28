"""LongMemEval-S split caps, stratified dev sampling, and session-hash dedup."""

from __future__ import annotations

import json
from pathlib import Path

from hypergraph_evaluation.datasets.longmemeval import (
    load_longmemeval,
    session_dedup_stats,
    stratified_sample,
)
from hypergraph_evaluation.harness.estimator import collect_track_corpus, estimate
from hypergraph_evaluation.harness.pricing import cost_usd, load_pricing

import pytest

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "phase3" / "longmemeval_s_cleaned.json"
CACHE = Path(__file__).resolve().parents[3] / ".cache" / "phase3-datasets" / "longmemeval_s_cleaned.json"


def test_fixture_split_caps_do_not_exceed_available_items():
    smoke = load_longmemeval(FIXTURE, split="smoke")
    dev = load_longmemeval(FIXTURE, split="dev")
    full = load_longmemeval(FIXTURE, split="full")
    assert smoke["n_items"] == 2
    assert dev["n_items"] == 2
    assert full["n_items"] == 2


def test_stratified_sample_is_proportional_and_deterministic():
    items = []
    counts = {
        "single-session-user": 70,
        "single-session-assistant": 56,
        "single-session-preference": 30,
        "multi-session": 133,
        "temporal-reasoning": 133,
        "knowledge-update": 78,
    }
    for qtype, n in counts.items():
        for i in range(n):
            items.append({"id": f"{qtype}-{i}", "question_type": qtype})
    first = stratified_sample(items, 100, seed=7)
    second = stratified_sample(items, 100, seed=7)
    assert [row["id"] for row in first] == [row["id"] for row in second]
    assert len(first) == 100
    sampled = {}
    for row in first:
        sampled[row["question_type"]] = sampled.get(row["question_type"], 0) + 1
    assert sampled["single-session-user"] == 14
    assert sampled["single-session-preference"] == 6
    assert sum(sampled.values()) == 100
    assert sampled["multi-session"] in {26, 27}
    assert sampled["temporal-reasoning"] in {26, 27}


def test_session_dedup_counts_repeated_role_content(tmp_path: Path):
    path = tmp_path / "lme.json"
    session = [{"role": "user", "content": "Ada works at Globex."}]
    path.write_text(json.dumps([
        {"question_id": "a", "question_type": "knowledge-update", "haystack_sessions": [session]},
        {"question_id": "b", "question_type": "knowledge-update", "haystack_sessions": [session]},
    ]))
    stats = session_dedup_stats(path)
    assert stats["total_sessions"] == 2
    assert stats["unique_sessions"] == 1
    assert stats["saved_tokens"] > 0


def test_cached_lme_dev_split_is_100_when_downloaded():
    if not CACHE.exists():
        return
    loaded = load_longmemeval(CACHE, split="dev")
    assert loaded["n_items"] == 100
    types = {item["question_type"] for item in loaded["items"]}
    assert types <= {
        "single-session-user",
        "single-session-assistant",
        "single-session-preference",
        "multi-session",
        "temporal-reasoning",
        "knowledge-update",
    }


def test_luna_cost_applies_long_context_and_batch():
    pricing = load_pricing()
    short = cost_usd(pricing, "openai:gpt-6-luna", 1000, 100)
    long = cost_usd(pricing, "openai:gpt-6-luna", 272001, 100)
    batch = cost_usd(pricing, "openai:gpt-6-luna", 1000, 100, batch=True)
    assert short == pytest.approx((1000 * 0.10 + 100 * 0.50) / 1_000_000)
    assert long == pytest.approx((272001 * 0.20 + 100 * 0.75) / 1_000_000)
    assert batch == pytest.approx(short * 0.5)


def test_estimate_uses_luna_and_does_not_bill_judge():
    payload = estimate(
        tracks=["5"],
        backends=["thg_pyo3"],
        mode="smoke",
        model="openai:gpt-6-luna",
    )
    row = payload["rows"][0]
    assert payload["model"] == "openai:gpt-6-luna"
    assert row["judge_calls"] > 0
    assert row["judge_billed_usd"] == 0.0
    assert row["usd_batch_estimate"] == round(row["usd_estimate"] * 0.5, 4) or row["usd_batch_estimate"] <= row["usd_estimate"]
    corpus = collect_track_corpus("5", "smoke")
    assert corpus["n_questions"] == row["answer_calls"]

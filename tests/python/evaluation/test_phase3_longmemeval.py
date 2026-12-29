"""LongMemEval-S split caps, stratified dev sampling, and session-hash dedup."""

from __future__ import annotations

import json
from pathlib import Path

from hypergraph_evaluation.datasets.longmemeval import (
    load_longmemeval,
    session_dedup_stats,
    session_payload,
    stratified_sample,
)
from hypergraph_evaluation.extract.pipeline import extract_session, reset_session_extract_cache
from hypergraph_evaluation.harness.estimator import collect_track_corpus, estimate, extract_units_from_items
from hypergraph_evaluation.harness.pricing import cost_usd, load_pricing
from hypergraph_evaluation.llm import _extract_input_hash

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


def test_luna_cache_write_tokens_are_billed_once():
    pricing = load_pricing()
    ordinary = cost_usd(pricing, "openai:gpt-6-luna", 1000, 0)
    written = cost_usd(pricing, "openai:gpt-6-luna", 1000, 0, cache_write_tokens=1000)
    cached = cost_usd(pricing, "openai:gpt-6-luna", 1000, 0, cached_prompt_tokens=1000)
    mixed = cost_usd(
        pricing, "openai:gpt-6-luna", 1000, 0, cached_prompt_tokens=400, cache_write_tokens=600
    )
    ttl = cost_usd(
        pricing,
        "openai:gpt-6-luna",
        1000,
        0,
        cache_write_tokens=1000,
        ttl_30m_tokens=1000,
        ttl_12h_tokens=0,
    )
    assert written == pytest.approx(ordinary * 1.25)
    assert cached < ordinary
    assert mixed == pytest.approx(
        cost_usd(pricing, "openai:gpt-6-luna", 400, 0, cached_prompt_tokens=400)
        + cost_usd(pricing, "openai:gpt-6-luna", 600, 0, cache_write_tokens=600)
    )
    assert ttl == pytest.approx(written)


def test_luna_cost_applies_long_context_and_batch():
    pricing = load_pricing()
    short = cost_usd(pricing, "openai:gpt-6-luna", 1000, 100)
    long = cost_usd(pricing, "openai:gpt-6-luna", 272001, 100)
    batch = cost_usd(pricing, "openai:gpt-6-luna", 1000, 100, batch=True)
    assert short == pytest.approx((1000 * 0.10 + 100 * 0.50) / 1_000_000)
    assert long == pytest.approx((272001 * 0.20 + 100 * 0.75) / 1_000_000)
    assert batch == pytest.approx(short * 0.5)


def test_grok_43_cost_applies_inclusive_200k_and_batch():
    pricing = load_pricing()
    short = cost_usd(pricing, "xai:grok-4.3", 1000, 100)
    at_threshold = cost_usd(pricing, "xai:grok-4.3", 200000, 100)
    batch = cost_usd(pricing, "xai:grok-4.3", 1000, 100, batch=True)
    cached = cost_usd(pricing, "xai:grok-4.3", 1000, 100, cached_prompt_tokens=1000)
    assert short == pytest.approx((1000 * 1.25 + 100 * 2.50) / 1_000_000)
    assert at_threshold == pytest.approx((200000 * 2.50 + 100 * 5.00) / 1_000_000)
    assert batch == pytest.approx(short * 0.8)
    assert cached == pytest.approx((1000 * 0.20 + 100 * 2.50) / 1_000_000)


def test_haiku_cost_applies_100k_threshold_and_batch():
    pricing = load_pricing()
    short = cost_usd(pricing, "anthropic:claude-haiku-5-5", 1000, 100)
    long = cost_usd(pricing, "anthropic:claude-haiku-5-5", 100001, 100)
    batch = cost_usd(pricing, "anthropic:claude-haiku-5-5", 1000, 100, batch=True)
    assert short == pytest.approx((1000 * 0.10 + 100 * 0.50) / 1_000_000)
    assert long == pytest.approx((100001 * 0.50 + 100 * 2.50) / 1_000_000)
    assert batch == pytest.approx(short * 0.5)


def test_estimate_uses_luna_and_bills_haiku_judge():
    payload = estimate(
        tracks=["5"],
        backends=["thg_pyo3"],
        mode="smoke",
        model="openai:gpt-6-luna",
        judge_model="anthropic:claude-haiku-5-5",
    )
    row = payload["rows"][0]
    assert payload["model"] == "openai:gpt-6-luna"
    assert payload["judge_model"] == "anthropic:claude-haiku-5-5"
    assert row["judge_calls"] > 0
    expected_judge = (
        row["judge_calls"] * (400 * 0.10 + 16 * 0.50) / 1_000_000
    )
    assert row["judge_billed_usd"] == pytest.approx(expected_judge)
    assert row["usd_batch_estimate"] == round(row["usd_estimate"] * 0.5, 4) or row["usd_batch_estimate"] <= row["usd_estimate"]
    corpus = collect_track_corpus("5", "smoke")
    assert corpus["n_questions"] == row["answer_calls"]
    assert "breakdown" in payload
    extract_usd = sum(item["extract_usd"] for item in payload["rows"] if item["backend"].startswith("thg_"))
    assert payload["breakdown"]["5"]["extract"]["usd"] == pytest.approx(extract_usd, abs=1e-4)
    assert any(item["backend"] == "thg_grpc_tcp" for item in payload["rows"])


def test_extract_cost_on_one_million_luna_tokens():
    units = [250_000, 250_000, 250_000, 250_000]
    payload = estimate(
        tracks=["5"],
        backends=["thg_pyo3", "hybrid_rag"],
        mode="smoke",
        model="openai:gpt-6-luna",
        judge_model="anthropic:claude-haiku-5-5",
        texts=["synthetic"],
        extract_unit_tokens=units,
        n_questions=2,
    )
    extractor = next(row for row in payload["rows"] if row["backend"] == "thg_pyo3")
    answerer = next(row for row in payload["rows"] if row["backend"] == "hybrid_rag")
    extract_usd = (1_000_000 * 0.10 + 350_000 * 0.50) / 1_000_000
    answer_usd = 2 * (800 * 0.10 + 64 * 0.50) / 1_000_000
    judge_usd = 2 * (400 * 0.10 + 16 * 0.50) / 1_000_000
    assert extract_usd == pytest.approx(0.275)
    assert extractor["extract_usd"] == pytest.approx(0.275)
    assert extractor["extract_input_tokens_estimate"] == 1_000_000
    assert extractor["extract_output_tokens_estimate"] == 350_000
    assert extractor["extract_gt_272k"] == 0
    assert extractor["answer_input_tokens_estimate"] == 1600
    assert extractor["judge_input_tokens_estimate"] == 800
    assert extractor["usd_estimate"] == pytest.approx(extract_usd + answer_usd + judge_usd, abs=5e-5)
    assert answerer["extract_calls"] == 0
    assert answerer["usd_estimate"] == pytest.approx(answer_usd + judge_usd, abs=5e-5)


def test_extract_cost_scales_with_unique_corpus_not_questions():
    shared = "alpha " * 200
    one_conv = [
        {"id": "q1", "conversation_id": "c1", "turns": [{"text": shared}]},
        {"id": "q2", "conversation_id": "c1", "turns": [{"text": shared}]},
    ]
    two_conv = one_conv + [
        {"id": "q3", "conversation_id": "c2", "turns": [{"text": shared}]},
        {"id": "q4", "conversation_id": "c2", "turns": [{"text": shared}]},
    ]
    units_one = extract_units_from_items("1", one_conv)
    units_more_q = extract_units_from_items("1", one_conv + [
        {"id": "q5", "conversation_id": "c1", "turns": [{"text": shared}]},
    ])
    units_two = extract_units_from_items("1", two_conv)
    assert len(units_one) == 1
    assert units_more_q == units_one
    assert sum(units_two) == pytest.approx(sum(units_one) * 2, abs=2)

    def extract_usd(units: list[int]) -> float:
        payload = estimate(
            tracks=["1"],
            backends=["thg_pyo3"],
            mode="smoke",
            model="openai:gpt-6-luna",
            texts=["x"],
            extract_unit_tokens=units,
            n_questions=0,
        )
        return payload["rows"][0]["extract_usd"]

    assert extract_usd(units_more_q) == pytest.approx(extract_usd(units_one))
    assert extract_usd(units_two) == pytest.approx(extract_usd(units_one) * 2, rel=1e-3)


def test_extract_chunks_never_exceed_16k_and_keep_overlap():
    from hypergraph_evaluation.adapters.base import Turn
    from hypergraph_evaluation.extract.pipeline import MAX_EXTRACT_TOKENS, chunk_token_counts, chunk_turns, token_count_text

    text = ("session boundary token " * 4000).strip()
    turns = [Turn("s", f"t{i}", "user", "", text, i, {}) for i in range(3)]
    chunks = chunk_turns(turns)
    assert len(chunks) > 1
    for chunk in chunks:
        assert sum(token_count_text(t.text) for t in chunk) <= MAX_EXTRACT_TOKENS
    counts = chunk_token_counts(40_000)
    assert all(n <= MAX_EXTRACT_TOKENS for n in counts)
    assert sum(counts) > 40_000  # overlap re-bills a small prefix


def test_session_extract_cache_reuses_role_content_hash():
    reset_session_extract_cache()
    session = [{"role": "user", "content": "Ada works at Globex."}]
    first = extract_session(session, session_id="s1")
    second = extract_session(session, session_id="s2")
    assert first == second
    assert _extract_input_hash(session_payload(session)) == _extract_input_hash(
        json.dumps(session, ensure_ascii=False)
    )

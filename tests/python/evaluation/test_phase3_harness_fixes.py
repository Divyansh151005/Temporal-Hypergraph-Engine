"""Stage A harness/metric fixes: flatten, tokenizer, ledger slices, stale, abstention."""

from pathlib import Path

import tiktoken

from hypergraph_evaluation.adapters.base import Turn
from hypergraph_evaluation.adapters.full_context import FullContextAdapter
from hypergraph_evaluation.cache import CostLedger
from hypergraph_evaluation.harness.estimator import _flatten_text
from hypergraph_evaluation.llm import ANSWER_SYSTEM_PROMPT, full_context_answer_messages, retrieved_answer_messages
from hypergraph_evaluation.metrics_phase3 import abstention_correct, is_abstention
from hypergraph_evaluation.track5.generate import generate_corpus
from hypergraph_evaluation.track5.score import score_question
from hypergraph_evaluation.tracks.track5 import _mark_superseded


def test_flatten_text_dedupes_identical_text_and_content():
    same = {"text": "hello beam", "content": "hello beam"}
    assert _flatten_text(same) == ["hello beam"]
    distinct = {"text": "hello", "content": "world"}
    assert _flatten_text(distinct) == ["hello", "world"]


def test_full_context_reports_o200k_tokens(tmp_path: Path):
    adapter = FullContextAdapter()
    adapter.reset(run_id="t", storage_dir=tmp_path)
    text = "Ada Lovelace joined Acme in 2020."
    turn = Turn("s", "t1", "user", "Ada", text, 1)
    receipt = adapter.ingest_turn(turn)
    expected = len(tiktoken.get_encoding("o200k_base").encode(text, disallowed_special=()))
    assert receipt.tokens == expected
    assert adapter.get_stats().ingest_tokens == expected
    result = adapter.search("Ada", top_k=5)
    assert result.tokens == expected


def test_cost_ledger_records_per_slice_and_cache_hit_equiv():
    ledger = CostLedger()
    ledger.set_slice("3", "full_context")
    ledger.record_live(
        "answer",
        prompt_tokens=11,
        completion_tokens=3,
        cost_usd=0.002,
        cached_tokens=4,
        cache_write_tokens=1,
        reasoning_tokens=0,
    )
    ledger.record_hit("answer", equiv_usd=0.002)
    snap = ledger.result_ledger()
    slice_row = snap["by_slice"]["3|full_context|answer"]
    assert slice_row["live_calls"] == 1
    assert slice_row["cache_hits"] == 1
    assert slice_row["live_prompt_tokens"] == 11
    assert slice_row["cached_tokens"] == 4
    assert slice_row["cache_write_tokens"] == 1
    assert slice_row["live_usd"] == 0.002
    assert slice_row["cache_hit_equiv_usd"] == 0.002
    current = snap["current_slice"]
    assert current["track"] == "3" and current["backend"] == "full_context"
    assert current["cache_hit_equiv_usd"] == 0.002
    ledger.set_slice("", "")
    ledger.record_hit("answer", equiv_usd=0.5)
    assert "3|full_context|answer" in ledger.snapshot()["by_slice"]


def test_phantom_original_fact_is_not_stale_before_correction():
    ledger = [
        {
            "id": "0",
            "fact_id": "f0",
            "text": "Ines Cho at Vesper LLP recorded AMENDED_CLAUSE involving Ines Cho, Vesper LLP, Clause 12, Master Agreement.",
            "superseded": True,
            "superseded_as_of": 200,
            "event_type": "TURN",
        }
    ]
    phantom_q = {
        "id": "phantom",
        "gold": ledger[0]["text"],
        "gold_ids": ["f0"],
        "type": "phantom",
        "phantom_probe": True,
        "as_of": 100,
        "known_at_ns": 10,
        "text": "What was recorded about Vesper LLP as of the original belief time?",
    }
    row = score_question(
        phantom_q,
        ledger[0]["text"],
        [{"text": ledger[0]["text"], "source_ids": ["0"], "recorded_at_ns": 10}],
        ledger,
    )
    assert row["stale"] == 0.0
    assert row["stale_fact"] == 0.0


def test_mark_superseded_uses_correction_turn_timestamp():
    previous = {"fact_id": "f0", "valid_from": 1}
    correction = {"fact_id": "f1", "valid_from": 1, "recorded_at_ns": 99}
    _mark_superseded(previous, correction, superseded_as_of=200)
    assert previous["superseded"] is True
    assert previous["superseded_as_of"] == 200


def test_legal_phantom_generator_as_of_is_original_turn():
    corpus = generate_corpus("smoke", seed=7)
    question = next(q for q in corpus["questions"] if q["id"] == "q-legal_amendments-2-phantom")
    scenario = next(s for s in corpus["scenarios"] if s["id"] == "legal_amendments-2")
    original = scenario["turns"][0]["timestamp"]
    correction = next(t["timestamp"] for t in scenario["turns"] if (t.get("metadata") or {}).get("correction"))
    assert question["as_of"] == original == 1_700_020_000
    assert correction == 1_700_106_400
    assert question["as_of"] < correction


def test_natural_abstention_phrases_score():
    assert is_abstention("UNKNOWN")
    assert abstention_correct("The context does not mention this.", unanswerable=True) == 1.0
    assert abstention_correct("There is no information about that.", unanswerable=True) == 1.0
    assert abstention_correct("That fact is not mentioned.", unanswerable=True) == 1.0
    assert abstention_correct("This cannot be answered from the context.", unanswerable=True) == 1.0
    assert abstention_correct("The context does not specify which agency.", unanswerable=True) == 1.0
    assert abstention_correct("The context doesn't say why.", unanswerable=True) == 1.0
    assert abstention_correct("The context doesn\u2019t specify the summer plans.", unanswerable=True) == 1.0
    assert abstention_correct("The context doesn\u2019t say why Melanie chose it.", unanswerable=True) == 1.0
    assert abstention_correct("The fact is not specified.", unanswerable=True) == 1.0
    assert abstention_correct("The context does not state this.", unanswerable=True) == 1.0
    assert abstention_correct("The context doesn't indicate this.", unanswerable=True) == 1.0
    assert abstention_correct("Ada Lovelace", unanswerable=True) == 0.0
    assert abstention_correct("The agency supports LGBTQ+ people with adoption.", unanswerable=True) == 0.0
    assert abstention_correct("Denmark, Iceland, and Norway", unanswerable=True) == 0.0


def test_shared_answer_prompt_extracts_when_supported():
    retrieved = retrieved_answer_messages("relation WORKS_AT participants Ada Acme", "Where does Ada work?")
    full = full_context_answer_messages("corpus", "Where does Ada work?")
    assert retrieved[0]["content"] == ANSWER_SYSTEM_PROMPT == full[0]["content"]
    assert "UNKNOWN if the context does not support" not in ANSWER_SYSTEM_PROMPT
    assert "supporting fact" in ANSWER_SYSTEM_PROMPT
    assert "The context does not mention this." not in ANSWER_SYSTEM_PROMPT
    assert "zero supporting evidence" in ANSWER_SYSTEM_PROMPT
    assert "UNKNOWN" in ANSWER_SYSTEM_PROMPT

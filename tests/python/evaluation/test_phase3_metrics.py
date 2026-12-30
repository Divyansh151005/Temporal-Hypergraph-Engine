"""Phase 3 metric formulas, bootstrap CIs, fingerprint fail-closed, estimator."""

import json
from pathlib import Path

import pytest

from hypergraph_evaluation.harness.estimator import estimate, require_estimate_for_full
from hypergraph_evaluation.harness.fingerprint import FingerprintError, capture_fingerprint
from hypergraph_evaluation.harness.schema import SCHEMA_VERSION, empty_result, validate_result
from hypergraph_evaluation.metrics_phase3 import (
    abstention_correct,
    bootstrap_ci,
    exact_match,
    latency_summary_ns,
    nary_preserved,
    context_token_count,
    phantom_belief,
    phantom_leaked,
    precision_recall_f1,
    recall_at_k,
    stale_leakage,
    substring_exact_match,
    token_f1,
)


def test_token_f1_and_em():
    assert exact_match("Ada Lovelace", "ada lovelace") == 1.0
    assert exact_match("Ada", "Grace") == 0.0
    assert token_f1("the ceo of acme", "ceo of acme") == pytest.approx(0.857, abs=0.01)
    assert substring_exact_match("the answer is Paris", "Paris") == 1.0


def test_abstention_and_recall():
    assert abstention_correct("UNKNOWN", unanswerable=True) == 1.0
    assert abstention_correct("The context does not mention this.", unanswerable=True) == 1.0
    assert abstention_correct("Ada", unanswerable=True) == 0.0
    assert abstention_correct("The context does not specify which agency.", unanswerable=True) == 1.0
    assert abstention_correct("The context doesn't say why Melanie chose it.", unanswerable=True) == 1.0
    assert abstention_correct("The context doesn\u2019t specify Melanie's plans.", unanswerable=True) == 1.0
    assert abstention_correct("The original belief time is not specified.", unanswerable=True) == 1.0
    assert abstention_correct("The context does not state the private key.", unanswerable=True) == 1.0
    assert abstention_correct("The context doesn't indicate a date.", unanswerable=True) == 1.0
    assert abstention_correct("Ada Lovelace", unanswerable=True) == 0.0
    assert abstention_correct("The agency supports LGBTQ+ people with adoption.", unanswerable=True) == 0.0
    assert abstention_correct("Denmark, Iceland, and Norway", unanswerable=True) == 0.0
    assert recall_at_k(["a", "b", "c"], ["b", "z"], 2) == 0.5
    scores = precision_recall_f1(["f1", "f2"], ["f2", "f3"])
    assert scores["precision"] == 0.5 and scores["recall"] == 0.5


def test_stale_phantom_nary():
    assert stale_leakage(["live", "old"], ["old"]) == 0.5
    assert phantom_belief([10, 30], 20) == 0.5
    assert phantom_leaked([10, 30], 20) == 1.0
    assert phantom_leaked([10], 20) == 0.0
    assert context_token_count(["hello world"]) >= 1
    assert nary_preserved([["a", "b", "c"]], ["a", "b", "c"]) == 1.0
    assert nary_preserved([["a", "b"], ["b", "c"]], ["a", "b", "c"]) == 0.0


def test_latency_percentiles_include_p90_and_max():
    summary = latency_summary_ns(list(range(1, 101)))
    assert summary["p50_ns"] <= summary["p90_ns"] <= summary["p99_ns"] <= summary["max_ns"]
    assert summary["count"] == 100


def test_bootstrap_ci_is_deterministic():
    values = [0.0, 1.0, 1.0, 0.0, 1.0]
    a = bootstrap_ci(values, resamples=500, seed=7)
    b = bootstrap_ci(values, resamples=500, seed=7)
    assert a == b
    assert a["low"] <= a["point"] <= a["high"]
    assert a["n"] == 5


def test_fingerprint_fail_closed_on_empty_sha(monkeypatch):
    monkeypatch.setattr("hypergraph_evaluation.harness.fingerprint.git_sha", lambda: "")
    with pytest.raises(FingerprintError, match="git_sha"):
        capture_fingerprint()


def test_fingerprint_records_sha():
    fp = capture_fingerprint()
    assert fp["git_sha"]
    assert "python" in fp


def test_result_schema_requires_known_at_and_sha():
    record = empty_result(
        run_id="r",
        track="6",
        backend="thg_pyo3",
        fingerprint={"git_sha": "abc"},
        dataset={"name": "synthetic", "split": "smoke", "sha256": "00", "n_items": 1},
        pricing_table={
            "source_url": "https://example.invalid",
            "retrieved_at": "2026-12-27",
            "currency": "USD",
            "verify_before_paid_run": True,
        },
    )
    assert record["schema_version"] == SCHEMA_VERSION
    assert validate_result(record) == []
    record["fingerprint"] = {"git_sha": ""}
    assert any("git_sha" in p for p in validate_result(record))


def test_estimate_only_does_not_need_network():
    payload = estimate(tracks=["6"], backends=["thg_pyo3"], mode="smoke", model="openai:gpt-4o-mini", skip_llm=True)
    assert payload["kind"] == "phase3_estimate"
    assert payload["rows"][0]["usd_estimate"] == 0.0
    assert payload["pricing"]["verify_before_paid_run"] is True


def test_full_mode_refuses_without_estimate(tmp_path: Path):
    missing = tmp_path / "estimate.json"
    with pytest.raises(SystemExit, match="estimate"):
        require_estimate_for_full("full", missing, accept=False)
    require_estimate_for_full("smoke", missing, accept=False)
    missing.write_text(json.dumps({"ok": True}))
    require_estimate_for_full("full", missing, accept=False)

"""Phase 3 report generator notes."""

import importlib.util
from pathlib import Path

REPORT = Path(__file__).resolve().parents[3] / "benchmarks" / "phase3" / "report.py"


def _load_report():
    spec = importlib.util.spec_from_file_location("phase3_report", REPORT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_track2_full_context_note_explains_luna_limit():
    report = _load_report()
    records = [{
        "track": "2",
        "backend": "full_context",
        "status": "not_run",
        "oracle": False,
        "storage_layer": False,
        "known_at_supported": False,
        "notes": [
            "non-oracle public track",
            "live extract/answer/judge",
            "BadRequestError: Input tokens exceed the configured limit of 922000 tokens. Your messages resulted in 1007798 tokens.",
        ],
        "metrics": {},
    }]
    text = report.render(records, Path("results/phase3/smoke"))
    assert "1,007,798 > 922,000 Luna max input tokens" in text
    assert "922,000" in text
    assert "1,007,798" in text
    assert "context_length_exceeded" in text
    assert "LongMemEval" in text


def test_track5_notes_explain_retrieval_zeros_and_overlap():
    report = _load_report()
    records = [{
        "track": "5",
        "backend": "full_context",
        "status": "ok",
        "oracle": False,
        "storage_layer": False,
        "known_at_supported": False,
        "metrics": {
            "n_scored": 21,
            "f1": {"point": 0.5, "low": 0.4, "high": 0.6, "n": 21},
            "stale_fact_rate": {"point": 0.762, "low": 0.5, "high": 0.9, "n": 21},
            "phantom_turn_leakage_rate": {"point": 0.0, "low": 0.0, "high": 0.0, "n": 5},
            "phantom_correction_leakage_rate": {"point": 0.0, "low": 0.0, "high": 0.0, "n": 5},
            "n_phantom": 5,
            "mean_context_tokens": 329.0,
        },
        "per_query": [],
    }]
    text = report.render(records, Path("results/phase3/smoke"))
    assert "retrieval artifacts, not bitemporal isolation" in text
    assert "paraphrase_correction_leakage_rate" in text
    assert "0.762" in text
    assert "0.619" in text
    assert "0.5 token threshold" in text
    assert "lexical/token overlap" in text
    assert "not timestamp leakage" in text
    assert "December 29, 2026" in text
    assert "phantom_correction_overlap_rate" in text
    assert "d4a4a90" in text
    header = [line for line in text.splitlines() if line.startswith("| Backend | n scored |")][0]
    assert "paraphrase_correction_leakage_rate" in header
    assert "exact_prefix_leakage" in header
    assert "Judge" in header
    assert "phantom_correction_overlap_rate" not in header

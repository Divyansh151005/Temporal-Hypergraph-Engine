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
    assert "0.5 token threshold" in text
    assert "lexical/token overlap" in text
    assert "not timestamp leakage" in text
    assert "December 29, 2026" in text
    assert "phantom_correction_overlap_rate" in text
    assert "d4a4a90" in text
    assert "prefix-only matching missed empty `source_ids`" in text
    assert "o200k_base" in text
    assert "mean ctx words" in text
    assert "1,917" in text
    header = [line for line in text.splitlines() if line.startswith("| Backend | n scored |")][0]
    assert "paraphrase_correction_leakage_rate" in header
    assert "exact_prefix_leakage" in header
    assert "Judge" in header
    assert "o200k_base" in header
    assert "phantom_correction_overlap_rate" not in header
    tracks = [line for line in text.splitlines() if line.startswith("| Track | Backend | F1 |")]
    assert tracks
    assert "mean ctx" in tracks[0]
    assert "unit" in tracks[0]
    assert "Ingest vs extract `call×`" in text
    assert "440/19 = 23.2×" in text
    assert "419/19 = 22.1×" in text
    assert "426/29 = 14.7×" in text
    assert "388/29 = 13.4×" in text
    assert "Total-call footnote" in text
    assert "460/39 = 11.8×" in text
    assert "439/39 = 11.3×" in text
    assert "446/49 = 9.1×" in text
    assert "408/49 = 8.3×" in text
    assert "load_beam` does not mark them `unanswerable`" in text
    assert "December 30, 2026" in text
    assert "1 Chat 1 memory and 2 Chat 2 memories" in text


def test_report_rows_sort_by_track_then_backend_order():
    report = _load_report()
    records = [
        {"track": "5", "backend": "hybrid_rag", "status": "ok", "metrics": {"f1": {"point": 0.3, "low": 0.2, "high": 0.4, "n": 21}}},
        {"track": "1", "backend": "mem0", "status": "ok", "metrics": {"f1": {"point": 0.2, "low": 0.1, "high": 0.3, "n": 16}}},
        {"track": "1", "backend": "thg_pyo3", "status": "ok", "metrics": {"f1": {"point": 0.1, "low": 0.0, "high": 0.2, "n": 16}}},
        {"track": "6", "backend": "falkor", "status": "ok", "metrics": {"f1": {"point": 0.18, "low": 0.17, "high": 0.20, "n": 40}}},
        {"track": "5", "backend": "thg_pyo3", "status": "ok", "metrics": {"f1": {"point": 0.26, "low": 0.13, "high": 0.39, "n": 15}}},
        {"track": "1", "backend": "cognee", "status": "ok", "metrics": {"f1": {"point": 0.21, "low": 0.06, "high": 0.38, "n": 16}}},
    ]
    ordered = [(rec["track"], rec["backend"]) for rec in report.sort_records(records)]
    assert ordered == [
        ("1", "thg_pyo3"),
        ("1", "cognee"),
        ("1", "mem0"),
        ("5", "thg_pyo3"),
        ("5", "hybrid_rag"),
        ("6", "falkor"),
    ]
    text = report.render(records, Path("results/phase3/smoke"))
    headline = [line for line in text.splitlines() if line.startswith("| ") and not line.startswith("| Track |") and not line.startswith("| Backend |") and not line.startswith("|---")]
    rows = [line.split("|")[1].strip() + ":" + line.split("|")[2].strip() for line in headline[:6]]
    assert rows == ["1:thg_pyo3", "1:cognee", "1:mem0", "5:thg_pyo3", "5:hybrid_rag", "6:falkor"]

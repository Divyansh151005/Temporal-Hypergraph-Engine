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

"""Local dry-run of Track 0 capability gating against SOURCE_REF builds."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "kaggle_extreme_tests"))

from capability import dry_run, probe_source_ref  # noqa: E402


def test_v201_capability_dry_run_parses_without_phase2_apis():
    payload = dry_run(ROOT, "v2.0.1")
    caps = payload["capability"]
    assert caps["git_sha"]
    assert caps["memory_bulk"] is False
    assert caps["compact"] is False
    assert caps["begin_bulk"] is False
    assert caps["bulk_kill"] is False
    assert payload["plan"]["scale_bulk_status"] == "not_supported_on_ref"
    assert payload["plan"]["soak_compaction"] == "not_supported_on_ref"
    assert "--bulk-kill" not in payload["plan"]["chaos_cmd"]
    assert "--kv-compact-kill" not in payload["plan"]["chaos_cmd"]


def test_current_sha_capability_sees_phase2_apis():
    caps = probe_source_ref(ROOT, "01ee739")
    assert caps["git_sha"].startswith("01ee739")
    # Engine Phase 2 APIs landed before 01ee739; Track 0 job scripts in the
    # working tree are still uncommitted, so archived 01ee739 may lack bulk bench modes.
    assert caps["compact"] is True
    assert caps["begin_bulk"] is True
    working = (ROOT / "benchmarks" / "scale_stress.rs").read_text()
    assert "memory-bulk" in working

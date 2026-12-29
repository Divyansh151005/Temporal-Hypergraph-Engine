"""Colab Track 0 section of the Phase 3 report."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / "benchmarks" / "phase3" / "report.py"


def _load_report():
    spec = importlib.util.spec_from_file_location("phase3_report", REPORT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_colab_track0_section_reads_measured_artifacts():
    report = _load_report()
    text = "\n".join(report.render_colab_track0(ROOT))
    artifacts = ROOT / "results" / "phase3" / "colab_track0_v201_full" / "scale_10m.json"
    if not artifacts.is_file():
        assert "Colab Track 0 JSON artifacts were not present" in text
        return
    assert "## Track 0 (Colab 2-vCPU / 12 GiB T4)" in text
    assert "ff821f95780af31d86539dc36612098fe6390d27" in text
    assert "d4a4a90d2d0bce36ad8c806f4c60b5d48054a0bf" in text
    assert "a4768ab" in text
    assert "ff821f9" in text
    assert "d4a4a90-dirty" in text
    assert "corroborating" in text
    assert "170,000,120" in text
    assert "17 B/edge" in text
    assert "96,085" in text or "96085" in text
    assert "92,507" in text or "92507" in text
    assert "104.1" in text
    assert "108.1" in text
    assert "3.18" in text
    assert "3.71" in text
    assert "1,405,758,378" in text
    assert "1,999,792" in text
    assert "10,000,000" in text
    assert "21,273" in text
    assert "27,089,625" in text
    assert "not a valid throughput comparison" in text
    assert "291,481" not in text
    assert "97,894" not in text
    assert "+630.2 MiB" in text
    assert "+51.9 MiB" in text
    assert "1,600" in text or "1600" in text
    assert "130" in text
    assert "2-vCPU" in text
    assert "clean post-fix `main` SHA is still pending" not in text
    assert "cycles 1/2/5" in text
    assert "+256" in text
    assert "169,999,999" not in text

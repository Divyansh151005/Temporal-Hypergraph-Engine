"""Track 0 local smoke: wrap existing scale/concurrency benches; full jobs stay on Kaggle."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from hypergraph_evaluation.harness.fingerprint import capture_fingerprint
from hypergraph_evaluation.harness.schema import empty_result, validate_result

REPO_ROOT = Path(__file__).resolve().parents[3]


def run_track0(*, mode: str, run_dir: Path, run_id: str) -> list[dict[str, Any]]:
    edges = {"smoke": 200_000, "dev": 1_000_000, "full": 10_000_000}[mode]
    out = run_dir / "track0_scale.json"
    cmd = [
        "cargo", "bench", "-p", "thg-benchmarks", "--bench", "scale_stress", "--",
        "--edges", str(edges), "--modes", "memory,memory-bulk", "--single-secs", "0",
        "--out", str(out),
    ]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
    fingerprint = capture_fingerprint()
    record = empty_result(
        run_id=run_id,
        track="0",
        backend="thg_scale",
        mode=mode,
        oracle=True,
        storage_layer=True,
        known_at_supported=True,
        fingerprint=fingerprint,
        config={"edges": edges, "modes": ["memory", "memory-bulk"]},
        config_sha256="",
        dataset={"name": "scale_stress", "split": mode, "sha256": "", "n_items": edges},
        pricing_table={
            "source_url": "",
            "retrieved_at": "",
            "currency": "USD",
            "verify_before_paid_run": True,
        },
        notes=["Track 0 local smoke wraps scale_stress; Kaggle runs the full dual-SHA suite"],
    )
    if proc.returncode != 0:
        record["status"] = "not_run"
        record["notes"].append((proc.stderr or proc.stdout)[-500:])
        record["metrics"] = {}
    else:
        scale = json.loads(out.read_text()) if out.exists() else {}
        record["metrics"] = {"scale": scale.get("modes", [])}
        record["stages"] = {"ingest": {"status": "ok"}}
    problems = validate_result(record)
    if problems:
        record["notes"].append(f"schema: {problems}")
    (run_dir / "track0_thg_scale.json").write_text(json.dumps(record, indent=2) + "\n")
    return [{"track": "0", "backend": "thg_scale", "status": record.get("status", "ok")}]

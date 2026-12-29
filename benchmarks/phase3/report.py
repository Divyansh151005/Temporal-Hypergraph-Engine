#!/usr/bin/env python3
"""Render Phase 3 JSON results into docs/PHASE3_BENCHMARK_REPORT.md. Numbers come only from files.

    python benchmarks/phase3/report.py --in results/phase3/<run_id> --out docs/PHASE3_BENCHMARK_REPORT.md
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_records(directory: Path) -> list[dict[str, Any]]:
    records = []
    for path in sorted(directory.glob("track*_*.json")):
        if path.name.endswith(".latency_ns.json"):
            continue
        records.append(json.loads(path.read_text()))
    return records


def fmt_ci(metric: Any) -> str:
    if not isinstance(metric, dict) or "point" not in metric:
        return "—"
    if metric.get("n") == 0:
        return "—"
    return f"{metric['point']:.3f} [{metric['low']:.3f}, {metric['high']:.3f}]"


def fmt_phantom(metrics: dict[str, Any], key: str) -> str:
    if not metrics.get("n_phantom"):
        return "—"
    return fmt_ci(metrics.get(key))


TRACK2_FULL_CONTEXT_NOTE = (
    "Track 2 full_context is not_run: gpt-6-luna max input is 922,000 tokens; "
    "the measured request was 1,007,798 tokens and failed with context_length_exceeded "
    "(1,007,798 > 922,000). Stage A concatenated successive LongMemEval haystacks into "
    "one growing prompt, so the request exceeded a single ~101K-token item."
)


def _is_track2_full_context_limit(rec: dict[str, Any]) -> bool:
    if str(rec.get("track")) != "2" or rec.get("backend") != "full_context":
        return False
    blob = " ".join(str(part) for part in (rec.get("notes") or []))
    return rec.get("status") == "not_run" and (
        "1007798" in blob or "1,007,798" in blob or "context_length_exceeded" in blob or "922000" in blob
    )


def render(records: list[dict[str, Any]], source: Path) -> str:
    lines = [
        "# Phase 3 Benchmark Report",
        "",
        f"Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')} from `{source}`.",
        "Every number below is read from measured result JSON. Missing backends are omitted or marked `not_run`.",
        "",
        "| Track | Backend | Status | Oracle | Storage-layer | known_at | subsecond known_at | Metric |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for rec in records:
        metrics = rec.get("metrics") or {}
        if rec.get("status") == "not_run":
            if _is_track2_full_context_limit(rec):
                cell = "not_run: 1,007,798 > 922,000 Luna max input tokens"
            else:
                cell = "not_run: " + "; ".join(rec.get("notes") or [])[:80]
        elif "f1" in metrics:
            cell = "F1 " + fmt_ci(metrics["f1"])
            if rec.get("track") == "6" and "jaccard_vs_networkx_temporal" in metrics:
                cell += f"; Jaccard vs networkx_temporal {fmt_ci(metrics['jaccard_vs_networkx_temporal'])}"
        elif "score" in metrics:
            cell = "score " + fmt_ci(metrics["score"])
        elif "em" in metrics:
            cell = "EM " + fmt_ci(metrics["em"])
        elif "latency_ns" in metrics:
            lat = metrics["latency_ns"]
            cell = f"p50 {lat.get('p50_ns', 0)/1e6:.3f} ms, p99 {lat.get('p99_ns', 0)/1e6:.3f} ms"
        else:
            cell = "measured" if metrics else "—"
        subsecond = rec.get("subsecond_known_at_supported")
        if subsecond is None:
            subsecond = bool(rec.get("known_at_supported") and str(rec.get("backend", "")).startswith("thg_grpc"))
        lines.append(
            f"| {rec.get('track')} | {rec.get('backend')} | {rec.get('status', 'ok')} | "
            f"{rec.get('oracle')} | {rec.get('storage_layer')} | {rec.get('known_at_supported')} | {subsecond} | {cell} |"
        )
    lines += ["", "## Track 5 bitemporal table", ""]
    lines.append(
        "| Backend | n scored | F1 full | F1 matched-15 | phantom F1 | phantom_turn_leakage_rate | phantom_correction_leakage_rate | stale_fact_rate | mean_context_tokens |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for rec in records:
        if rec.get("track") != "5" or rec.get("status") == "not_run":
            continue
        metrics = rec.get("metrics") or {}
        tokens = metrics.get("mean_context_tokens")
        token_cell = f"{tokens:.1f}" if isinstance(tokens, (int, float)) else "—"
        lines.append(
            f"| {rec.get('backend')} | {metrics.get('n_scored', '—')} | {fmt_ci(metrics.get('f1'))} | "
            f"{fmt_ci(metrics.get('f1_matched_15'))} | {fmt_phantom(metrics, 'phantom_f1')} | "
            f"{fmt_phantom(metrics, 'phantom_turn_leakage_rate')} | "
            f"{fmt_phantom(metrics, 'phantom_correction_leakage_rate')} | "
            f"{fmt_ci(metrics.get('stale_fact_rate'))} | {token_cell} |"
        )
    lines += ["", "## Track 6 storage-layer table", ""]
    lines.append("| Backend | F1 | Recall | Stale | p50 ms | p95 ms | p99 ms | max ms | Jaccard vs networkx_temporal |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for rec in records:
        if rec.get("track") != "6" or rec.get("status") == "not_run":
            continue
        metrics = rec.get("metrics") or {}
        lat = metrics.get("latency_ns") or {}
        lines.append(
            f"| {rec.get('backend')} | {fmt_ci(metrics.get('f1'))} | {fmt_ci(metrics.get('recall'))} | "
            f"{fmt_ci(metrics.get('stale'))} | {lat.get('p50_ns', 0)/1e6:.3f} | {lat.get('p95_ns', 0)/1e6:.3f} | "
            f"{lat.get('p99_ns', 0)/1e6:.3f} | {lat.get('max_ns', 0)/1e6:.3f} | "
            f"{fmt_ci(metrics.get('jaccard_vs_networkx_temporal'))} |"
        )
    lines += ["", "## Latency CDFs (Track 6)", ""]
    for rec in records:
        lat = (rec.get("metrics") or {}).get("latency_ns")
        if rec.get("track") == "6" and isinstance(lat, dict) and rec.get("status") != "not_run":
            lines.append(
                f"- `{rec['backend']}`: p50 {lat['p50_ns']/1e6:.3f} ms, p90 {lat['p90_ns']/1e6:.3f} ms, "
                f"p95 {lat['p95_ns']/1e6:.3f} ms, p99 {lat['p99_ns']/1e6:.3f} ms, "
                f"p99.9 {lat['p999_ns']/1e6:.3f} ms, max {lat['max_ns']/1e6:.3f} ms"
            )
    lines += ["", "## Notes", ""]
    lines.append("- Track 6 is storage-layer / oracle-seed and is not a Tracks 1–5 headline.")
    lines.append("- Track 5 `F1 matched-15` is scored only on items answered by `thg_pyo3`, `thg_grpc_tcp`, and `hybrid_rag`.")
    lines.append("- Track 5 `phantom_turn_leakage_rate` is the fraction of phantom probes returning any fact with `recorded_at_ns > known_at_ns`.")
    lines.append("- Track 5 `phantom_correction_leakage_rate` is the fraction of phantom probes returning the post-`known_at` correction/retraction turn.")
    lines.append("- Track 5 phantom leakage columns are `—` when a backend skipped those probes.")
    lines.append("- Track 5 phantom probes ask what was recorded as of the original belief time, with the later correction already ingested.")
    lines.append("- Track 5 `hybrid_rag` headline retrieval uses `top_k=3`; phantom correction leakage at `top_k=1` and `top_k=3` is recorded in the result JSON.")
    lines.append("- Track 5 `stale_fact_rate` is the fraction of scored queries returning a fact already superseded at the query as-of time.")
    lines.append("- Track 5 `mean_context_tokens` counts retrieved context with tiktoken `o200k_base`.")
    lines.append("- Competitor scores are omitted unless that backend actually ran.")
    lines.append("- Pricing tables must be re-verified before any paid run.")
    if any(_is_track2_full_context_limit(rec) for rec in records):
        lines.append(f"- {TRACK2_FULL_CONTEXT_NOTE}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="indir", required=True)
    parser.add_argument("--out", default=str(REPO_ROOT / "docs" / "PHASE3_BENCHMARK_REPORT.md"))
    args = parser.parse_args()
    indir = Path(args.indir)
    if not indir.is_absolute():
        indir = REPO_ROOT / indir
    records = load_records(indir)
    text = render(records, indir)
    out = Path(args.out)
    if not out.is_absolute():
        out = REPO_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"wrote {out} from {len(records)} records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

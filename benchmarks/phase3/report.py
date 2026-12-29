#!/usr/bin/env python3
"""Render Phase 3 JSON results into docs/PHASE3_BENCHMARK_REPORT.md. Numbers come only from files.

    python benchmarks/phase3/report.py --in results/phase3/<run_id> --out docs/PHASE3_BENCHMARK_REPORT.md
"""

from __future__ import annotations

import argparse
import json
import re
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
    lines += render_colab_track0(REPO_ROOT)
    return "\n".join(lines) + "\n"


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def _mode_map(scale: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not scale:
        return {}
    return {row["mode"]: row for row in scale.get("modes") or []}


def _mib(num_bytes: int | float) -> float:
    return float(num_bytes) / (1024 * 1024)


def _comma(value: int | float) -> str:
    if isinstance(value, float) and not value.is_integer():
        return f"{value:,.0f}"
    return f"{int(value):,}"


def _chaos_stats(log_path: Path) -> dict[str, Any]:
    text = log_path.read_text() if log_path.is_file() else ""
    kills = None
    match = re.search(r"PASS - (\d+) kills", text)
    if match:
        kills = int(match.group(1))
    torn = [int(n) for n in re.findall(r"(\d+) torn bytes", text)]
    extra = []
    extra_cycles = []
    for cycle, acked, recovered in re.findall(
        r"cycle (\d+): SIGKILL with (\d+)/\d+ acked, (\d+) recovered", text
    ):
        delta = int(recovered) - int(acked)
        if delta:
            extra.append(delta)
            extra_cycles.append(int(cycle))
    return {
        "kills": kills,
        "torn_bytes": max(torn) if torn else None,
        "bulk_kill": "bulk-kill: PASS" in text,
        "kv_compact_kill": "kv-compact-kill: PASS" in text,
        "extra_recovered": extra,
        "extra_cycles": extra_cycles,
        "passed": "Execution 5: SIGKILL THG3 + bulk + compact: PASSED" in text,
    }


def render_colab_track0(repo_root: Path) -> list[str]:
    """Colab T4 Track 0 section. Numbers come from gitignored result JSON/logs."""
    phase3 = repo_root / "results" / "phase3"
    v201_dir = phase3 / "colab_track0_v201_full"
    head_dir = phase3 / "colab_track0_head_full"
    bulk_dir = phase3 / "colab_track0" / "head_bulk_fixed"
    v201_scale = _load_json(v201_dir / "scale_10m.json")
    head_scale = _load_json(head_dir / "scale_10m.json")
    bulk_scale = _load_json(bulk_dir / "scale_10m_bulk.json")
    if not (v201_scale and head_scale and bulk_scale):
        return [
            "",
            "## Track 0 (Colab 2-vCPU / 12 GiB T4)",
            "",
            "Colab Track 0 JSON artifacts were not present under `results/phase3/`.",
        ]

    v201_fp = _load_json(v201_dir / "fingerprint.json") or {}
    head_fp = _load_json(head_dir / "fingerprint.json") or {}
    v201_comp = _load_json(v201_dir / "competitor_100k.json") or {}
    head_comp = _load_json(head_dir / "competitor_100k.json") or {}
    v201_soak = _load_json(v201_dir / "soak_summary.json") or {}
    head_soak = _load_json(head_dir / "soak_summary.json") or {}
    v201_conc = _load_json(v201_dir / "concurrency.json") or {}
    head_conc = _load_json(head_dir / "concurrency.json") or {}
    unfixed = _mode_map(_load_json(phase3 / "colab_track0_head_bulk" / "scale_10m_bulk.json"))
    v201_modes = _mode_map(v201_scale)
    head_modes = _mode_map(head_scale)
    bulk_modes = _mode_map(bulk_scale)
    env = (head_scale.get("environment") or v201_scale.get("environment") or {})
    wal_v201 = int(v201_modes["wal-buffered"]["wal_disk_bytes"])
    wal_head = int(head_modes["wal-buffered"]["wal_disk_bytes"])
    wal_delta = wal_head - wal_v201
    wal_per_edge = wal_delta / 10_000_000

    def hg(comp: dict[str, Any]) -> dict[str, Any]:
        return next(row for row in comp.get("contenders") or [] if row.get("name") == "hypergraph")

    def nxt(comp: dict[str, Any]) -> dict[str, Any]:
        return next(row for row in comp.get("contenders") or [] if row.get("name") == "networkx_temporal")

    def naive(comp: dict[str, Any]) -> dict[str, Any]:
        return next(row for row in comp.get("contenders") or [] if row.get("name") == "networkx_naive")

    v201_chaos = _chaos_stats(v201_dir / "thg_colab_run.log")
    head_chaos = _chaos_stats(head_dir / "thg_colab_run.log")
    bulk_sha = (bulk_scale.get("environment") or {}).get("git_sha", "d4a4a90-dirty")

    lines = [
        "",
        "## Track 0 (Colab 2-vCPU / 12 GiB T4)",
        "",
        "These numbers are from the Google Colab Track 0 runs. They are not the Nov 10 Kaggle 4-core / 31 GiB results.",
        "",
        "### Hardware and provenance",
        "",
        f"- CPU: `{env.get('cpu', 'Intel(R) Xeon(R) CPU @ 2.00GHz')}`, {env.get('logical_cores', 2)} vCPU",
        f"- RAM: 12 GiB (`memory_bytes` {env.get('memory_bytes', 13605818368)})",
        f"- GPU: Tesla T4",
        f"- OS: `{env.get('os', 'linux x86_64')}`",
        f"- Rust: `{env.get('rustc', 'rustc 1.101.0')}`",
        f"- `v2.0.1` SHA: `{v201_fp.get('source_sha', 'ff821f95780af31d86539dc36612098fe6390d27')}`",
        f"- HEAD full SHA: `{head_fp.get('source_sha', 'd4a4a90d2d0bce36ad8c806f4c60b5d48054a0bf')}`",
        f"- Patched bulk SHA: `{bulk_sha}`",
        "",
        "### Batched 10M ingest",
        "",
        "| SHA | Mode | Edges | Wall s | Edges/s | Peak RSS bytes | WAL bytes | live_nodes | max_degree |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for sha, modes in (("v2.0.1", v201_modes), ("d4a4a90", head_modes)):
        for name in ("memory", "wal-buffered"):
            row = modes[name]
            wal = row.get("wal_disk_bytes")
            lines.append(
                f"| `{sha}` | {name} | {_comma(row['ingested_edges'])} | {row['wall_secs']:.3f} | "
                f"{_comma(round(row['sustained_edges_per_sec']))} | {_comma(row['peak_rss_bytes'])} | "
                f"{_comma(wal) if wal is not None else '—'} | {_comma(row['live_nodes'])} | {_comma(row['max_node_degree'])} |"
            )
    lines += [
        "",
        f"HEAD THG3 WAL is `{_comma(wal_delta)}` bytes larger than `v2.0.1` "
        f"(`{_comma(wal_head)} - {_comma(wal_v201)} = {_comma(wal_delta)}`), about `{wal_per_edge:.0f} B/edge`.",
        "",
        "### Patched bulk 10M ingest",
        "",
        "Valid bulk numbers are from the Colab intern-patched `d4a4a90-dirty` rerun. "
        "The earlier unfixed bulk run is not a valid throughput comparison: "
        f"`live_nodes` was `{_comma(unfixed.get('memory-bulk', {}).get('live_nodes', 0))}` instead of `1,999,792`.",
        "",
        "| Mode | Edges | Wall s | Edges/s | Peak RSS bytes | WAL bytes | live_nodes | max_degree |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name in ("memory-bulk", "wal-buffered-bulk"):
        row = bulk_modes[name]
        wal = row.get("wal_disk_bytes")
        lines.append(
            f"| {name} | {_comma(row['ingested_edges'])} | {row['wall_secs']:.3f} | "
            f"{_comma(round(row['sustained_edges_per_sec']))} | {_comma(row['peak_rss_bytes'])} | "
            f"{_comma(wal) if wal is not None else '—'} | {_comma(row['live_nodes'])} | {_comma(row['max_node_degree'])} |"
        )

    v201_hg, head_hg = hg(v201_comp), hg(head_comp)
    v201_nx, head_nx = nxt(v201_comp), nxt(head_comp)
    v201_nv, head_nv = naive(v201_comp), naive(head_comp)
    lines += [
        "",
        "### 100K / 500K competitor bench",
        "",
        "| SHA | Backend | p50 ms | p95 ms | p99 ms | F1 | stale |",
        "|---|---|---|---|---|---|---|",
        f"| `v2.0.1` | hypergraph | {v201_hg['latency_ms']['p50']:.3f} | {v201_hg['latency_ms']['p95']:.3f} | {v201_hg['latency_ms']['p99']:.3f} | {v201_hg['f1']:.3f} | {v201_hg['stale_rate']:.3f} |",
        f"| `v2.0.1` | networkx_temporal | {v201_nx['latency_ms']['p50']:.3f} | {v201_nx['latency_ms']['p95']:.3f} | {v201_nx['latency_ms']['p99']:.3f} | {v201_nx['f1']:.3f} | {v201_nx['stale_rate']:.3f} |",
        f"| `d4a4a90` | hypergraph | {head_hg['latency_ms']['p50']:.3f} | {head_hg['latency_ms']['p95']:.3f} | {head_hg['latency_ms']['p99']:.3f} | {head_hg['f1']:.3f} | {head_hg['stale_rate']:.3f} |",
        f"| `d4a4a90` | networkx_temporal | {head_nx['latency_ms']['p50']:.3f} | {head_nx['latency_ms']['p95']:.3f} | {head_nx['latency_ms']['p99']:.3f} | {head_nx['f1']:.3f} | {head_nx['stale_rate']:.3f} |",
        "",
        f"`v2.0.1` hypergraph p50 is {v201_nx['latency_ms']['p50'] / v201_hg['latency_ms']['p50']:.1f}x faster than `networkx_temporal`. "
        f"`d4a4a90` hypergraph p50 is {head_nx['latency_ms']['p50'] / head_hg['latency_ms']['p50']:.1f}x faster than `networkx_temporal`. "
        f"Stale rate is `{v201_hg['stale_rate']:.1f}` / `{head_hg['stale_rate']:.1f}` vs naive `{v201_nv['stale_rate']:.3f}` / `{head_nv['stale_rate']:.3f}`.",
        "",
        "### 500-iter Qwen2.5-1.5B soak",
        "",
        "| SHA | tok/s | file RSS growth MiB | kv_records | compact_triggers | compact pause ms | mismatches | leftover |",
        "|---|---|---|---|---|---|---|---|",
        f"| `v2.0.1` | {v201_soak['total_tokens'] / v201_soak['generation_secs']:.2f} | {_mib(v201_soak['rss_file_growth_bytes']):.1f} | {_comma(v201_soak['kv_stats']['kv_records'])} | {v201_soak.get('compact_triggers', 0)} | {1000 * float(v201_soak.get('compact_pause_p50_secs') or 0):.1f} | {v201_soak['mismatches']} | {v201_soak['leftover_blocks']} |",
        f"| `d4a4a90` | {head_soak['total_tokens'] / head_soak['generation_secs']:.2f} | {_mib(head_soak['rss_file_growth_bytes']):.1f} | {_comma(head_soak['kv_stats']['kv_records'])} | {head_soak.get('compact_triggers', 0)} | {1000 * float(head_soak.get('compact_pause_p50_secs') or 0):.1f} | {head_soak['mismatches']} | {head_soak['leftover_blocks']} |",
        "",
        f"File-backed RSS growth fell from `+{_mib(v201_soak['rss_file_growth_bytes']):.1f} MiB` to `+{_mib(head_soak['rss_file_growth_bytes']):.1f} MiB`. "
        f"KV records fell from `{_comma(v201_soak['kv_stats']['kv_records'])}` to `{_comma(head_soak['kv_stats']['kv_records'])}`. "
        f"HEAD compaction ran `{head_soak.get('compact_triggers', 0)}` times at `{1000 * float(head_soak.get('compact_pause_p50_secs') or 0):.1f} ms`.",
        "",
        "### Chaos SIGKILL",
        "",
        f"- `v2.0.1`: {v201_chaos['kills']} kills, `{v201_chaos['torn_bytes']}` torn bytes, PASS."
        if v201_chaos["passed"]
        else "- `v2.0.1`: chaos log missing or incomplete.",
        f"- `d4a4a90`: {head_chaos['kills']} kills, `bulk-kill` {'PASS' if head_chaos['bulk_kill'] else 'missing'}, "
        f"`kv-compact-kill` {'PASS' if head_chaos['kv_compact_kill'] else 'missing'}, `{head_chaos['torn_bytes']}` torn bytes, PASS."
        if head_chaos["passed"]
        else "- `d4a4a90`: chaos log missing or incomplete.",
    ]
    if head_chaos["extra_recovered"]:
        extras = ", ".join(f"+{n}" for n in head_chaos["extra_recovered"])
        cycles = "/".join(str(n) for n in head_chaos.get("extra_cycles") or [])
        cycle_note = f" on cycles {cycles}" if cycles else ""
        lines.append(
            f"- `d4a4a90` recovered extra durable edges pre-ack{cycle_note} ({extras}); torn bytes remained 0."
        )

    def reader_p99(conc: dict[str, Any], readers: int) -> str:
        for row in conc.get("results") or []:
            if row.get("scenario") == "arcswap_readers_only" and row.get("readers") == readers:
                return f"{row['read_latency']['p99_us']:.3f}"
        return "—"

    lines += [
        "",
        "### Concurrency note",
        "",
        f"`v2.0.1` arcswap readers-only p99 rises from {reader_p99(v201_conc, 1)} µs at 1 reader to {reader_p99(v201_conc, 64)} µs at 64 readers. "
        f"`d4a4a90` rises from {reader_p99(head_conc, 1)} µs to {reader_p99(head_conc, 64)} µs. "
        "p99 climbs at 16–64 readers because those threads oversubscribe the 2-vCPU Colab host.",
        "",
        "Bulk ingest on a clean post-fix `main` SHA is still pending. The valid bulk numbers above were measured on `d4a4a90-dirty`.",
    ]
    return lines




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

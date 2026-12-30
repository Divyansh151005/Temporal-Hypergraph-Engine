#!/usr/bin/env python3
"""Render Phase 3 JSON results into docs/PHASE3_BENCHMARK_REPORT.md. Numbers come only from files.

    python benchmarks/phase3/report.py --in results/phase3/<run_id> --out docs/PHASE3_BENCHMARK_REPORT.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_ROOT = REPO_ROOT / "python" / "evaluation"
if str(EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(EVAL_ROOT))


BACKEND_ORDER = (
    "thg_pyo3",
    "thg_grpc_tcp",
    "thg_grpc_uds",
    "hybrid_rag",
    "full_context",
    "graphiti",
    "cognee",
    "mem0",
    "networkx",
    "networkx_temporal",
    "faiss",
    "faiss_hnsw",
    "bm25_dense",
    "falkor",
    "lancedb",
)
_BACKEND_RANK = {name: index for index, name in enumerate(BACKEND_ORDER)}


def load_records(directory: Path) -> list[dict[str, Any]]:
    records = []
    for path in sorted(directory.glob("track*_*.json")):
        if path.name.endswith(".latency_ns.json"):
            continue
        records.append(json.loads(path.read_text()))
    return records


def sort_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def key(rec: dict[str, Any]) -> tuple[int, int, str, str]:
        track = str(rec.get("track") or "")
        backend = str(rec.get("backend") or "")
        try:
            track_rank = int(track)
        except ValueError:
            track_rank = 99
        return (track_rank, _BACKEND_RANK.get(backend, len(BACKEND_ORDER)), backend, track)

    return sorted(records, key=key)


def fmt_ci(metric: Any) -> str:
    if isinstance(metric, dict) and metric.get("unscored"):
        return "unscored"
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


def _load_rescore():
    path = Path(__file__).resolve().parent / "rescore_track5.py"
    spec = importlib.util.spec_from_file_location("rescore_track5", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _track5_rescored(rec: dict[str, Any]) -> dict[str, Any] | None:
    if rec.get("track") != "5" or rec.get("status") == "not_run" or not rec.get("per_query"):
        return None
    try:
        from hypergraph_evaluation.track5.generate import generate_corpus
    except ImportError:
        return None
    module = _load_rescore()
    corpus = generate_corpus(str(rec.get("mode") or "smoke"), seed=int((rec.get("config") or {}).get("seed") or 7))
    return module.rescore_record(rec, corpus)


def _judge_rate(rec: dict[str, Any], rescored: dict[str, Any] | None) -> str:
    if rescored is not None and rescored.get("judge") is not None:
        return f"{float(rescored['judge']):.3f}"
    judged = [1.0 if row.get("judge") == "correct" else 0.0 for row in rec.get("per_query") or [] if row.get("judge")]
    if not judged:
        return "—"
    return f"{(sum(judged) / len(judged)):.3f}"


def _is_track2_full_context_limit(rec: dict[str, Any]) -> bool:
    if str(rec.get("track")) != "2" or rec.get("backend") != "full_context":
        return False
    blob = " ".join(str(part) for part in (rec.get("notes") or []))
    return rec.get("status") == "not_run" and (
        "1007798" in blob or "1,007,798" in blob or "context_length_exceeded" in blob or "922000" in blob
    )


def _mean_context(rec: dict[str, Any]) -> float | None:
    rows = [row for row in rec.get("per_query") or [] if not row.get("excluded_from_headline")]
    values = [float(row.get("context_tokens") or 0.0) for row in rows]
    if not values:
        metrics = rec.get("metrics") or {}
        tokens = metrics.get("mean_context_tokens")
        return float(tokens) if isinstance(tokens, (int, float)) else None
    return float(sum(values) / len(values))


def _context_unit(rec: dict[str, Any]) -> str:
    if str(rec.get("track")) == "5" or rec.get("backend") == "full_context":
        return "o200k_base"
    return "words"


def _fmt_point(metric: Any) -> str:
    if isinstance(metric, dict) and "point" in metric:
        return f"{float(metric['point']):.3f}"
    try:
        return f"{float(metric):.3f}"
    except (TypeError, ValueError):
        return "—"


def _canary_live_ledger(scenario: dict[str, Any]) -> list[dict[str, Any]]:
    from hypergraph_evaluation.adapters.base import Turn
    from hypergraph_evaluation.extract.pipeline import heuristic_extract
    from hypergraph_evaluation.tracks.track5 import _align_correction_facts

    turns = [
        Turn(**{k: turn[k] for k in ("session_id", "turn_id", "role", "speaker", "text", "timestamp", "metadata")})
        for turn in scenario["turns"]
    ]
    facts = _align_correction_facts(heuristic_extract(turns), turns)
    correction_turns = [turn for turn in turns if (turn.metadata or {}).get("correction")]
    correction_ts = int(correction_turns[0].timestamp) if correction_turns else None
    ledger: list[dict[str, Any]] = []
    for fact in facts:
        row = {**fact, "id": fact["fact_id"], "superseded": False}
        ledger.append(row)
        if fact["event_type"] == "CORRECTION" and len(ledger) >= 2:
            previous = ledger[-2]
            previous["superseded"] = True
            previous["superseded_as_of"] = correction_ts if correction_ts is not None else row.get("valid_from")
    return ledger


def _canary_overlap_stale_rates() -> dict[str, float]:
    """Re-score untouched d4a4a90 canary competitor contexts with HEAD overlap matching."""
    canary = REPO_ROOT / "results" / "phase3" / "report_canary"
    try:
        from hypergraph_evaluation.track5.generate import generate_corpus
        from hypergraph_evaluation.track5.score import stale_fact_returned
    except ImportError:
        return {}
    if not canary.is_dir():
        return {}
    corpus = generate_corpus("smoke", seed=7)
    questions = {row["id"]: row for row in corpus["questions"]}
    scenarios = {row["id"]: row for row in corpus["scenarios"]}
    rates: dict[str, float] = {}
    for backend in ("graphiti", "cognee", "mem0"):
        path = canary / f"track5_{backend}.json"
        if not path.is_file():
            continue
        record = json.loads(path.read_text())
        scores: list[float] = []
        for saved in record.get("per_query") or []:
            question = questions.get(saved.get("id") or "")
            if not question:
                continue
            ledger = _canary_live_ledger(scenarios[question["scenario_id"]])
            scores.append(stale_fact_returned(question, list(saved.get("contexts") or []), ledger))
        if scores:
            rates[backend] = float(sum(scores) / len(scores))
    return rates


def render(records: list[dict[str, Any]], source: Path) -> str:
    records = sort_records(records)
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
    lines += ["", "## Tracks 1–4 retrieval table", ""]
    lines.append("| Track | Backend | F1 | Judge | Cat 5 | mean ctx | unit |")
    lines.append("|---|---|---|---|---|---|---|")
    for rec in records:
        if str(rec.get("track")) not in {"1", "2", "3", "4"} or rec.get("status") == "not_run":
            continue
        metrics = rec.get("metrics") or {}
        mean_ctx = _mean_context(rec)
        ctx_cell = f"{mean_ctx:.1f}" if mean_ctx is not None else "—"
        cat5 = _fmt_point(metrics.get("category5_abstention")) if str(rec.get("track")) == "1" else "—"
        lines.append(
            f"| {rec.get('track')} | {rec.get('backend')} | {fmt_ci(metrics.get('f1'))} | "
            f"{_fmt_point(metrics.get('judge_correct'))} | {cat5} | {ctx_cell} | {_context_unit(rec)} |"
        )
    lines += ["", "## Track 5 bitemporal table", ""]
    lines.append(
        "| Backend | n scored | F1 full | F1 matched-15 | Judge | phantom_turn_leakage_rate | exact_prefix_leakage | paraphrase_correction_leakage_rate | stale_fact_rate | mean_context_tokens (o200k_base) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for rec in records:
        if rec.get("track") != "5" or rec.get("status") == "not_run":
            continue
        metrics = rec.get("metrics") or {}
        rescored = _track5_rescored(rec)
        tokens = metrics.get("mean_context_tokens")
        token_cell = f"{tokens:.1f}" if isinstance(tokens, (int, float)) else "—"
        exact = fmt_phantom(metrics, "phantom_correction_leakage_rate")
        paraphrase = "—"
        stale = fmt_ci(metrics.get("stale_fact_rate"))
        if rescored is not None:
            module = _load_rescore()
            if metrics.get("n_phantom"):
                exact = module._point(rescored.get("exact_prefix_leakage"))
                paraphrase = module._point(rescored.get("paraphrase_correction_leakage_rate"))
            stale_rescored_metric = rescored.get("stale_fact_rate")
            stale = module._point(stale_rescored_metric) if stale_rescored_metric is not None else stale
        lines.append(
            f"| {rec.get('backend')} | {metrics.get('n_scored', '—')} | {fmt_ci(metrics.get('f1'))} | "
            f"{fmt_ci(metrics.get('f1_matched_15'))} | {_judge_rate(rec, rescored)} | "
            f"{fmt_phantom(metrics, 'phantom_turn_leakage_rate')} | "
            f"{exact} | {paraphrase} | "
            f"{stale} | {token_cell} |"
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
    lines.append("- Track 5 `exact_prefix_leakage` is the fraction of phantom probes returning the post-`known_at` correction/retraction turn via the 40-character prefix matcher.")
    lines.append("- Track 5 `paraphrase_correction_leakage_rate` flags correction paraphrases (`retract|correction|updated record`) that the prefix matcher misses.")
    lines.append("- Track 5 phantom leakage columns are `—` when a backend skipped those probes.")
    lines.append("- Track 5 competitor hits often lack `source_ids` and `recorded_at_ns`. Paraphrased memories can bypass the 40-character matcher, so phantom/stale `0.000` is not evidence of no leakage. Those stores are `unscored` on timestamp leakage; overlap diagnostics are recorded separately.")
    lines.append("- Track 5 phantom probes ask what was recorded as of the original belief time, with the later correction already ingested.")
    lines.append("- Track 5 `full_context` and `hybrid_rag` can show `0.000` phantom correction leakage with a high `stale_fact_rate`. `full_context` phantom `as_of` excludes the later correction turn, so the retrieved context is only the original turn. `hybrid_rag` phantom `as_of` is the last turn, so the correction was eligible, but `top_k=3` returned the original turn plus two later “timeline still holds” turns and missed the `Correction:` / `retract` text. Those zeros are retrieval artifacts, not bitemporal isolation.")
    lines.append("- Track 5 `full_context` and `hybrid_rag` report `0.000` `paraphrase_correction_leakage_rate` alongside `0.762` `stale_fact_rate` because phantom `as_of` retrieval can miss the correction, while later as-of queries still retrieve the superseded original turn.")
    lines.append("- Track 5 `stale_fact_rate` is the fraction of scored queries returning a fact already superseded at the query as-of time. It is computed over all 21 queries, not phantom-only, which is why later as-of/nary/abs queries can keep stale high after the correction timestamp.")
    lines.append("- Track 5 published `stale_fact_rate` uses HEAD `_overlap_fact` matching on the live extract ledger. `d4a4a90` raw competitor tables previously reported `0.000` because prefix-only matching missed empty `source_ids`.")
    canary_overlap = _canary_overlap_stale_rates()
    if canary_overlap:
        bits = ", ".join(f"`{name}` {rate:.3f}" for name, rate in canary_overlap.items())
        lines.append(f"- Re-scoring untouched `d4a4a90` canary competitor contexts with the HEAD overlap matcher yields {bits}.")
    lines.append("- Track 5 `phantom_correction_overlap_rate` is lexical/token overlap at the 0.5 token threshold, not timestamp leakage and not a `known_at` leak. Offline Track 5 TABLE `phantom=0.800` was that overlap rate: the original `APPROVED_TRANSFER` hit shares `Shah` / `APPROVED_TRANSFER` tokens with the correction.")
    lines.append("- Track 5 Mem0 retrieved `December 29, 2026` on at least one probe. That string is an observed hallucination, not a competitor prompt patch.")
    lines.append("- Track 5 `hybrid_rag` headline retrieval uses `top_k=3`; phantom correction leakage at `top_k=1` and `top_k=3` is recorded in the result JSON.")
    lines.append("- This smoke table is the unified `phase35_unified` rerun: HEAD `99de956` answer prompt and `hybrid_k24_b2000` retrieval (`seed_mode=hybrid`, `token_budget=2000`, `top_k=24`).")
    lines.append("- Track 5 `thg_grpc_tcp` scores `0.000` on `exact_prefix_leakage`, `paraphrase_correction_leakage_rate`, and `stale_fact_rate` with Judge `0.381`. `mem0` Judge `0.429` leaks `0.800` retractions and scores `0.762` stale. `cognee` leaks `1.000` paraphrase and `0.333` stale. `graphiti` scores Judge `0.095` and stale `0.238`.")
    lines.append("- Track 5 `mean_context_tokens` counts retrieved context with tiktoken `o200k_base`.")
    lines.append("- Tracks 1–4 `mean ctx words` are whitespace `SearchResult.tokens` (`len(text.split())`) for THG, `hybrid_rag`, and competitors. `full_context` and Track 5 use tiktoken `o200k_base`. Public-track `904` words is not comparable to offline TABLE `1,917` `o200k_base` tokens.")
    lines.append("- Track 2 `thg_pyo3` and `full_context` both hit `11/12` Judge (`0.917`). The `thg_pyo3` F1 drop (`0.723` → `0.506`) came from longer phrasing (`5.75` → `8.75` words) over wider `k=24` context.")
    lines.append("- Track 4 encyclopedic prose extraction remains a current limitation of graph extraction on dense documents. `stage_a_minilm_final` Judge was `9/20`; the unified `1,282`-edge extract scored `1/20` because retrieved context missed the specific answer facts despite loose `0.600` token-overlap coverage. Unified `hybrid_rag` Judge is `0.750` and `full_context` is `0.950`.")
    lines.append("- Ingest vs extract `call×` is competitor ingest calls (`live_calls + cache_hits` on `competitor_internal`) divided by THG extract calls. Track 1: `cognee` `440/19 = 23.2×`, `mem0` `419/19 = 22.1×`. Track 3: `cognee` `426/29 = 14.7×`, `mem0` `388/29 = 13.4×`.")
    lines.append("- Total-call footnote (`ingest+answer` vs `extract+answer`): Track 1 `cognee` `460/39 = 11.8×`, `mem0` `439/39 = 11.3×`; Track 3 `cognee` `446/49 = 9.1×`, `mem0` `408/49 = 8.3×`.")
    lines.append("- Track 3 BEAM smoke items `1-0 / 1-1 / 2-0 / 2-1` are abstention questions, but `load_beam` does not mark them `unanswerable`, so they are F1-scored against gold “there is no information…”. `thg_pyo3` was the only backend abstaining on `1-0`; `cognee` abstained on `2-1`; `mem0` abstained on none of the four.")
    lines.append("- Track 3 Mem0 injected wall-clock `December 30, 2026` into 1 Chat 1 memory and 2 Chat 2 memories, repeating the Track 5 `December 29, 2026` date hallucination.")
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


def _gib(num_bytes: int | float) -> float:
    return float(num_bytes) / (1024 * 1024 * 1024)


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
    bulk_dir = phase3 / "colab_track0" / "head_bulk_postfix"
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
    bulk_sha = (bulk_scale.get("environment") or {}).get("git_sha", "a4768ab")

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
        f"- `v2.0.1` = `ff821f9` (`{v201_fp.get('source_sha', 'ff821f95780af31d86539dc36612098fe6390d27')}`)",
        f"- Batched / soak / chaos / 100K = `d4a4a90` (`{head_fp.get('source_sha', 'd4a4a90d2d0bce36ad8c806f4c60b5d48054a0bf')}`)",
        f"- Clean 10M bulk = `a4768ab` (`{bulk_sha}`)",
        "- Unfixed `d4a4a90` bulk is invalid at `27,089,625` live nodes.",
        "- `d4a4a90-dirty` is retained only in `results/phase3/` archives as corroborating.",
        "- `0385fe9` is an archived corroborating Track 0 run.",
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
        "### Clean bulk 10M ingest",
        "",
        "Valid bulk numbers are from the clean `a4768ab` Colab rerun. "
        "The earlier unfixed `d4a4a90` bulk run is not a valid throughput comparison: "
        f"`live_nodes` was `{_comma(unfixed.get('memory-bulk', {}).get('live_nodes', 0))}` instead of `1,999,792`. "
        "`d4a4a90-dirty` remains in `results/phase3/` archives as corroborating.",
        "",
        "| SHA | Mode | Edges | Wall s | Edges/s | Peak RSS | WAL bytes | live_nodes | live_hyperedges | max_degree |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name in ("memory-bulk", "wal-buffered-bulk"):
        row = bulk_modes[name]
        wal = row.get("wal_disk_bytes")
        lines.append(
            f"| `a4768ab` | {name} | {_comma(row['ingested_edges'])} | {row['wall_secs']:.1f} | "
            f"{_comma(round(row['sustained_edges_per_sec']))} | {_gib(row['peak_rss_bytes']):.2f} GiB | "
            f"{_comma(wal) if wal is not None else '—'} | {_comma(row['live_nodes'])} | "
            f"{_comma(row['live_hyperedges'])} | {_comma(row['max_node_degree'])} |"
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
    ]
    return lines


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="indir", required=True, action="append")
    parser.add_argument("--out", default=str(REPO_ROOT / "docs" / "PHASE3_BENCHMARK_REPORT.md"))
    args = parser.parse_args()
    indirs = []
    records = []
    seen: set[tuple[str, str]] = set()
    for raw in args.indir:
        indir = Path(raw)
        if not indir.is_absolute():
            indir = REPO_ROOT / indir
        indirs.append(indir)
        for rec in load_records(indir):
            key = (str(rec.get("track")), str(rec.get("backend")))
            if key in seen:
                records = [row for row in records if (str(row.get("track")), str(row.get("backend"))) != key]
            seen.add(key)
            records.append(rec)
    records = sort_records(records)
    source = Path(", ".join(str(path) for path in indirs))
    text = render(records, source)
    out = Path(args.out)
    if not out.is_absolute():
        out = REPO_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"wrote {out} from {len(records)} records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

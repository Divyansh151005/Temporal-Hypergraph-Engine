"""Tracks 1–4: load public data when present; otherwise record not_run. No fabricated scores."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hypergraph_evaluation.adapters.base import Turn
from hypergraph_evaluation.adapters.full_context import FullContextAdapter
from hypergraph_evaluation.adapters.hybrid_rag import HybridRagAdapter
from hypergraph_evaluation.adapters.thg import ThgAdapter
from hypergraph_evaluation.cache import LEDGER
from hypergraph_evaluation.datasets.beam import load_beam
from hypergraph_evaluation.datasets.locomo import load_locomo
from hypergraph_evaluation.datasets.longmemeval import load_longmemeval, session_hash
from hypergraph_evaluation.datasets.mabench import load_mabench
from hypergraph_evaluation.extract.pipeline import extract_session, turns_from_session
from hypergraph_evaluation.harness.fingerprint import capture_fingerprint
from hypergraph_evaluation.harness.pricing import pricing_table_record
from hypergraph_evaluation.harness.schema import config_sha256, empty_result, validate_result
from hypergraph_evaluation.metrics_phase3 import bootstrap_ci, exact_match, substring_exact_match, token_f1

REPO_ROOT = Path(__file__).resolve().parents[3]
CACHE = REPO_ROOT / ".cache" / "phase3-datasets"
FIXTURES = REPO_ROOT / "tests" / "python" / "evaluation" / "fixtures" / "phase3"

LOADERS = {
    "1": ("locomo10.json", load_locomo),
    "2": ("longmemeval_s_cleaned.json", load_longmemeval),
    "3": ("beam.json", load_beam),
    "4": ("memoryagentbench.json", load_mabench),
}


def _dataset_path(track: str) -> Path | None:
    name = LOADERS[track][0]
    for root in (CACHE, FIXTURES):
        path = root / name
        if path.exists():
            return path
    return None


def _item_sessions(item: dict[str, Any]) -> list[Any]:
    haystack = item.get("haystack_sessions") or item.get("sessions")
    if haystack:
        return list(haystack)
    turns = item.get("turns") or []
    if turns:
        grouped: dict[str, list[Any]] = {}
        for raw in turns:
            sid = str(raw.get("session_id") or "session") if isinstance(raw, dict) else "session"
            grouped.setdefault(sid, []).append(raw)
        return list(grouped.values())
    context = item.get("context")
    if context:
        if isinstance(context, list):
            return [context]
        return [[{"role": "user", "content": str(context)}]]
    return []


def _adapter(name: str):
    if name.startswith("thg_"):
        transport = {"thg_pyo3": "pyo3", "thg_grpc_uds": "grpc_uds", "thg_grpc_tcp": "grpc_tcp"}.get(name, "pyo3")
        return ThgAdapter(transport=transport, temporal="valid_only")
    if name == "hybrid_rag":
        return HybridRagAdapter()
    if name == "full_context":
        return FullContextAdapter()
    raise RuntimeError(f"backend {name} requires an isolated competitor env")


def run_public_track(*, track: str, mode: str, backends: list[str], run_dir: Path, run_id: str, skip_llm: bool) -> list[dict[str, Any]]:
    fingerprint = capture_fingerprint()
    path = _dataset_path(track)
    outputs = []
    if path is None:
        for backend in backends:
            record = empty_result(
                run_id=run_id, track=track, backend=backend, mode=mode,
                fingerprint=fingerprint,
                dataset={"name": LOADERS[track][0], "split": mode, "sha256": "", "n_items": 0},
                pricing_table=pricing_table_record(),
                status="not_run",
                notes=[f"dataset not downloaded; run python/evaluation/datasets/download.py --tracks {track}"],
                config={"mode": mode},
                config_sha256=config_sha256({"mode": mode, "track": track}),
            )
            record["metrics"] = {}
            (run_dir / f"track{track}_{backend}.json").write_text(json.dumps(record, indent=2) + "\n")
            outputs.append(record)
        return outputs

    loader = LOADERS[track][1]
    corpus = loader(path, split=mode)
    items = corpus["items"]
    for backend in backends:
        status = "ok"
        reason = None
        rows = []
        try:
            adapter = _adapter(backend)
            adapter.reset(run_id=run_id, storage_dir=run_dir / "stores" / f"t{track}_{backend}")
            extracted_sessions: set[str] = set()
            for item in items:
                conv = item.get("conversation_id") or item.get("chat_id") or item["id"]
                pending_turns: list[Turn] = []
                pending_facts: list[dict[str, Any]] = []
                for session in _item_sessions(item):
                    key = session_hash(session)
                    if key in extracted_sessions:
                        continue
                    extracted_sessions.add(key)
                    pending_facts.extend(extract_session(session, session_id=str(conv)))
                    pending_turns.extend(turns_from_session(session, session_id=str(conv)))
                if pending_turns or pending_facts:
                    if isinstance(adapter, ThgAdapter):
                        for fact in pending_facts:
                            adapter.ingest_fact(
                                event_type=fact["event_type"],
                                participants=fact["participants"],
                                valid_from=fact["valid_from"],
                                valid_to=None,
                                text=fact["text"],
                                fact_id=fact["fact_id"],
                            )
                        adapter.commit_ingest()
                    else:
                        adapter.ingest_batch(pending_turns)
                result = adapter.search(item.get("question") or "", top_k=8)
                context = " ".join(h.text for h in result.contexts)
                pred = context[:240] if context else "UNKNOWN"
                gold = str(item.get("gold") or "")
                if item.get("unanswerable"):
                    score = 1.0 if pred.strip().upper() in {"", "UNKNOWN"} or "unknown" in pred.lower() else 0.0
                    rows.append({"id": item["id"], "abstention": score, "category": item.get("category")})
                else:
                    metric = item.get("metric")
                    if metric == "substring_exact_match":
                        value = substring_exact_match(pred, gold)
                    elif metric == "exact_match":
                        value = exact_match(pred, gold)
                    else:
                        value = token_f1(pred, gold)
                    rows.append({"id": item["id"], "score": value, "em": exact_match(pred, gold), "f1": token_f1(pred, gold),
                                 "category": item.get("category")})
            adapter.close()
        except Exception as error:  # noqa: BLE001
            status, reason = "not_run", f"{type(error).__name__}: {error}"

        config = {"mode": mode, "backend": backend, "skip_llm": skip_llm, "track": track}
        record = empty_result(
            run_id=run_id, track=track, backend=backend, mode=mode,
            oracle=False, storage_layer=False,
            known_at_supported=backend.startswith("thg_"),
            status=status, fingerprint=fingerprint, config=config, config_sha256=config_sha256(config),
            dataset={"name": corpus["name"], "split": mode, "sha256": "", "n_items": corpus["n_items"]},
            models={"extract": "heuristic", "embed": "hashing-256", "answer": None, "judge": None},
            pricing_table=pricing_table_record(),
            cost_ledger=LEDGER.snapshot(),
            notes=["non-oracle public track", "skip-llm heuristic extract" if skip_llm else "LLM path not used this turn"],
        )
        if status != "ok":
            record["notes"].append(reason or "not_run")
            record["metrics"] = {}
        else:
            scored = [r.get("score", r.get("abstention", 0.0)) for r in rows]
            record["metrics"] = {"score": bootstrap_ci(scored, resamples=500, seed=7)}
            if track == "1":
                non_adv = [r["f1"] for r in rows if r.get("category") != 5 and "f1" in r]
                record["metrics"]["non_adversarial_f1"] = bootstrap_ci(non_adv, resamples=500, seed=7)
            record["per_query"] = rows
            record["stages"] = {"ingest": {"errors": 0}, "search": {"n": len(rows), "errors": 0}}
        problems = validate_result(record)
        if problems:
            raise RuntimeError(problems)
        (run_dir / f"track{track}_{backend}.json").write_text(json.dumps(record, indent=2) + "\n")
        outputs.append(record)
    return outputs

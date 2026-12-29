#!/usr/bin/env python3
"""Unified Phase 3 driver.

    python benchmarks/phase3/run.py --track 6 --mode smoke --backends thg_pyo3,networkx --estimate-only
    python benchmarks/phase3/run.py --track 6 --mode smoke --backends thg_pyo3,thg_grpc_uds,thg_grpc_tcp,networkx,faiss,bm25_dense
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python" / "evaluation"))

from hypergraph_evaluation.cache import LEDGER, SpendCapExceeded
from hypergraph_evaluation.harness.estimator import estimate, require_estimate_for_full, write_estimate
from hypergraph_evaluation.harness.fingerprint import capture_fingerprint
from hypergraph_evaluation.harness.proxy import require_minilm_parent, start_proxy, stop_proxy
from hypergraph_evaluation.harness.run_order import backends_for_track, backends_full_context_last, order_smoke_tracks
from hypergraph_evaluation.llm import ping_live_models, require_live_keys
from hypergraph_evaluation.tracks.track6 import ALL_BACKENDS as TRACK6_BACKENDS
from hypergraph_evaluation.tracks.track6 import run_track6

COMPETITOR_BACKENDS = {"graphiti", "cognee", "mem0"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--track", default="", help="track id or comma list, e.g. 6 or 1,2,5")
    parser.add_argument("--mode", choices=("smoke", "dev", "full"), default="smoke")
    parser.add_argument("--backends", default="thg_pyo3,hybrid_rag,full_context")
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--i-accept-estimate", action="store_true")
    parser.add_argument("--skip-llm", action="store_true")
    parser.add_argument("--extract-llm", default="openai:gpt-6-luna")
    parser.add_argument("--answer-llm", default="openai:gpt-6-luna")
    parser.add_argument("--judge-llm", default="xai:grok-4.3")
    parser.add_argument("--max-spend-usd", type=float, default=8.00)
    parser.add_argument("--ping-models", action="store_true")
    parser.add_argument("--out", default="")
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    LEDGER.set_max_spend(args.max_spend_usd)
    if args.ping_models:
        require_live_keys(args.extract_llm, args.answer_llm, args.judge_llm)
        print(json.dumps(ping_live_models(args.extract_llm, args.answer_llm, args.judge_llm), indent=2))
        print(json.dumps(LEDGER.snapshot(), indent=2))
        return 0
    if not args.track:
        raise SystemExit("--track is required unless --ping-models is set")
    tracks = order_smoke_tracks([t.strip() for t in args.track.split(",") if t.strip()], args.mode)
    backends = backends_full_context_last([b.strip() for b in args.backends.split(",") if b.strip()])
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(args.out) if args.out else REPO_ROOT / "results" / "phase3" / run_id
    if not run_dir.is_absolute():
        run_dir = REPO_ROOT / run_dir
    backend_slug = "-".join(backends)
    estimate_path = REPO_ROOT / "results" / "phase3" / "estimates" / f"{args.mode}_{'-'.join(tracks)}_{backend_slug}.json"

    if args.estimate_only:
        payload = estimate(
            tracks=tracks,
            backends=backends,
            mode=args.mode,
            model=args.extract_llm,
            judge_model=args.judge_llm,
            skip_llm=args.skip_llm or all(t in {"0", "6"} for t in tracks),
        )
        write_estimate(estimate_path, payload)
        print(json.dumps(payload, indent=2))
        print("breakdown: track role backends calls input_tokens output_tokens gt_272k usd usd_batch")
        for track, roles in (payload.get("breakdown") or {}).items():
            for role, row in roles.items():
                print(
                    f"  {track} {role} backends={row.get('backend_count')} "
                    f"calls={row.get('calls')} input_tokens={row.get('input_tokens')} "
                    f"output_tokens={row.get('output_tokens')} gt_272k={row.get('gt_272k')} "
                    f"usd={row.get('usd')} usd_batch={row.get('usd_batch')}"
                )
        print(
            "totals: "
            f"extract_calls={payload.get('total_extract_calls')} "
            f"answer_calls={payload.get('total_answer_calls')} "
            f"judge_calls={payload.get('total_judge_calls')} "
            f"tokens={payload.get('total_tokens_estimate')} "
            f"corpus_tokens={payload.get('total_corpus_tokens')} "
            f"ram_bytes={payload.get('total_ram_bytes_estimate')} "
            f"usd={payload.get('total_usd_estimate')} "
            f"usd_batch={payload.get('total_usd_batch_estimate')}"
        )
        dedup = payload.get("longmemeval_session_dedup")
        if dedup:
            print(
                "longmemeval_session_dedup: "
                f"sessions={dedup.get('total_sessions')} unique={dedup.get('unique_sessions')} "
                f"tokens={dedup.get('total_tokens')} unique_tokens={dedup.get('unique_tokens')} "
                f"saved_tokens={dedup.get('saved_tokens')}"
            )
        beam = ((payload.get("corpora") or {}).get("3") or {}).get("beam_chat_tokens") or {}
        if beam:
            flags = ((payload.get("corpora") or {}).get("3") or {}).get("beam_chat_gt_272k") or {}
            for chat_id, tokens in beam.items():
                print(f"beam_chat_tokens: chat_id={chat_id} tokens={tokens} gt_272k={bool(flags.get(chat_id))}")
                if int(tokens) > 272_000:
                    print(f"WARNING: BEAM chat {chat_id} exceeds 272K tokens ({tokens})")
        print(f"wrote {estimate_path}")
        return 0

    require_estimate_for_full(args.mode, estimate_path, args.i_accept_estimate)
    if not args.skip_llm and any(t in {"1", "2", "3", "4", "5"} for t in tracks):
        require_live_keys(args.extract_llm, args.answer_llm, args.judge_llm)
        ping = ping_live_models(args.extract_llm, args.answer_llm, args.judge_llm)
        probe = ping.get("cache_probe") or {}
        calls = probe.get("calls") or []
        second_cached = int((calls[1] if len(calls) > 1 else {}).get("cached_tokens") or 0)
        if probe.get("strict_json_schema_zero_hits") or second_cached <= 0:
            print(json.dumps({"cache_probe": probe, "ping": ping}, indent=2, default=str))
            raise SystemExit(
                "explicit cache probe failed under strict json_schema; "
                "refusing to start full_context until cache hits are confirmed"
            )
    capture_fingerprint()
    run_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    summaries = []
    proxy = None
    try:
        if any(backend in COMPETITOR_BACKENDS for backend in backends):
            require_minilm_parent()
            proxy = start_proxy()
        _run_tracks(args, tracks, backends, run_dir, run_id, summaries)
    except SpendCapExceeded as error:
        manifest = {
            "run_id": run_id,
            "tracks": tracks,
            "mode": args.mode,
            "backends": backends,
            "elapsed_secs": round(time.time() - started, 3),
            "summaries": summaries,
            "cost_ledger": LEDGER.snapshot(),
            "status": "spend_cap",
            "reason": str(error),
        }
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps(manifest, indent=2))
        raise SystemExit(str(error)) from error
    finally:
        if proxy is not None:
            stop_proxy()
    manifest = {
        "run_id": run_id,
        "tracks": tracks,
        "mode": args.mode,
        "backends": backends,
        "elapsed_secs": round(time.time() - started, 3),
        "summaries": summaries,
        "cost_ledger": LEDGER.snapshot(),
        "extract_llm": args.extract_llm,
        "answer_llm": args.answer_llm,
        "judge_llm": args.judge_llm,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    print(f"wrote {run_dir}")
    return 0


def _run_tracks(args, tracks, backends, run_dir, run_id, summaries) -> None:
    for track in tracks:
        if track == "6":
            chosen = backends if backends != ["thg_pyo3", "hybrid_rag", "full_context"] else list(TRACK6_BACKENDS[:8])
            records = run_track6(mode=args.mode, backends=chosen, run_dir=run_dir, run_id=run_id, seed=args.seed)
            summaries.extend({"track": "6", "backend": r["backend"], "status": r.get("status"), "metrics": r.get("metrics")} for r in records)
        elif track == "5":
            from hypergraph_evaluation.tracks.track5 import run_track5

            records = run_track5(
                mode=args.mode,
                backends=backends_for_track("5", backends),
                run_dir=run_dir,
                run_id=run_id,
                skip_llm=args.skip_llm,
                extract_llm=args.extract_llm,
                answer_llm=args.answer_llm,
                judge_llm=args.judge_llm,
                seed=args.seed,
            )
            summaries.extend({"track": "5", "backend": r["backend"], "status": r.get("status"), "metrics": r.get("metrics")} for r in records)
        elif track in {"1", "2", "3", "4"}:
            from hypergraph_evaluation.tracks.public import run_public_track

            records = run_public_track(
                track=track,
                mode=args.mode,
                backends=backends,
                run_dir=run_dir,
                run_id=run_id,
                skip_llm=args.skip_llm,
                extract_llm=args.extract_llm,
                answer_llm=args.answer_llm,
                judge_llm=args.judge_llm,
            )
            summaries.extend({"track": track, "backend": r["backend"], "status": r.get("status"), "metrics": r.get("metrics")} for r in records)
        elif track == "0":
            from hypergraph_evaluation.tracks.track0 import run_track0

            records = run_track0(mode=args.mode, run_dir=run_dir, run_id=run_id)
            summaries.extend(records)
        else:
            raise SystemExit(f"unknown track {track}")


if __name__ == "__main__":
    sys.exit(main())

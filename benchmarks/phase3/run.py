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

from hypergraph_evaluation.harness.estimator import estimate, require_estimate_for_full, write_estimate
from hypergraph_evaluation.harness.fingerprint import capture_fingerprint
from hypergraph_evaluation.tracks.track6 import ALL_BACKENDS as TRACK6_BACKENDS
from hypergraph_evaluation.tracks.track6 import run_track6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--track", required=True, help="track id or comma list, e.g. 6 or 1,2,5")
    parser.add_argument("--mode", choices=("smoke", "dev", "full"), default="smoke")
    parser.add_argument("--backends", default="thg_pyo3,hybrid_rag,full_context")
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--i-accept-estimate", action="store_true")
    parser.add_argument("--skip-llm", action="store_true")
    parser.add_argument("--extract-llm", default="openai:gpt-6-luna")
    parser.add_argument("--out", default="")
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tracks = [t.strip() for t in args.track.split(",") if t.strip()]
    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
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
        print(f"wrote {estimate_path}")
        return 0

    require_estimate_for_full(args.mode, estimate_path, args.i_accept_estimate)
    capture_fingerprint()
    run_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    summaries = []
    for track in tracks:
        if track == "6":
            chosen = backends if backends != ["thg_pyo3", "hybrid_rag", "full_context"] else list(TRACK6_BACKENDS[:8])
            records = run_track6(mode=args.mode, backends=chosen, run_dir=run_dir, run_id=run_id, seed=args.seed)
            summaries.extend({"track": "6", "backend": r["backend"], "status": r.get("status"), "metrics": r.get("metrics")} for r in records)
        elif track == "5":
            from hypergraph_evaluation.tracks.track5 import run_track5

            records = run_track5(
                mode=args.mode,
                backends=backends,
                run_dir=run_dir,
                run_id=run_id,
                skip_llm=args.skip_llm,
                extract_llm=args.extract_llm,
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
            )
            summaries.extend({"track": track, "backend": r["backend"], "status": r.get("status"), "metrics": r.get("metrics")} for r in records)
        elif track == "0":
            from hypergraph_evaluation.tracks.track0 import run_track0

            records = run_track0(mode=args.mode, run_dir=run_dir, run_id=run_id)
            summaries.extend(records)
        else:
            raise SystemExit(f"unknown track {track}")
    manifest = {
        "run_id": run_id,
        "tracks": tracks,
        "mode": args.mode,
        "backends": backends,
        "elapsed_secs": round(time.time() - started, 3),
        "summaries": summaries,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    print(f"wrote {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

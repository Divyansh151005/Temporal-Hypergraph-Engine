"""--estimate-only: tokenizer counts, pricing, RAM and wall-clock envelopes. No paid APIs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .pricing import cost_usd, load_pricing, pricing_table_record

# Last measured Kaggle 10M ingest: 3.21 GiB RSS / 10e6 edges ≈ 345 bytes/edge.
# Source: results/extreme_scale (v2.0.0 run). Used only as a RAM envelope.
BYTES_PER_EDGE_MEASURED = 345
LAST_SMOKE_TRACK6_SECS = 8.0


def _token_count(texts: list[str]) -> int:
    try:
        import tiktoken

        enc = tiktoken.get_encoding("o200k_base")
        return sum(len(enc.encode(t, disallowed_special=())) for t in texts)
    except Exception:
        return sum(max(1, len(t.split())) for t in texts)


TRACK_CARDINALITY = {
    "0": {"smoke": {"edges": 200_000}, "dev": {"edges": 1_000_000}, "full": {"edges": 10_000_000}},
    "1": {"smoke": {"conversations": 1, "questions": 20}, "dev": {"conversations": 10, "questions": 1986},
          "full": {"conversations": 10, "questions": 1986}},
    "2": {"smoke": {"questions": 12}, "dev": {"questions": 100}, "full": {"questions": 500}},
    "3": {"smoke": {"chats": 2, "questions": 20}, "dev": {"chats": 10, "questions": 200},
          "full": {"chats": 100, "questions": 2000}},
    "4": {"smoke": {"items": 20}, "dev": {"items": 200}, "full": {"items": 1000}},
    "5": {"smoke": {"scenarios": 5, "questions": 40}, "dev": {"scenarios": 40, "questions": 400},
          "full": {"scenarios": 200, "questions": 3000}},
    "6": {"smoke": {"entities": 400, "facts": 2000, "queries": 40},
          "dev": {"entities": 20_000, "facts": 100_000, "queries": 400},
          "full": {"entities": 100_000, "facts": 500_000, "queries": 1000}},
}

EXTRACTING_BACKENDS = {"thg_pyo3", "thg_grpc_uds", "thg_grpc_tcp", "graphiti", "cognee", "mem0"}
NO_LLM_TRACKS = {"0", "6"}


def estimate(
    *,
    tracks: list[str],
    backends: list[str],
    mode: str,
    model: str,
    texts: list[str] | None = None,
    skip_llm: bool = False,
) -> dict[str, Any]:
    pricing = load_pricing()
    rows = []
    total_usd = 0.0
    for track in tracks:
        card = TRACK_CARDINALITY.get(track, {}).get(mode, {})
        n_questions = int(card.get("questions") or card.get("queries") or card.get("items") or 0)
        n_extract_units = int(
            card.get("conversations") or card.get("scenarios") or card.get("chats") or card.get("questions") or 0
        )
        sample_texts = texts or [f"track {track} placeholder turn {i}" for i in range(max(1, n_extract_units))]
        input_tokens = _token_count(sample_texts)
        # Scale the tokenizer pass from the sample to the configured cardinality.
        if n_extract_units and len(sample_texts) < n_extract_units:
            input_tokens = int(input_tokens * (n_extract_units / max(1, len(sample_texts))))
        extract_out = int(input_tokens * 0.35)
        answer_in = n_questions * 800
        answer_out = n_questions * 64
        judge_in = n_questions * 400
        judge_out = n_questions * 16
        for backend in backends:
            llm = (not skip_llm) and track not in NO_LLM_TRACKS
            extract_calls = n_extract_units if llm and backend in EXTRACTING_BACKENDS else 0
            answer_calls = n_questions if llm else 0
            judge_calls = n_questions if llm else 0
            usd = 0.0
            if extract_calls:
                usd += cost_usd(pricing, model, input_tokens, extract_out)
            if answer_calls:
                usd += cost_usd(pricing, model, answer_in, answer_out)
            if judge_calls:
                usd += cost_usd(pricing, model, judge_in, judge_out)
            ram_bytes = 0
            if track in {"0", "6"}:
                edges = int(card.get("edges") or card.get("facts") or 0)
                ram_bytes = edges * BYTES_PER_EDGE_MEASURED
            wall = LAST_SMOKE_TRACK6_SECS
            if track == "6" and card.get("entities"):
                wall *= max(1.0, card["entities"] / 400)
            rows.append({
                "track": track,
                "backend": backend,
                "mode": mode,
                "extract_calls": extract_calls,
                "answer_calls": answer_calls,
                "judge_calls": judge_calls,
                "input_tokens_estimate": input_tokens if extract_calls else 0,
                "usd_estimate": round(usd, 4),
                "ram_bytes_estimate": ram_bytes,
                "wall_clock_secs_estimate": round(wall, 1),
                "estimate": True,
            })
            total_usd += usd
    return {
        "kind": "phase3_estimate",
        "mode": mode,
        "model": model,
        "pricing": pricing_table_record(pricing),
        "skip_llm": skip_llm,
        "rows": rows,
        "total_usd_estimate": round(total_usd, 4),
        "notes": [
            "Token counts come from a local tiktoken pass (or whitespace fallback).",
            "RAM uses bytes/edge from the last measured Kaggle 10M ingest metadata.",
            "Wall-clock is last smoke timing times a scale factor; labeled estimate.",
            "Re-verify pricing before any paid run.",
        ],
    }


def write_estimate(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def require_estimate_for_full(mode: str, estimate_path: Path, accept: bool) -> None:
    if mode != "full":
        return
    if accept:
        return
    if not estimate_path.exists():
        raise SystemExit(
            "refusing --mode full without a prior --estimate-only artifact; "
            "re-run with --estimate-only or pass --i-accept-estimate"
        )

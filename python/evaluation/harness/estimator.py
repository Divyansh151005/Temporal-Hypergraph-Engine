"""--estimate-only: tokenizer counts, pricing, RAM and wall-clock envelopes. No paid APIs."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from .pricing import cost_usd, load_pricing, pricing_table_record

REPO_ROOT = Path(__file__).resolve().parents[3]
CACHE = REPO_ROOT / ".cache" / "phase3-datasets"
EVAL_ROOT = Path(__file__).resolve().parents[1]
if str(EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(EVAL_ROOT))

# Last measured Kaggle 10M ingest: 3.21 GiB RSS / 10e6 edges ≈ 345 bytes/edge.
# Source: results/extreme_scale (v2.0.0 run). Used only as a RAM envelope.
BYTES_PER_EDGE_MEASURED = 345
LAST_SMOKE_TRACK6_SECS = 8.0
DEFAULT_JUDGE_MODEL = "anthropic:claude-haiku-5-5"
LUNA_LONG_CONTEXT = 272_000
ANSWER_IN_PER_Q = 800
ANSWER_OUT_PER_Q = 64
JUDGE_IN_PER_Q = 400
JUDGE_OUT_PER_Q = 16
EXTRACT_OUT_RATIO = 0.35


def _token_count(texts: list[str]) -> int:
    import tiktoken

    enc = tiktoken.get_encoding("o200k_base")
    return sum(len(enc.encode(t, disallowed_special=())) for t in texts)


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


def _flatten_text(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, dict):
        texts: list[str] = []
        for key in ("text", "content", "question", "answer", "gold"):
            if key in value:
                texts.extend(_flatten_text(value[key]))
        if texts:
            return texts
        for nested in value.values():
            texts.extend(_flatten_text(nested))
        return texts
    if isinstance(value, (list, tuple)):
        texts = []
        for item in value:
            texts.extend(_flatten_text(item))
        return texts
    return [str(value)]


def _blob_hash(texts: list[str]) -> str:
    return hashlib.sha256("\n".join(texts).encode()).hexdigest()


def extract_units_from_items(track: str, items: list[dict[str, Any]]) -> list[int]:
    """Token counts for unique extract units. Shared conversations/sessions/contexts count once."""
    if track == "2":
        from hypergraph_evaluation.datasets.longmemeval import session_hash, session_texts

        seen: dict[str, int] = {}
        for item in items:
            for session in item.get("haystack_sessions") or item.get("sessions") or []:
                digest = session_hash(session)
                if digest not in seen:
                    seen[digest] = _token_count(session_texts(session))
        return list(seen.values())
    if track == "4":
        seen_ctx: dict[str, int] = {}
        for item in items:
            bits = _flatten_text(item.get("context"))
            if not bits:
                continue
            key = _blob_hash(bits)
            if key not in seen_ctx:
                seen_ctx[key] = _token_count(bits)
        return list(seen_ctx.values())
    if track == "5":
        units = []
        for item in items:
            bits = _flatten_text(item.get("turns") or item.get("text"))
            units.append(_token_count(bits) if bits else 0)
        return units
    seen_ids: set[str] = set()
    units = []
    for item in items:
        key = str(item.get("conversation_id") or item.get("chat_id") or item.get("id"))
        if key in seen_ids:
            continue
        seen_ids.add(key)
        bits = _flatten_text(item.get("turns")) + _flatten_text(item.get("context"))
        units.append(_token_count(bits) if bits else 0)
    return units


def collect_track_corpus(track: str, mode: str) -> dict[str, Any]:
    """Load downloaded Track 1–4 corpora or generated Track 5 sessions. No LLM calls."""
    if track == "5":
        from hypergraph_evaluation.track5.generate import generate_corpus

        corpus = generate_corpus(mode if mode in {"smoke", "dev", "full"} else "smoke")
        texts = []
        scenario_items = []
        for scenario in corpus["scenarios"]:
            turns = scenario.get("turns") or []
            texts.extend(str(turn.get("text") or "") for turn in turns)
            scenario_items.append({"id": scenario.get("id"), "turns": turns})
        for question in corpus["questions"]:
            texts.append(str(question.get("text") or ""))
        extract_unit_tokens = extract_units_from_items("5", scenario_items)
        return {
            "source": "generated",
            "n_extract_units": len(extract_unit_tokens),
            "n_questions": len(corpus["questions"]),
            "texts": texts,
            "extract_unit_tokens": extract_unit_tokens,
        }
    loaders = {
        "1": ("locomo10.json", "hypergraph_evaluation.datasets.locomo", "load_locomo"),
        "2": ("longmemeval_s_cleaned.json", "hypergraph_evaluation.datasets.longmemeval", "load_longmemeval"),
        "3": ("beam.json", "hypergraph_evaluation.datasets.beam", "load_beam"),
        "4": ("memoryagentbench.json", "hypergraph_evaluation.datasets.mabench", "load_mabench"),
    }
    if track not in loaders:
        return {"source": "none", "n_extract_units": 0, "n_questions": 0, "texts": []}
    filename, module_name, loader_name = loaders[track]
    path = CACHE / filename
    if not path.exists():
        return {"source": "missing", "path": str(path), "n_extract_units": 0, "n_questions": 0, "texts": []}
    module = __import__(module_name, fromlist=[loader_name])
    loaded = getattr(module, loader_name)(path, split=mode)
    items = loaded.get("items") or []
    texts: list[str] = []
    seen_corpora: set[str] = set()
    for item in items:
        corpus_bits = (
            _flatten_text(item.get("turns"))
            + _flatten_text(item.get("haystack_sessions"))
            + _flatten_text(item.get("context"))
        )
        corpus_key = _blob_hash(corpus_bits) if corpus_bits else ""
        if corpus_key and corpus_key not in seen_corpora:
            seen_corpora.add(corpus_key)
            texts.extend(corpus_bits)
        elif not corpus_key:
            texts.extend(corpus_bits)
        texts.extend(_flatten_text(item.get("question")))
        texts.extend(_flatten_text(item.get("gold")))
    extract_unit_tokens = extract_units_from_items(track, items)
    payload = {
        "source": str(path),
        "n_extract_units": len(extract_unit_tokens),
        "n_questions": len(items),
        "texts": texts,
        "n_items": loaded.get("n_items", len(items)),
        "extract_unit_tokens": extract_unit_tokens,
    }
    if track == "2":
        from hypergraph_evaluation.datasets.longmemeval import session_dedup_stats

        payload["session_dedup"] = session_dedup_stats(path)
        payload["split_unique_sessions"] = len(extract_unit_tokens)
        payload["split_unique_session_tokens"] = sum(extract_unit_tokens)
    return payload


def _bill_units(pricing: dict[str, Any], model: str, units: list[tuple[int, int]]) -> tuple[float, float, int]:
    usd = 0.0
    usd_batch = 0.0
    long_calls = 0
    threshold = int(((pricing.get("models") or {}).get(model) or {}).get("long_context_threshold_tokens") or 0)
    for prompt, completion in units:
        usd += cost_usd(pricing, model, prompt, completion)
        usd_batch += cost_usd(pricing, model, prompt, completion, batch=True)
        if threshold and prompt > threshold:
            long_calls += 1
        elif prompt > LUNA_LONG_CONTEXT:
            long_calls += 1
    return usd, usd_batch, long_calls


def _empty_role() -> dict[str, Any]:
    return {
        "backend_count": 0,
        "calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "gt_272k": 0,
        "usd": 0.0,
        "usd_batch": 0.0,
    }


def estimate(
    *,
    tracks: list[str],
    backends: list[str],
    mode: str,
    model: str,
    texts: list[str] | None = None,
    skip_llm: bool = False,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    extract_unit_tokens: list[int] | None = None,
    n_questions: int | None = None,
) -> dict[str, Any]:
    pricing = load_pricing()
    rows = []
    total_usd = 0.0
    total_usd_batch = 0.0
    total_extract = 0
    total_answer = 0
    total_judge = 0
    total_tokens = 0
    total_ram = 0
    total_corpus_tokens = 0
    corpora = {}
    breakdown: dict[str, dict[str, dict[str, Any]]] = {}
    for track in tracks:
        card = TRACK_CARDINALITY.get(track, {}).get(mode, {})
        corpus = None if texts is not None else collect_track_corpus(track, mode)
        if corpus is not None:
            corpora[track] = {k: v for k, v in corpus.items() if k != "texts"}
        questions = int(
            n_questions
            if n_questions is not None
            else (
                (corpus or {}).get("n_questions")
                or card.get("questions")
                or card.get("queries")
                or card.get("items")
                or 0
            )
        )
        sample_texts = texts if texts is not None else (corpus or {}).get("texts") or []
        used_placeholder = False
        extract_units = list(
            extract_unit_tokens
            if extract_unit_tokens is not None
            else ((corpus or {}).get("extract_unit_tokens") or [])
        )
        n_extract_units = len(extract_units) or int(
            (corpus or {}).get("n_extract_units")
            or card.get("conversations")
            or card.get("scenarios")
            or card.get("chats")
            or card.get("questions")
            or 0
        )
        if not sample_texts:
            sample_texts = [f"track {track} placeholder turn {i}" for i in range(max(1, n_extract_units))]
            used_placeholder = True
        input_tokens = _token_count(sample_texts)
        if used_placeholder and n_extract_units and len(sample_texts) < n_extract_units:
            input_tokens = int(input_tokens * (n_extract_units / max(1, len(sample_texts))))
        if not extract_units and n_extract_units:
            per = max(1, input_tokens // max(1, n_extract_units))
            extract_units = [per] * n_extract_units
        extract_in = sum(extract_units)
        extract_out = sum(int(unit * EXTRACT_OUT_RATIO) for unit in extract_units)
        total_corpus_tokens += input_tokens
        track_roles = {role: _empty_role() for role in ("extract", "answer", "judge")}
        extracting = [b for b in backends if b in EXTRACTING_BACKENDS]
        answering = list(backends)
        for backend in backends:
            llm = (not skip_llm) and track not in NO_LLM_TRACKS
            extract_calls = len(extract_units) if llm and backend in EXTRACTING_BACKENDS else 0
            answer_calls = questions if llm else 0
            judge_calls = questions if llm else 0
            usd = 0.0
            usd_batch = 0.0
            token_total = 0
            extract_usd = 0.0
            extract_usd_batch = 0.0
            extract_long = 0
            answer_usd = 0.0
            answer_usd_batch = 0.0
            judge_usd = 0.0
            judge_usd_batch = 0.0
            billed_extract_in = 0
            billed_extract_out = 0
            if extract_calls:
                units = [(unit, int(unit * EXTRACT_OUT_RATIO)) for unit in extract_units]
                extract_usd, extract_usd_batch, extract_long = _bill_units(pricing, model, units)
                billed_extract_in = extract_in
                billed_extract_out = extract_out
                usd += extract_usd
                usd_batch += extract_usd_batch
                token_total += billed_extract_in + billed_extract_out
            if answer_calls:
                answer_units = [(ANSWER_IN_PER_Q, ANSWER_OUT_PER_Q)] * answer_calls
                answer_usd, answer_usd_batch, _answer_long = _bill_units(pricing, model, answer_units)
                usd += answer_usd
                usd_batch += answer_usd_batch
                token_total += answer_calls * (ANSWER_IN_PER_Q + ANSWER_OUT_PER_Q)
            if judge_calls:
                judge_units = [(JUDGE_IN_PER_Q, JUDGE_OUT_PER_Q)] * judge_calls
                judge_usd, judge_usd_batch, _judge_long = _bill_units(pricing, judge_model, judge_units)
                usd += judge_usd
                usd_batch += judge_usd_batch
                token_total += judge_calls * (JUDGE_IN_PER_Q + JUDGE_OUT_PER_Q)
            ram_bytes = 0
            if track in {"0", "6"}:
                edges = int(card.get("edges") or card.get("facts") or 0)
                ram_bytes = edges * BYTES_PER_EDGE_MEASURED
            else:
                ram_bytes = max(input_tokens, 1) * 4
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
                "input_tokens_estimate": input_tokens,
                "extract_input_tokens_estimate": billed_extract_in,
                "extract_output_tokens_estimate": billed_extract_out,
                "extract_gt_272k": extract_long,
                "answer_input_tokens_estimate": answer_calls * ANSWER_IN_PER_Q,
                "answer_output_tokens_estimate": answer_calls * ANSWER_OUT_PER_Q,
                "judge_input_tokens_estimate": judge_calls * JUDGE_IN_PER_Q,
                "judge_output_tokens_estimate": judge_calls * JUDGE_OUT_PER_Q,
                "token_total_estimate": token_total,
                "usd_estimate": round(usd, 4),
                "usd_batch_estimate": round(usd_batch, 4),
                "extract_usd": round(extract_usd, 6),
                "answer_usd": round(answer_usd, 6),
                "judge_billed_usd": round(judge_usd, 6),
                "ram_bytes_estimate": ram_bytes,
                "wall_clock_secs_estimate": round(wall, 1),
                "corpus_source": (corpus or {}).get("source") if corpus is not None else "caller",
                "placeholder_tokens": used_placeholder,
                "estimate": True,
            })
            if extract_calls:
                bucket = track_roles["extract"]
                bucket["backend_count"] = len(extracting)
                bucket["calls"] += extract_calls
                bucket["input_tokens"] += billed_extract_in
                bucket["output_tokens"] += billed_extract_out
                bucket["gt_272k"] += extract_long
                bucket["usd"] += extract_usd
                bucket["usd_batch"] += extract_usd_batch
            if answer_calls:
                bucket = track_roles["answer"]
                bucket["backend_count"] = len(answering)
                bucket["calls"] += answer_calls
                bucket["input_tokens"] += answer_calls * ANSWER_IN_PER_Q
                bucket["output_tokens"] += answer_calls * ANSWER_OUT_PER_Q
                bucket["usd"] += answer_usd
                bucket["usd_batch"] += answer_usd_batch
            if judge_calls:
                bucket = track_roles["judge"]
                bucket["backend_count"] = len(answering)
                bucket["calls"] += judge_calls
                bucket["input_tokens"] += judge_calls * JUDGE_IN_PER_Q
                bucket["output_tokens"] += judge_calls * JUDGE_OUT_PER_Q
                bucket["usd"] += judge_usd
                bucket["usd_batch"] += judge_usd_batch
            total_usd += usd
            total_usd_batch += usd_batch
            total_extract += extract_calls
            total_answer += answer_calls
            total_judge += judge_calls
            total_tokens += token_total
            if backend == backends[0]:
                total_ram += ram_bytes
        breakdown[track] = {
            role: {
                **vals,
                "usd": round(float(vals["usd"]), 4),
                "usd_batch": round(float(vals["usd_batch"]), 4),
            }
            for role, vals in track_roles.items()
        }
    return {
        "kind": "phase3_estimate",
        "mode": mode,
        "model": model,
        "judge_model": judge_model,
        "pricing": pricing_table_record(pricing),
        "skip_llm": skip_llm,
        "tokenizer": "o200k_base",
        "rows": rows,
        "corpora": corpora,
        "breakdown": breakdown,
        "total_extract_calls": total_extract,
        "total_answer_calls": total_answer,
        "total_judge_calls": total_judge,
        "total_tokens_estimate": total_tokens,
        "total_corpus_tokens": total_corpus_tokens,
        "total_ram_bytes_estimate": total_ram,
        "total_usd_estimate": round(total_usd, 4),
        "total_usd_batch_estimate": round(total_usd_batch, 4),
        "longmemeval_session_dedup": (corpora.get("2") or {}).get("session_dedup"),
        "notes": [
            "Token counts come from a local tiktoken o200k_base pass over downloaded or generated corpora.",
            "Call counts and USD totals assume every listed backend is run.",
            "Extract units are unique conversations, LongMemEval sessions, or shared contexts; repeated questions do not re-bill the same corpus.",
            "Extract/answer USD uses openai:gpt-6-luna Standard rates; Batch is 50% of Standard.",
            "Judge USD uses anthropic:claude-haiku-5-5. Override the live judge with JUDGE_LLM=groq:... or a local vLLM openai:... endpoint.",
            "Prompts above 272K input tokens use gpt-6-luna long-context multipliers; Haiku prompts above 100K use 5x rates.",
            "RAM uses bytes/edge from the last measured Kaggle 10M ingest metadata, or 4 bytes per corpus token.",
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

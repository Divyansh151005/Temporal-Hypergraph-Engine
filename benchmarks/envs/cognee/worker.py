#!/usr/bin/env python3
"""Isolated Cognee worker. Never installed into the main .venv."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time

os.environ.setdefault("ENABLE_BACKEND_ACCESS_CONTROL", "false")
os.environ.setdefault("CACHING", "false")
os.environ.setdefault("COGNEE_LOG_LEVEL", "ERROR")

STATE: dict = {"calls": 0, "tokens": 0, "units": 0, "dataset": "phase3"}
_RPC_OUT = sys.stdout


def _silence_library_stdout() -> None:
    sys.stdout = sys.stderr


def _proxy_url() -> str:
    url = (os.environ.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_API_BASE") or "").strip()
    if not url:
        raise RuntimeError("OPENAI_BASE_URL metering proxy is required")
    return url.rstrip("/")


def _dummy_key() -> str:
    return os.environ.get("OPENAI_API_KEY") or "dummy"


def _dated_text(turn: dict) -> str:
    text = str(turn.get("text") or "")
    date = (turn.get("metadata") or {}).get("session_date") or turn.get("session_date")
    if date:
        return f"[Session Date: {date}]\n{text}"
    return text


def self_test() -> dict:
    _silence_library_stdout()
    try:
        import cognee  # noqa: F401
    except Exception as error:  # noqa: BLE001
        return {"status": "not_run", "reason": f"cognee import failed: {error}"}
    return {"status": "ok", "backend": "cognee"}


async def _reset(storage_dir: str) -> dict:
    import cognee

    proxy = _proxy_url()
    dummy = _dummy_key()
    os.environ["LLM_PROVIDER"] = "openai"
    os.environ["LLM_ENDPOINT"] = proxy
    os.environ["LLM_API_KEY"] = dummy
    os.environ["LLM_MODEL"] = "gpt-6-luna"
    os.environ["GRAPH_EXTRACTION_REASONING_EFFORT"] = "none"
    # openai_compatible talks to the localhost proxy with the OpenAI SDK.
    # provider=openai routes MiniLM through LiteLLM, which rejects unprefixed model ids.
    os.environ["EMBEDDING_PROVIDER"] = "openai_compatible"
    # Proxy base_url already ends with /v1; Cognee's OpenAI SDK client appends /embeddings.
    os.environ["EMBEDDING_ENDPOINT"] = proxy
    os.environ["EMBEDDING_API_KEY"] = dummy
    os.environ["EMBEDDING_MODEL"] = "all-MiniLM-L6-v2"
    os.environ["EMBEDDING_DIMENSIONS"] = "384"
    os.environ["OPENAI_BASE_URL"] = proxy
    cognee.config.data_root_directory(storage_dir)
    cognee.config.system_root_directory(storage_dir)
    cognee.config.set_llm_provider("openai")
    cognee.config.set_llm_endpoint(proxy)
    cognee.config.set_llm_api_key(dummy)
    cognee.config.set_llm_model("gpt-6-luna")
    cognee.config.set_embedding_provider("openai_compatible")
    cognee.config.set_embedding_endpoint(proxy)
    cognee.config.set_embedding_api_key(dummy)
    cognee.config.set_embedding_model("all-MiniLM-L6-v2")
    cognee.config.set_embedding_dimensions(384)
    await cognee.prune.prune_data()
    await cognee.prune.prune_system(graph=True, vector=True, metadata=True, cache=True)
    STATE.update({"calls": 0, "tokens": 0, "units": 0, "storage_dir": storage_dir})
    return {"status": "ok"}


async def _ingest_turns(turns: list[dict]) -> dict:
    import cognee

    start = time.perf_counter_ns()
    tokens = 0
    texts = []
    for turn in turns:
        text = _dated_text(turn)
        tokens += max(1, len(text.split()))
        texts.append(text)
        STATE["units"] += 1
    if texts:
        await cognee.add(texts, dataset_name=STATE["dataset"])
        await cognee.cognify(datasets=[STATE["dataset"]])
    STATE["tokens"] += tokens
    return {
        "status": "ok",
        "tokens": tokens,
        "calls": 0,
        "cost_usd": 0.0,
        "n_units": len(turns),
        "latency_ns": time.perf_counter_ns() - start,
    }


async def _search(query: str, top_k: int) -> dict:
    import cognee

    start = time.perf_counter_ns()
    raw = await cognee.search(query, datasets=[STATE["dataset"]])
    contexts = []
    for row in list(raw or [])[:top_k]:
        if isinstance(row, dict):
            text = str(row.get("text") or row.get("content") or row)
        else:
            text = str(row)
        contexts.append({"text": text, "score": 0.0, "source_ids": []})
    return {
        "status": "ok",
        "contexts": contexts,
        "tokens": sum(max(1, len(c["text"].split())) for c in contexts),
        "latency_ns": time.perf_counter_ns() - start,
    }


async def _handle(request: dict) -> dict:
    op = request.get("op")
    if op == "reset":
        return await _reset(str(request.get("storage_dir") or "."))
    if op == "ingest_turn":
        return await _ingest_turns([request.get("turn") or {}])
    if op == "ingest_batch":
        return await _ingest_turns(list(request.get("turns") or []))
    if op == "search":
        return await _search(str(request.get("query") or ""), int(request.get("top_k") or 8))
    if op == "stats":
        return {
            "status": "ok",
            "calls": 0,
            "cost_usd": 0.0,
            "extras": {"extract_calls": 0, "n_units": STATE["units"], "metering": "proxy"},
        }
    if op == "close":
        return {"status": "ok"}
    return {"status": "error", "reason": f"unknown op {op}"}


def serve() -> int:
    _silence_library_stdout()
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            reply = loop.run_until_complete(_handle(json.loads(line)))
        except Exception as error:  # noqa: BLE001
            reply = {"status": "error", "reason": f"{type(error).__name__}: {error}"}
        print(json.dumps(reply), file=_RPC_OUT, flush=True)
        if json.loads(line).get("op") == "close":
            break
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--request")
    args = parser.parse_args()
    if args.self_test:
        payload = self_test()
        print(json.dumps(payload), file=_RPC_OUT)
        return 0 if payload.get("status") == "ok" else 2
    if args.serve:
        return serve()
    print(json.dumps({"status": "not_run", "reason": "use --serve for live Cognee ingest/search"}))
    return 2


if __name__ == "__main__":
    sys.exit(main())

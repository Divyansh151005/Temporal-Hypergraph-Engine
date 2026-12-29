#!/usr/bin/env python3
"""Isolated Mem0 worker. Never installed into the main .venv."""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time

os.environ["MEM0_TELEMETRY"] = "false"

STATE: dict = {"memory": None, "calls": 0, "tokens": 0, "units": 0}
SEARCH_THRESHOLD = 0.1
SEARCH_RERANK = False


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
    try:
        import mem0  # noqa: F401
    except Exception as error:  # noqa: BLE001
        return {"status": "not_run", "reason": f"mem0 import failed: {error}"}
    return {"status": "ok", "backend": "mem0"}


def _close_memory() -> None:
    memory = STATE.get("memory")
    if memory is None:
        return
    for name in ("close", "reset"):
        closer = getattr(memory, name, None)
        if callable(closer) and name == "close":
            try:
                closer()
            except Exception:
                pass
    STATE["memory"] = None
    gc.collect()


def _wipe_storage(storage_dir: str) -> None:
    path = os.path.abspath(storage_dir)
    if os.path.isdir(path):
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)


def _reset(storage_dir: str) -> dict:
    from mem0 import Memory

    proxy = _proxy_url()
    dummy = _dummy_key()
    os.environ["MEM0_TELEMETRY"] = "false"
    os.environ["OPENAI_BASE_URL"] = proxy
    os.environ["OPENAI_API_KEY"] = dummy
    _close_memory()
    _wipe_storage(storage_dir)
    config = {
        "history_db_path": os.path.join(storage_dir, "history.db"),
        "llm": {
            "provider": "openai",
            "config": {
                "model": "gpt-6-luna",
                "api_key": dummy,
                "openai_base_url": proxy,
                "reasoning_effort": "none",
                "temperature": 0.0,
            },
        },
        "embedder": {
            "provider": "openai",
            "config": {
                "api_key": dummy,
                "openai_base_url": proxy,
                "model": "all-MiniLM-L6-v2",
                "embedding_dims": 384,
            },
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "path": storage_dir,
                "on_disk": True,
                "embedding_model_dims": 384,
            },
        },
    }
    STATE["memory"] = Memory.from_config(config)
    STATE.update({"calls": 0, "tokens": 0, "units": 0, "storage_dir": storage_dir})
    return {"status": "ok"}


def _ingest_turns(turns: list[dict]) -> dict:
    memory = STATE["memory"]
    start = time.perf_counter_ns()
    tokens = 0
    for turn in turns:
        text = _dated_text(turn)
        tokens += max(1, len(text.split()))
        memory.add(text, user_id="phase3")
        STATE["units"] += 1
    STATE["tokens"] += tokens
    return {
        "status": "ok",
        "tokens": tokens,
        "calls": 0,
        "cost_usd": 0.0,
        "n_units": len(turns),
        "latency_ns": time.perf_counter_ns() - start,
    }


def _search(query: str, top_k: int) -> dict:
    start = time.perf_counter_ns()
    raw = STATE["memory"].search(
        query,
        top_k=top_k,
        filters={"user_id": "phase3"},
        threshold=SEARCH_THRESHOLD,
        rerank=SEARCH_RERANK,
    )
    rows = raw.get("results") if isinstance(raw, dict) else raw
    contexts = []
    for row in rows or []:
        if isinstance(row, dict):
            text = str(row.get("memory") or row.get("text") or "")
            score = float(row.get("score") or 0.0)
        else:
            text, score = str(row), 0.0
        contexts.append({"text": text, "score": score, "source_ids": []})
    return {
        "status": "ok",
        "contexts": contexts,
        "tokens": sum(max(1, len(c["text"].split())) for c in contexts),
        "latency_ns": time.perf_counter_ns() - start,
    }


def _handle(request: dict) -> dict:
    op = request.get("op")
    if op == "reset":
        return _reset(str(request.get("storage_dir") or "."))
    if op == "ingest_turn":
        return _ingest_turns([request.get("turn") or {}])
    if op == "ingest_batch":
        return _ingest_turns(list(request.get("turns") or []))
    if op == "search":
        return _search(str(request.get("query") or ""), int(request.get("top_k") or 8))
    if op == "stats":
        return {
            "status": "ok",
            "calls": 0,
            "cost_usd": 0.0,
            "extras": {
                "extract_calls": 0,
                "n_units": STATE["units"],
                "metering": "proxy",
                "threshold": SEARCH_THRESHOLD,
                "rerank": SEARCH_RERANK,
                "add_mode": "ADD-only",
                "mem0_oss": "2.2.1",
            },
        }
    if op == "close":
        _close_memory()
        return {"status": "ok"}
    return {"status": "error", "reason": f"unknown op {op}"}


def serve() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            reply = _handle(json.loads(line))
        except Exception as error:  # noqa: BLE001
            reply = {"status": "error", "reason": f"{type(error).__name__}: {error}"}
        print(json.dumps(reply), flush=True)
        if json.loads(line).get("op") == "close":
            break
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--request")
    args = parser.parse_args()
    payload = self_test() if args.self_test else None
    if args.self_test:
        print(json.dumps(payload))
        return 0 if payload.get("status") == "ok" else 2
    if args.serve:
        return serve()
    print(json.dumps({"status": "not_run", "reason": "use --serve for live Mem0 ingest/search"}))
    return 2


if __name__ == "__main__":
    sys.exit(main())

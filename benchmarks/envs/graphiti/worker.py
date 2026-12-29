#!/usr/bin/env python3
"""Isolated Graphiti worker. Never installed into the main .venv."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone

STATE: dict = {"graphiti": None, "calls": 0, "tokens": 0, "units": 0}


def _proxy_url() -> str:
    url = (os.environ.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_API_BASE") or "").strip()
    if not url:
        raise RuntimeError("OPENAI_BASE_URL metering proxy is required")
    return url.rstrip("/")


def _dummy_key() -> str:
    return os.environ.get("OPENAI_API_KEY") or "dummy"


def _parse_datetime(value: str) -> datetime | None:
    text = value.strip()
    if not text:
        return None
    if text.isdigit():
        ts = int(text)
        if ts > 10_000:
            return datetime.fromtimestamp(ts, tz=timezone.utc)
        return datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=ts)
    for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            parsed = datetime.strptime(text.replace("Z", "+0000") if fmt.endswith("%z") else text, fmt)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.astimezone(timezone.utc)
        except ValueError:
            continue
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except ValueError:
        return None


def _reference_time(turn: dict) -> datetime:
    metadata = turn.get("metadata") or {}
    session_date = metadata.get("session_date") or turn.get("session_date")
    if session_date:
        parsed = _parse_datetime(str(session_date))
        if parsed is not None:
            return parsed
    ts = int(turn.get("timestamp") or 0)
    if ts > 10_000:
        return datetime.fromtimestamp(ts, tz=timezone.utc)
    return datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=max(ts, 0))


async def _self_test_async() -> dict:
    try:
        import graphiti_core  # noqa: F401
        from graphiti_core import Graphiti
        from graphiti_core.driver.relate_driver import RelateDriver
    except Exception as error:  # noqa: BLE001
        return {"status": "not_run", "reason": f"graphiti_core import failed: {error}"}
    os.environ.setdefault("OPENAI_API_KEY", "unused")
    graphiti = None
    try:
        graphiti = Graphiti(graph_driver=RelateDriver(":memory:"))
        await graphiti.build_indices_and_constraints()
        results = await graphiti.search("governor", group_ids=["demo"], search_methods=["bm25"])
        n_edges = len(getattr(results, "edges", []) or [])
    except Exception as error:  # noqa: BLE001
        return {"status": "not_run", "reason": f"RelateDriver Graphiti self-test failed: {error}"}
    finally:
        if graphiti is not None:
            await graphiti.close()
    return {
        "status": "ok",
        "backend": "graphiti",
        "driver": "RelateDriver",
        "indices_built": True,
        "bm25_edges": n_edges,
    }


def self_test() -> dict:
    return asyncio.run(_self_test_async())


async def _reset(storage_dir: str) -> dict:
    from graphiti_core import Graphiti
    from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
    from graphiti_core.driver.relate_driver import RelateDriver
    from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
    from graphiti_core.llm_client import LLMRuntime, LLMTransport
    from graphiti_core.llm_client.config import LLMConfig
    from graphiti_core.llm_client.openai_client import OpenAIClient

    if STATE["graphiti"] is not None:
        await STATE["graphiti"].close()
    proxy = _proxy_url()
    dummy = _dummy_key()
    cfg = LLMConfig(api_key=dummy, base_url=proxy, model="gpt-6-luna", small_model="gpt-6-luna")
    llm_runtime = LLMRuntime(model=LLMTransport(OpenAIClient(config=cfg, reasoning="none")).model("gpt-6-luna"))
    embedder = OpenAIEmbedder(
        config=OpenAIEmbedderConfig(
            embedding_model="all-MiniLM-L6-v2",
            embedding_dim=384,
            api_key=dummy,
            base_url=proxy,
        )
    )
    graphiti = Graphiti(
        graph_driver=RelateDriver(":memory:"),
        llm_runtime=llm_runtime,
        embedder=embedder,
        cross_encoder=OpenAIRerankerClient(config=cfg),
    )
    await graphiti.build_indices_and_constraints()
    STATE.update({"graphiti": graphiti, "calls": 0, "tokens": 0, "units": 0, "storage_dir": storage_dir})
    return {"status": "ok"}


async def _ingest_turns(turns: list[dict]) -> dict:
    graphiti = STATE["graphiti"]
    start = time.perf_counter_ns()
    tokens = 0
    for turn in turns:
        body = str(turn.get("text") or "")
        tokens += max(1, len(body.split()))
        await graphiti.add_episode(
            name=str(turn.get("turn_id") or "turn"),
            episode_body=body,
            source_description="phase3",
            reference_time=_reference_time(turn),
            group_id="phase3",
        )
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


async def _search(query: str, top_k: int) -> dict:
    graphiti = STATE["graphiti"]
    start = time.perf_counter_ns()
    results = await graphiti.search(query, group_ids=["phase3"], limit=top_k)
    edges = list(getattr(results, "edges", []) or [])
    contexts = []
    for edge in edges[:top_k]:
        text = str(getattr(edge, "fact", None) or getattr(edge, "name", "") or edge)
        contexts.append({"text": text, "score": float(getattr(edge, "score", 0.0) or 0.0), "source_ids": []})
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
        if STATE["graphiti"] is not None:
            await STATE["graphiti"].close()
            STATE["graphiti"] = None
        return {"status": "ok"}
    return {"status": "error", "reason": f"unknown op {op}"}


def serve() -> int:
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
        print(json.dumps(reply), flush=True)
        if reply.get("status") == "ok" and json.loads(line).get("op") == "close":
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
        print(json.dumps(payload))
        return 0 if payload["status"] == "ok" else 2
    if args.serve:
        return serve()
    if args.request:
        print(json.dumps({"status": "not_run", "reason": "use --serve for live Graphiti ingest/search"}))
        return 2
    parser.error("need --self-test, --serve, or --request")
    return 2


if __name__ == "__main__":
    sys.exit(main())

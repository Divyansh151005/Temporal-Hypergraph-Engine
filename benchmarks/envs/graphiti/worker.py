#!/usr/bin/env python3
"""Isolated Graphiti worker. Never installed into the main .venv."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys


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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--request")
    args = parser.parse_args()
    if args.self_test:
        payload = self_test()
        print(json.dumps(payload))
        return 0 if payload["status"] == "ok" else 2
    if args.request:
        print(json.dumps({"status": "not_run", "reason": "Graphiti worker is isolated; install benchmarks/envs/graphiti"}))
        return 2
    parser.error("need --self-test or --request")
    return 2


if __name__ == "__main__":
    sys.exit(main())

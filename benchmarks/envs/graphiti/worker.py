#!/usr/bin/env python3
"""Isolated Graphiti worker. Never installed into the main .venv."""

from __future__ import annotations

import argparse
import json
import sys


def self_test() -> dict:
    try:
        import graphiti_core  # noqa: F401
    except Exception as error:  # noqa: BLE001
        return {"status": "not_run", "reason": f"graphiti_core import failed: {error}"}
    return {"status": "ok", "backend": "graphiti"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--request")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test()))
        return 0 if self_test()["status"] == "ok" else 2
    if args.request:
        print(json.dumps({"status": "not_run", "reason": "Graphiti worker is isolated; install benchmarks/envs/graphiti"}))
        return 2
    parser.error("need --self-test or --request")
    return 2


if __name__ == "__main__":
    sys.exit(main())

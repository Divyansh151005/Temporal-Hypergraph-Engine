#!/usr/bin/env python3
"""Isolated Cognee worker. Never installed into the main .venv."""

from __future__ import annotations

import argparse
import json
import sys


def self_test() -> dict:
    try:
        import cognee  # noqa: F401
    except Exception as error:  # noqa: BLE001
        return {"status": "not_run", "reason": f"cognee import failed: {error}"}
    return {"status": "ok", "backend": "cognee"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--request")
    args = parser.parse_args()
    payload = self_test() if args.self_test else {"status": "not_run", "reason": "isolated worker"}
    print(json.dumps(payload))
    return 0 if payload.get("status") == "ok" else 2


if __name__ == "__main__":
    sys.exit(main())

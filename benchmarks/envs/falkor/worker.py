#!/usr/bin/env python3
"""Isolated Falkor / falkordblite Track 6 worker. Requires Python >= 3.12."""

from __future__ import annotations

import argparse
import json
import sys


def self_test() -> dict:
    if sys.version_info < (3, 12):
        return {"status": "not_run", "reason": f"Python {sys.version.split()[0]} < 3.12"}
    try:
        import falkordblite  # noqa: F401
    except Exception as error:  # noqa: BLE001
        try:
            import redis  # noqa: F401
        except Exception:
            return {"status": "not_run", "reason": f"falkordblite import failed: {error}"}
        return {"status": "not_run", "reason": f"falkordblite import failed: {error}"}
    return {"status": "ok", "backend": "falkor"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--request")
    args = parser.parse_args()
    payload = self_test() if args.self_test else {"status": "not_run", "reason": "send --self-test"}
    print(json.dumps(payload))
    return 0 if payload.get("status") == "ok" else 2


if __name__ == "__main__":
    sys.exit(main())

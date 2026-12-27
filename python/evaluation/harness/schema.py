"""Phase 3 result JSON schema and validation."""

from __future__ import annotations

import hashlib
import json
from typing import Any

SCHEMA_VERSION = "phase3.v1"

REQUIRED_KEYS = (
    "schema_version",
    "run_id",
    "track",
    "backend",
    "mode",
    "oracle",
    "storage_layer",
    "known_at_supported",
    "fingerprint",
    "config",
    "config_sha256",
    "dataset",
    "models",
    "pricing_table",
    "stages",
    "metrics",
    "cost_ledger",
    "per_query",
    "notes",
)


def config_sha256(config: dict[str, Any]) -> str:
    blob = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def validate_result(record: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    for key in REQUIRED_KEYS:
        if key not in record:
            problems.append(f"missing {key}")
    if record.get("schema_version") != SCHEMA_VERSION:
        problems.append(f"schema_version must be {SCHEMA_VERSION}")
    if record.get("mode") not in {"smoke", "dev", "full"}:
        problems.append("mode must be smoke|dev|full")
    fingerprint = record.get("fingerprint") or {}
    if not fingerprint.get("git_sha"):
        problems.append("fingerprint.git_sha is empty")
    dataset = record.get("dataset") or {}
    for key in ("name", "split", "sha256", "n_items"):
        if key not in dataset:
            problems.append(f"dataset.{key} missing")
    pricing = record.get("pricing_table") or {}
    for key in ("source_url", "retrieved_at", "currency", "verify_before_paid_run"):
        if key not in pricing:
            problems.append(f"pricing_table.{key} missing")
    return problems


def empty_result(**overrides: Any) -> dict[str, Any]:
    record = {
        "schema_version": SCHEMA_VERSION,
        "run_id": "",
        "track": "",
        "backend": "",
        "mode": "smoke",
        "oracle": False,
        "storage_layer": False,
        "known_at_supported": False,
        "status": "ok",
        "fingerprint": {},
        "config": {},
        "config_sha256": "",
        "dataset": {"name": "", "split": "", "sha256": "", "n_items": 0},
        "models": {"extract": None, "embed": None, "answer": None, "judge": None},
        "pricing_table": {},
        "stages": {},
        "metrics": {},
        "cost_ledger": {},
        "per_query": [],
        "notes": [],
    }
    record.update(overrides)
    return record

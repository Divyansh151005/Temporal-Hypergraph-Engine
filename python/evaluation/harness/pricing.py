"""Load the dated pricing table. Code never hardcodes vendor rates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PRICING_PATH = Path(__file__).resolve().parent / "pricing.json"


def load_pricing(path: Path | None = None) -> dict[str, Any]:
    data = json.loads((path or PRICING_PATH).read_text())
    if not data.get("verify_before_paid_run"):
        raise ValueError("pricing table must set verify_before_paid_run: true")
    return data


def cost_usd(pricing: dict[str, Any], model: str, prompt_tokens: int, completion_tokens: int) -> float:
    row = (pricing.get("models") or {}).get(model)
    if not row:
        return 0.0
    return (
        prompt_tokens * float(row["input_per_million"]) / 1_000_000
        + completion_tokens * float(row["output_per_million"]) / 1_000_000
    )


def pricing_table_record(pricing: dict[str, Any] | None = None) -> dict[str, Any]:
    table = pricing or load_pricing()
    return {
        "source_url": table.get("source_url", ""),
        "retrieved_at": table.get("retrieved_at") or table.get("as_of", ""),
        "currency": table.get("currency", "USD"),
        "verify_before_paid_run": bool(table.get("verify_before_paid_run")),
        "as_of": table.get("as_of", ""),
    }

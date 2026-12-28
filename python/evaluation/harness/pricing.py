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


def cost_usd(
    pricing: dict[str, Any],
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    *,
    batch: bool = False,
    cached_prompt_tokens: int = 0,
) -> float:
    row = (pricing.get("models") or {}).get(model)
    if not row:
        return 0.0
    threshold = int(row.get("long_context_threshold_tokens") or 0)
    long_context = bool(threshold and prompt_tokens > threshold)
    input_rate = float(row["input_per_million"])
    output_rate = float(row["output_per_million"])
    cached_rate = float(row.get("cached_input_per_million") or input_rate)
    if long_context:
        input_rate *= float(row.get("long_input_multiplier") or 1.0)
        output_rate *= float(row.get("long_output_multiplier") or 1.0)
        cached_rate *= float(row.get("long_input_multiplier") or 1.0)
    cached = max(0, min(int(cached_prompt_tokens), int(prompt_tokens)))
    uncached = int(prompt_tokens) - cached
    usd = (
        uncached * input_rate / 1_000_000
        + cached * cached_rate / 1_000_000
        + completion_tokens * output_rate / 1_000_000
    )
    if batch:
        usd *= float(row.get("batch_multiplier") or 1.0)
    return usd


def pricing_table_record(pricing: dict[str, Any] | None = None) -> dict[str, Any]:
    table = pricing or load_pricing()
    return {
        "source_url": table.get("source_url", ""),
        "retrieved_at": table.get("retrieved_at") or table.get("as_of", ""),
        "currency": table.get("currency", "USD"),
        "verify_before_paid_run": bool(table.get("verify_before_paid_run")),
        "as_of": table.get("as_of", ""),
    }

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
    cache_write_tokens: int = 0,
    ttl_30m_tokens: int | None = None,
    ttl_12h_tokens: int | None = None,
) -> float:
    row = (pricing.get("models") or {}).get(model)
    if not row:
        return 0.0
    threshold = int(row.get("long_context_threshold_tokens") or 0)
    inclusive = bool(row.get("long_context_inclusive"))
    if threshold and inclusive:
        long_context = prompt_tokens >= threshold
    else:
        long_context = bool(threshold and prompt_tokens > threshold)
    input_rate = float(row["input_per_million"])
    output_rate = float(row["output_per_million"])
    cached_rate = float(row.get("cached_input_per_million") or input_rate)
    write_30_mult = float(row.get("cache_write_30m_multiplier") or 1.25)
    write_12_mult = float(row.get("cache_write_12h_multiplier") or 2.5)
    if long_context:
        input_rate *= float(row.get("long_input_multiplier") or 1.0)
        output_rate *= float(row.get("long_output_multiplier") or 1.0)
        cached_rate *= float(row.get("long_input_multiplier") or 1.0)
    cached = max(0, min(int(cached_prompt_tokens), int(prompt_tokens)))
    if ttl_30m_tokens is not None or ttl_12h_tokens is not None:
        write_30 = max(0, int(ttl_30m_tokens or 0))
        write_12 = max(0, int(ttl_12h_tokens or 0))
    else:
        write_30 = max(0, int(cache_write_tokens or 0))
        write_12 = 0
    write_30 = min(write_30, max(0, int(prompt_tokens) - cached))
    write_12 = min(write_12, max(0, int(prompt_tokens) - cached - write_30))
    ordinary = int(prompt_tokens) - cached - write_30 - write_12
    usd = (
        ordinary * input_rate / 1_000_000
        + cached * cached_rate / 1_000_000
        + write_30 * input_rate * write_30_mult / 1_000_000
        + write_12 * input_rate * write_12_mult / 1_000_000
        + completion_tokens * output_rate / 1_000_000
    )
    if batch:
        usd *= float(row.get("batch_multiplier") or 1.0)
    return usd


def billed_completion_tokens(usage: dict[str, Any]) -> int:
    """Output tokens that the vendor bills.

    OpenAI-style usage folds reasoning into ``completion_tokens``. xAI Chat
    Completions reports ``completion_tokens`` excluding reasoning, with
    ``total_tokens = prompt + completion + reasoning``.
    """
    completion = int(usage.get("completion_tokens") or 0)
    reasoning = int(usage.get("reasoning_tokens") or 0)
    prompt = int(usage.get("prompt_tokens") or 0)
    total = int(usage.get("total_tokens") or 0)
    if reasoning and total and total >= prompt + completion + reasoning:
        return completion + reasoning
    if reasoning and completion < reasoning:
        return completion + reasoning
    return completion


def pricing_table_record(pricing: dict[str, Any] | None = None) -> dict[str, Any]:
    table = pricing or load_pricing()
    return {
        "source_url": table.get("source_url", ""),
        "retrieved_at": table.get("retrieved_at") or table.get("as_of", ""),
        "currency": table.get("currency", "USD"),
        "verify_before_paid_run": bool(table.get("verify_before_paid_run")),
        "as_of": table.get("as_of", ""),
    }

"""Stable extract cache keys and salvage of wall-clock-timestamped v2 records."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from hypergraph_evaluation.cache import canonical_json, llm_cache_key, prompt_hash, sha256_text, v2_path

EXTRACT_CACHE_TIMESTAMP = "session"
_TIMESTAMP_LINE = re.compile(r"(The current execution timestamp is: )\S+")
_NEW_CONTEXT = (
    "CURRENT CONTEXT:\n"
    "When a [Session Date: ...] line is present, treat it as the conversation or document date "
    'for resolving relative references (e.g., "yesterday", "last quarter"). Do not use wall-clock execution time.'
)
_OLD_CONTEXT = (
    "CURRENT CONTEXT:\n"
    "The current execution timestamp is: {ts} (ISO-8601). Use this to resolve relative temporal references "
    '(e.g., "yesterday", "last quarter"). When a [Session Date: ...] line is present, treat it as the '
    "conversation or document date for resolving relative references."
)
_ISO_SECOND = "%Y-%m-%dT%H:%M:%SZ"
# Long extracts can finish many minutes after the prompt timestamp was stamped.
_SALVAGE_LOOKBACK_SECS = 900

_INDEX: dict[str, tuple[set[str], list[datetime]]] = {}
_PROMPT_HASHES: dict[str, list[tuple[str, str]]] = {}
_SALVAGE_HITS: dict[tuple[Any, ...], Path | None] = {}


def extract_reference_timestamp(session_dates: list[str] | None = None) -> str:
    """Stable extract prompt timestamp. Session dates stay in the user payload."""
    del session_dates
    return EXTRACT_CACHE_TIMESTAMP


def stable_extract_system_prompt(system: str) -> str:
    """Drop wall-clock time so extract cache keys ignore clock drift."""
    if not system:
        return system
    return _TIMESTAMP_LINE.sub(rf"\g<1>{EXTRACT_CACHE_TIMESTAMP}", system, count=1)


def extract_prompt_hash(system: str, schema_or_template: Any) -> str:
    return prompt_hash(stable_extract_system_prompt(system), schema_or_template)


def _parse_created_at(value: str) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return datetime.strptime(text.replace("+00:00", "Z"), _ISO_SECOND).replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def reset_extract_cache_index() -> None:
    _INDEX.clear()
    _PROMPT_HASHES.clear()
    _SALVAGE_HITS.clear()


def _cache_index(cache_dir: Path) -> tuple[set[str], list[datetime]]:
    key = str(cache_dir)
    cached = _INDEX.get(key)
    if cached is not None:
        return cached
    names: set[str] = set()
    created: list[datetime] = []
    root = cache_dir / "v2"
    if root.exists():
        for path in root.rglob("*.json"):
            names.add(path.stem)
            try:
                raw = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            stamp = _parse_created_at(str(raw.get("created_at") or "")) if isinstance(raw, dict) else None
            if stamp is not None:
                created.append(stamp)
    _INDEX[key] = (names, created)
    return names, created


def _schema_blob(schema_or_template: Any) -> str:
    return schema_or_template if isinstance(schema_or_template, str) else canonical_json(schema_or_template)


def historical_extract_system_prompt(system: str, timestamp: str) -> str:
    """Rebuild a pre-static extract prompt that still carried a timestamp line."""
    base = system or ""
    if _NEW_CONTEXT in base:
        return base.replace(_NEW_CONTEXT, _OLD_CONTEXT.format(ts=timestamp), 1)
    if _TIMESTAMP_LINE.search(base):
        return _TIMESTAMP_LINE.sub(rf"\g<1>{timestamp}", base, count=1)
    return base


def _candidate_prompt_hashes(cache_dir: Path, system: str, schema: Any) -> list[tuple[str, str]]:
    cache_key = f"{cache_dir}|{stable_extract_system_prompt(system)}|{_schema_blob(schema)}"
    cached = _PROMPT_HASHES.get(cache_key)
    if cached is not None:
        return cached
    _names, created = _cache_index(cache_dir)
    if not created:
        _PROMPT_HASHES[cache_key] = []
        return []
    start = min(created) - timedelta(seconds=_SALVAGE_LOOKBACK_SECS)
    end = max(created)
    blob = _schema_blob(schema)
    rows: list[tuple[str, str]] = []
    session_prompt = historical_extract_system_prompt(system, EXTRACT_CACHE_TIMESTAMP)
    rows.append((EXTRACT_CACHE_TIMESTAMP, sha256_text(session_prompt + "\0" + blob)))
    cursor = end
    while cursor >= start:
        ts = cursor.strftime(_ISO_SECOND)
        candidate = historical_extract_system_prompt(system, ts)
        rows.append((ts, sha256_text(candidate + "\0" + blob)))
        cursor -= timedelta(seconds=1)
    _PROMPT_HASHES[cache_key] = rows
    return rows


def salvage_extract_cache_path(
    cache_dir: Path,
    *,
    model: str,
    base_url: str,
    system: str,
    schema: Any,
    input_hash: str,
    temperature: float,
    seed: int | None,
) -> Path | None:
    """Find a v2 extract record written with a wall-clock ``current_timestamp``."""
    memo_key = (str(cache_dir), model, base_url, input_hash, temperature, seed, stable_extract_system_prompt(system))
    if memo_key in _SALVAGE_HITS:
        return _SALVAGE_HITS[memo_key]
    names, _created = _cache_index(cache_dir)
    if not names:
        _SALVAGE_HITS[memo_key] = None
        return None
    for _ts, hashed in _candidate_prompt_hashes(cache_dir, system, schema):
        key = llm_cache_key(
            model=model,
            base_url=base_url,
            role="extract",
            prompt_hash=hashed,
            input_hash=input_hash,
            temperature=temperature,
            seed=seed,
        )
        if key in names:
            path = v2_path(cache_dir, key)
            _SALVAGE_HITS[memo_key] = path
            return path
    _SALVAGE_HITS[memo_key] = None
    return None

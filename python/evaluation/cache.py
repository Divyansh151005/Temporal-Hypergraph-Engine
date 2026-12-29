"""Deterministic LLM and embedding cache with a cost ledger.

v2 keys live under ``$LLM_CACHE_DIR/v2/<key[:2]>/<key>.json``. v1 files written
by earlier routers (raw JSON results under ``<key[:2]>/<key>.json``) remain
readable. Cache hits cost $0 and are counted separately from live spend.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

TOKENIZER = "o200k_base"


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def cache_dir_from_env() -> Path | None:
    cache = os.getenv("LLM_CACHE_DIR", ".cache/llm")
    return Path(cache) if cache else None


def llm_cache_key(
    *,
    model: str,
    base_url: str,
    role: str,
    prompt_hash: str,
    input_hash: str,
    temperature: float,
    seed: int | None,
    tokenizer: str = TOKENIZER,
) -> str:
    payload = {
        "v": 2,
        "model": model,
        "base_url": base_url,
        "role": role,
        "prompt_hash": prompt_hash,
        "input_hash": input_hash,
        "temperature": temperature,
        "seed": seed,
        "tokenizer": tokenizer,
    }
    return sha256_text(canonical_json(payload))


def prompt_hash(system: str, schema_or_template: Any) -> str:
    blob = schema_or_template if isinstance(schema_or_template, str) else canonical_json(schema_or_template)
    return sha256_text(system + "\0" + blob)


def v1_key(provider: str, base_url: str, model: str, payload: dict[str, Any]) -> str:
    keyed = {"provider": provider, "base_url": base_url, "model": model, **payload}
    return hashlib.sha256(json.dumps(keyed, sort_keys=True).encode()).hexdigest()


def v2_path(cache_dir: Path, key: str) -> Path:
    return cache_dir / "v2" / key[:2] / f"{key}.json"


def v1_path(cache_dir: Path, key: str) -> Path:
    return cache_dir / key[:2] / f"{key}.json"


def unwrap_cache_record(raw: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Returns ``(result, metadata)``. v1 files are the result object itself."""
    if isinstance(raw, dict) and raw.get("v") == 2 and "result" in raw:
        meta = {k: raw[k] for k in raw if k != "result"}
        result = raw["result"]
        if not isinstance(result, dict):
            raise ValueError("v2 cache result must be a JSON object")
        return result, meta
    if isinstance(raw, dict):
        return raw, {"v": 1}
    raise ValueError("cache record is not a JSON object")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def write_v2(
    path: Path,
    result: dict[str, Any],
    *,
    usage: dict[str, int] | None = None,
    cost_usd: float = 0.0,
    served_model: str = "",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "v": 2,
        "result": result,
        "usage": usage or {"prompt_tokens": 0, "completion_tokens": 0},
        "cost_usd": cost_usd,
        "served_model": served_model,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    path.write_text(json.dumps(record, indent=2) + "\n")


def embed_cache_key(model: str, texts: list[str]) -> str:
    digest = hashlib.sha256()
    digest.update(model.encode())
    digest.update(b"\0")
    for text in texts:
        digest.update(text.encode())
        digest.update(b"\0")
    return digest.hexdigest()


def embed_path(cache_dir: Path, key: str) -> Path:
    return cache_dir / "embed" / key[:2] / f"{key}.npy"


class SpendCapExceeded(RuntimeError):
    """Raised before a live API call once cumulative live spend has reached the cap."""


@dataclass
class CostLedger:
    """Live spend vs cache-hit accounting. Thread-safe."""

    live_usd: float = 0.0
    cache_hits: int = 0
    live_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    max_spend_usd: float | None = None
    served_models: dict[str, int] = field(default_factory=dict)
    by_role: dict[str, dict[str, float | int]] = field(default_factory=dict)
    by_slice: dict[str, dict[str, float | int]] = field(default_factory=dict)
    slice_track: str = ""
    slice_backend: str = ""
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def set_max_spend(self, usd: float | None) -> None:
        with self._lock:
            self.max_spend_usd = None if usd is None else float(usd)

    def set_slice(self, track: str, backend: str) -> None:
        with self._lock:
            self.slice_track = str(track)
            self.slice_backend = str(backend)

    def _empty_bucket(self) -> dict[str, float | int]:
        return {
            "live_calls": 0,
            "cache_hits": 0,
            "usd": 0.0,
            "live_usd": 0.0,
            "live_prompt_tokens": 0,
            "cached_tokens": 0,
            "cache_write_tokens": 0,
            "reasoning_tokens": 0,
            "cache_hit_equiv_usd": 0.0,
        }

    def _slice_key(self, role: str) -> str | None:
        if not self.slice_track or not self.slice_backend:
            return None
        return f"{self.slice_track}|{self.slice_backend}|{role}"

    def ensure_budget(self) -> None:
        """Abort before the next live call. Cache hits do not count toward the cap."""
        with self._lock:
            if self.max_spend_usd is not None and self.live_usd >= self.max_spend_usd:
                raise SpendCapExceeded(
                    f"live spend ${self.live_usd:.4f} reached --max-spend-usd {self.max_spend_usd:.2f}"
                )

    def record_hit(self, role: str, *, equiv_usd: float = 0.0) -> None:
        with self._lock:
            self.cache_hits += 1
            bucket = self.by_role.setdefault(role, self._empty_bucket())
            bucket["cache_hits"] = int(bucket["cache_hits"]) + 1
            bucket["cache_hit_equiv_usd"] = float(bucket.get("cache_hit_equiv_usd") or 0.0) + float(equiv_usd or 0.0)
            key = self._slice_key(role)
            if key is not None:
                slice_bucket = self.by_slice.setdefault(key, self._empty_bucket())
                slice_bucket["cache_hits"] = int(slice_bucket["cache_hits"]) + 1
                slice_bucket["cache_hit_equiv_usd"] = float(slice_bucket.get("cache_hit_equiv_usd") or 0.0) + float(equiv_usd or 0.0)

    def record_live(
        self,
        role: str,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
        cached_tokens: int = 0,
        cache_write_tokens: int = 0,
        reasoning_tokens: int = 0,
        served_model: str = "",
    ) -> None:
        with self._lock:
            self.live_calls += 1
            self.live_usd += cost_usd
            self.prompt_tokens += prompt_tokens
            self.completion_tokens += completion_tokens
            self.cached_tokens += cached_tokens
            self.cache_write_tokens += cache_write_tokens
            self.reasoning_tokens += reasoning_tokens
            if served_model:
                self.served_models[served_model] = int(self.served_models.get(served_model, 0)) + 1
            bucket = self.by_role.setdefault(role, self._empty_bucket())
            bucket["live_calls"] = int(bucket["live_calls"]) + 1
            bucket["usd"] = float(bucket["usd"]) + cost_usd
            bucket["live_usd"] = float(bucket.get("live_usd") or 0.0) + cost_usd
            bucket["live_prompt_tokens"] = int(bucket.get("live_prompt_tokens") or 0) + prompt_tokens
            bucket["cached_tokens"] = int(bucket.get("cached_tokens") or 0) + cached_tokens
            bucket["cache_write_tokens"] = int(bucket.get("cache_write_tokens") or 0) + cache_write_tokens
            bucket["reasoning_tokens"] = int(bucket.get("reasoning_tokens") or 0) + reasoning_tokens
            key = self._slice_key(role)
            if key is not None:
                slice_bucket = self.by_slice.setdefault(key, self._empty_bucket())
                slice_bucket["live_calls"] = int(slice_bucket["live_calls"]) + 1
                slice_bucket["usd"] = float(slice_bucket["usd"]) + cost_usd
                slice_bucket["live_usd"] = float(slice_bucket.get("live_usd") or 0.0) + cost_usd
                slice_bucket["live_prompt_tokens"] = int(slice_bucket.get("live_prompt_tokens") or 0) + prompt_tokens
                slice_bucket["cached_tokens"] = int(slice_bucket.get("cached_tokens") or 0) + cached_tokens
                slice_bucket["cache_write_tokens"] = int(slice_bucket.get("cache_write_tokens") or 0) + cache_write_tokens
                slice_bucket["reasoning_tokens"] = int(slice_bucket.get("reasoning_tokens") or 0) + reasoning_tokens

    def slice_snapshot(self, track: str | None = None, backend: str | None = None) -> dict[str, Any]:
        with self._lock:
            track = self.slice_track if track is None else str(track)
            backend = self.slice_backend if backend is None else str(backend)
            prefix = f"{track}|{backend}|"
            rows = {key: dict(val) for key, val in self.by_slice.items() if key.startswith(prefix)}
            totals = self._empty_bucket()
            for row in rows.values():
                for field_name in totals:
                    totals[field_name] = type(totals[field_name])(totals[field_name] + row.get(field_name, 0))
            return {
                "track": track,
                "backend": backend,
                "by_role": {key.split("|", 2)[-1]: dict(val) for key, val in rows.items()},
                **totals,
            }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "live_usd": self.live_usd,
                "cache_hits": self.cache_hits,
                "live_calls": self.live_calls,
                "prompt_tokens": self.prompt_tokens,
                "live_prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "cached_tokens": self.cached_tokens,
                "cache_write_tokens": self.cache_write_tokens,
                "reasoning_tokens": self.reasoning_tokens,
                "max_spend_usd": self.max_spend_usd,
                "served_models": dict(self.served_models),
                "by_role": {k: dict(v) for k, v in self.by_role.items()},
                "by_slice": {k: dict(v) for k, v in self.by_slice.items()},
                "slice": {
                    "track": self.slice_track,
                    "backend": self.slice_backend,
                },
            }

    def result_ledger(self) -> dict[str, Any]:
        payload = self.snapshot()
        payload["current_slice"] = self.slice_snapshot()
        return payload


LEDGER = CostLedger()


def load_embeddings(cache_dir: Path | None, model: str, texts: list[str]) -> np.ndarray | None:
    if cache_dir is None:
        return None
    path = embed_path(cache_dir, embed_cache_key(model, texts))
    if path.exists():
        LEDGER.record_hit("embed")
        return np.load(path)
    return None


def store_embeddings(cache_dir: Path | None, model: str, texts: list[str], vectors: np.ndarray) -> None:
    if cache_dir is None:
        return
    path = embed_path(cache_dir, embed_cache_key(model, texts))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    LEDGER.record_live("embed", prompt_tokens=0, completion_tokens=0, cost_usd=0.0)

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


@dataclass
class CostLedger:
    """Live spend vs cache-hit accounting. Thread-safe."""

    live_usd: float = 0.0
    cache_hits: int = 0
    live_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    by_role: dict[str, dict[str, float | int]] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record_hit(self, role: str) -> None:
        with self._lock:
            self.cache_hits += 1
            bucket = self.by_role.setdefault(role, {"live_calls": 0, "cache_hits": 0, "usd": 0.0})
            bucket["cache_hits"] = int(bucket["cache_hits"]) + 1

    def record_live(self, role: str, *, prompt_tokens: int, completion_tokens: int, cost_usd: float) -> None:
        with self._lock:
            self.live_calls += 1
            self.live_usd += cost_usd
            self.prompt_tokens += prompt_tokens
            self.completion_tokens += completion_tokens
            bucket = self.by_role.setdefault(role, {"live_calls": 0, "cache_hits": 0, "usd": 0.0})
            bucket["live_calls"] = int(bucket["live_calls"]) + 1
            bucket["usd"] = float(bucket["usd"]) + cost_usd

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "live_usd": self.live_usd,
                "cache_hits": self.cache_hits,
                "live_calls": self.live_calls,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "by_role": {k: dict(v) for k, v in self.by_role.items()},
            }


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

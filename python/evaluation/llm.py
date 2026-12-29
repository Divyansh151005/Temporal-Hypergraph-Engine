"""Multi-provider LLM router with schema-constrained JSON outputs, failover, retries and a disk cache.

Providers (all through the OpenAI SDK; strict ``json_schema``, falling back to JSON mode):

    xai         https://api.x.ai/v1 (Grok); key: XAI_API_KEY (or GROK_API_KEY)
    groq        https://api.groq.com/openai/v1; key: GROQ_API_KEY
    openai      any OpenAI-compatible server (OpenAI, Ollama, vLLM)
                key: LLM_API_KEY (or OPENAI_API_KEY); base URL: LLM_BASE_URL
    anthropic   https://api.anthropic.com/v1/ (OpenAI-compat Chat Completions);
                key: ANTHROPIC_API_KEY

Each pipeline role has a provider chain of ``provider:model`` entries, tried in
order (see ``DEFAULT_CHAINS``); override with GENERATOR_LLM, EXTRACT_LLM,
ANSWER_LLM or JUDGE_LLM. Entries without an API key are skipped. Setting
LLM_PROVIDER (and optionally LLM_MODEL) forces a single-provider chain.

A provider that hits its quota (429 with a long retry delay), is overloaded
(503), rejects the credentials or exhausts its retry budget is put on a
cooldown and the request moves to the next provider. Every output is validated
against its Draft-07 schema; invalid outputs are retried on the same provider
with the validation errors fed back. LLM_CACHE_DIR (default .cache/llm; "" to
disable) caches results per provider and model.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import random
import re
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import openai
from openai import OpenAI
from typing_extensions import assert_never

from .cache import (
    LEDGER,
    SpendCapExceeded,
    cache_dir_from_env,
    llm_cache_key,
    prompt_hash as hash_prompt,
    read_json,
    unwrap_cache_record,
    v1_key,
    v1_path,
    v2_path,
    write_v2,
)
from .harness.pricing import billed_completion_tokens, cost_usd, load_pricing
from .schema import errors as schema_errors
from .schema import load as load_schema

log = logging.getLogger(__name__)

Provider = Literal["xai", "groq", "openai", "anthropic"]
PROVIDERS: tuple[Provider, ...] = ("xai", "groq", "openai", "anthropic")
Role = Literal["generator", "extract", "answer", "judge"]
ROLES: tuple[Role, ...] = ("generator", "extract", "answer", "judge")

DEFAULT_BASE_URL = "https://api.openai.com/v1"
XAI_BASE_URL = "https://api.x.ai/v1"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1/"
DEFAULT_MODELS: dict[Provider, str] = {
    "xai": "grok-4.7",
    "groq": "qwen/qwen3.8-27b",
    "openai": "gpt-6-luna",
    "anthropic": "claude-haiku-5-5",
}
DEFAULT_MODEL = DEFAULT_MODELS["openai"]
ROLE_ENV: dict[Role, str] = {
    "generator": "GENERATOR_LLM",
    "extract": "EXTRACT_LLM",
    "answer": "ANSWER_LLM",
    "judge": "JUDGE_LLM",
}
DEFAULT_CHAINS: dict[Role, str] = {
    "generator": "xai:grok-4.7,groq:qwen/qwen3.8-27b",
    "extract": "openai:gpt-6-luna",
    "answer": "openai:gpt-6-luna",
    # Phase 3 headline judge is cross-family: OpenAI answers, xAI judge.
    "judge": "xai:grok-4.3",
}

# A 429 asking to wait longer than this is treated as quota exhaustion and fails over.
FAILOVER_DELAY = 10.0
DEFAULT_COOLDOWN = 60.0
MAX_RETRY_AFTER = 120.0

_OPENAI_TRANSIENT = (
    openai.RateLimitError,
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.InternalServerError,
)
_RETRY_DELAY = re.compile(
    r"(?:retryDelay'?:\s*'|retry\s+in\s+|try\s+again\s+in\s+)(?:(\d+)m)?(\d+(?:\.\d+)?)s", re.IGNORECASE
)
_QUOTA = re.compile(r"quota|resource_exhausted|credits", re.IGNORECASE)
_SAMPLING = re.compile(r"\b(temperature|seed)\b", re.IGNORECASE)


class LLMError(RuntimeError):
    """No provider produced a valid answer within its retry budget."""


class _Transient(Exception):
    """A retryable provider failure (rate limit, timeout, 5xx, connection)."""

    def __init__(self, message: str, status: int | None = None, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after

    @property
    def exhausted(self) -> bool:
        """Quota or overload: waiting on this provider is pointless when another is available."""
        if self.status == 503:
            return True
        if self.status == 429:
            return self.retry_after is None or self.retry_after > FAILOVER_DELAY or bool(_QUOTA.search(str(self)))
        return False


class _Fatal(Exception):
    """A non-retryable provider failure (credentials, unknown model, rejected request)."""


class _Failover(Exception):
    """This provider gave up; the next one in the chain should take the request."""


def retry_after(error: Exception) -> float | None:
    """Server-suggested wait from a 429 (``retryDelay: 'Ns'``, "retry in Ns" or Groq's "try again in 1m2.5s")."""
    match = _RETRY_DELAY.search(str(error))
    if not match:
        return None
    return min(MAX_RETRY_AFTER, 60 * int(match.group(1) or 0) + float(match.group(2)))


def wire_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """The schema as sent in ``json_schema`` response formats (without Draft-07 metadata keys)."""
    return {k: v for k, v in schema.items() if k not in ("$schema", "title")}


def provider_key(provider: Provider) -> str | None:
    match provider:
        case "xai":
            return os.getenv("XAI_API_KEY") or os.getenv("GROK_API_KEY")
        case "groq":
            return os.getenv("GROQ_API_KEY")
        case "openai":
            key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
            # Local OpenAI-compatible servers (Ollama, vLLM) accept any key.
            return key or ("sk-local-dummy" if os.getenv("LLM_BASE_URL") else None)
        case "anthropic":
            return os.getenv("ANTHROPIC_API_KEY")
        case _:
            assert_never(provider)


def provider_base_url(provider: Provider) -> str:
    match provider:
        case "xai":
            return XAI_BASE_URL
        case "groq":
            return GROQ_BASE_URL
        case "openai":
            return os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL)
        case "anthropic":
            return ANTHROPIC_BASE_URL
        case _:
            assert_never(provider)


def _provider(name: str) -> Provider:
    name = name.strip().lower()
    if name not in PROVIDERS:
        raise ValueError(f"unknown provider {name!r}; expected one of {PROVIDERS}")
    return name  # type: ignore[return-value]


def parse_chain(spec: str) -> list[tuple[Provider, str]]:
    """Parses ``provider:model[,provider:model...]``; a bare provider uses its default model."""
    entries: list[tuple[Provider, str]] = []
    for item in filter(None, (part.strip() for part in spec.split(","))):
        name, _, model = item.partition(":")
        provider = _provider(name)
        entries.append((provider, model.strip() or DEFAULT_MODELS[provider]))
    if not entries:
        raise ValueError(f"empty LLM chain spec {spec!r}")
    return entries


def _extract_input_hash(user: str) -> str:
    """Key extract cache entries on session (role, content) turns when the payload is a session."""
    try:
        parsed = json.loads(user)
    except json.JSONDecodeError:
        return hashlib.sha256(user.encode()).hexdigest()
    turns: list[tuple[str, str]] = []
    rows = parsed if isinstance(parsed, list) else parsed.get("turns") if isinstance(parsed, dict) else None
    if not isinstance(rows, list):
        return hashlib.sha256(user.encode()).hexdigest()
    for turn in rows:
        if isinstance(turn, dict):
            turns.append((str(turn.get("role") or ""), str(turn.get("content") or turn.get("text") or "")))
        elif isinstance(turn, (list, tuple)) and len(turn) >= 2:
            turns.append((str(turn[0]), str(turn[1])))
        else:
            return hashlib.sha256(user.encode()).hexdigest()
    payload = json.dumps(turns, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _cache_dir_from_env() -> Path | None:
    return cache_dir_from_env()


@dataclass
class LLMConfig:
    provider: Provider = "openai"
    api_key: str = "sk-local-dummy"
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    temperature: float = 0.0
    max_retries: int = 4
    timeout: float = 120.0
    max_tokens: int = 8192
    cache_dir: Path | None = field(default_factory=lambda: Path(".cache/llm"))

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.model}"

    @classmethod
    def from_env(cls, provider: str | None = None, *, default_provider: Provider = "openai") -> LLMConfig:
        """A single provider: ``provider`` overrides ``$LLM_PROVIDER``, which overrides ``default_provider``."""
        chosen = _provider(provider or os.getenv("LLM_PROVIDER") or default_provider)
        if chosen == "openai":
            api_key = os.getenv("LLM_API_KEY", "sk-local-dummy")
        else:
            api_key = provider_key(chosen) or os.getenv("LLM_API_KEY", "")
        return cls(
            provider=chosen,
            api_key=api_key,
            base_url=provider_base_url(chosen),
            model=os.getenv("LLM_MODEL") or DEFAULT_MODELS[chosen],
            cache_dir=_cache_dir_from_env(),
        )

    @classmethod
    def chain_for_role(cls, role: Role, spec: str | None = None) -> list[LLMConfig]:
        """The provider chain for ``role``: ``spec``, else ``$LLM_PROVIDER``, else the role's env var or default."""
        if spec is None:
            if os.getenv("LLM_PROVIDER"):
                return [cls.from_env()]
            spec = os.getenv(ROLE_ENV[role]) or DEFAULT_CHAINS[role]
        configs, skipped = [], []
        for provider, model in parse_chain(spec):
            key = provider_key(provider)
            if not key:
                skipped.append(f"{provider}:{model}")
                continue
            configs.append(
                cls(provider=provider, api_key=key, base_url=provider_base_url(provider), model=model,
                    cache_dir=_cache_dir_from_env())
            )
        if skipped:
            log.warning("%s chain: skipping %s (no API key in the environment)", role, ", ".join(skipped))
        if not configs:
            raise LLMError(
                f"no provider in the {role} chain {spec!r} has an API key; set XAI_API_KEY, "
                "GROQ_API_KEY, OPENAI_API_KEY, LLM_API_KEY or ANTHROPIC_API_KEY"
            )
        return configs


def _client(config: LLMConfig) -> Any:
    return OpenAI(api_key=config.api_key, base_url=config.base_url, timeout=config.timeout)


@dataclass
class _Backend:
    config: LLMConfig
    client: Any
    # OpenAI-compatible servers without json_schema support fall back to plain JSON mode.
    schema_mode: bool = True
    # Cleared when the model rejects temperature/seed (reasoning models).
    sampling: bool = True
    available_at: float = 0.0

    @property
    def label(self) -> str:
        return self.config.label


class LLM:
    """Structured-output router over a provider chain; thread-safe, so one instance can serve a worker pool."""

    def __init__(
        self,
        config: LLMConfig | None = None,
        client: Any | None = None,
        *,
        chain: Sequence[LLMConfig] | None = None,
        clients: Sequence[Any | None] | None = None,
        strict_model: bool = False,
        role: str = "extract",
    ) -> None:
        configs = list(chain) if chain else [config or LLMConfig.from_env()]
        given = list(clients) if clients is not None else [client] + [None] * (len(configs) - 1)
        if len(given) != len(configs):
            raise ValueError("clients must match the chain length")
        if strict_model and len(configs) > 1:
            raise LLMError("strict_model=True requires a single provider:model; failover is disabled")
        self._backends = [_Backend(c, cl or _client(c), sampling=(c.provider != "anthropic")) for c, cl in zip(configs, given)]
        self._lock = threading.Lock()
        self._clock = time.monotonic
        self.strict_model = strict_model
        self.role = role
        self._last_usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "cached_tokens": 0,
            "cache_write_tokens": 0,
            "reasoning_tokens": 0,
            "billed_completion_tokens": 0,
            "served_model": "",
        }

    @classmethod
    def for_role(cls, role: Role, spec: str | None = None, *, strict_model: bool = False) -> LLM:
        return cls(chain=LLMConfig.chain_for_role(role, spec), strict_model=strict_model, role=role)

    @property
    def config(self) -> LLMConfig:
        """The primary provider's configuration."""
        return self._backends[0].config

    @property
    def model(self) -> str:
        return self.config.model

    @property
    def label(self) -> str:
        """The whole chain, e.g. ``xai:grok-4.7,groq:qwen/qwen3.8-27b``."""
        return ",".join(b.label for b in self._backends)

    def _cache_path(self, backend: _Backend, payload: dict[str, Any]) -> Path | None:
        config = backend.config
        if config.cache_dir is None:
            return None
        messages = payload["messages"]
        system = messages[0]["content"] if messages else ""
        user = "\0".join(str(m.get("content") or "") for m in messages[1:]) if len(messages) > 1 else ""
        input_hash = (
            _extract_input_hash(messages[1]["content"] if len(messages) == 2 else user)
            if self.role == "extract"
            else hashlib.sha256(user.encode()).hexdigest()
        )
        hashed_prompt = hash_prompt(system, payload.get("schema"))
        if self.role == "extract":
            from .extract.cache_keys import extract_prompt_hash

            hashed_prompt = extract_prompt_hash(system, payload.get("schema"))
        key = llm_cache_key(
            model=backend.label,
            base_url=config.base_url,
            role=self.role,
            prompt_hash=hashed_prompt,
            input_hash=input_hash,
            temperature=float(payload.get("temperature") or 0.0),
            seed=payload.get("seed"),
        )
        return v2_path(config.cache_dir, key)

    def _salvage_extract_path(self, backend: _Backend, payload: dict[str, Any]) -> Path | None:
        config = backend.config
        if self.role != "extract" or config.cache_dir is None:
            return None
        from .extract.cache_keys import salvage_extract_cache_path

        messages = payload["messages"]
        system = messages[0]["content"] if messages else ""
        user = messages[1]["content"] if len(messages) == 2 else "\0".join(str(m.get("content") or "") for m in messages[1:])
        return salvage_extract_cache_path(
            config.cache_dir,
            model=backend.label,
            base_url=config.base_url,
            system=system,
            schema=payload.get("schema"),
            input_hash=_extract_input_hash(user),
            temperature=float(payload.get("temperature") or 0.0),
            seed=payload.get("seed"),
        )

    def _v1_cache_path(self, backend: _Backend, payload: dict[str, Any]) -> Path | None:
        config = backend.config
        if config.cache_dir is None:
            return None
        return v1_path(config.cache_dir, v1_key(config.provider, config.base_url, config.model, payload))

    def _ready(self, backend: _Backend) -> bool:
        return self._clock() >= backend.available_at

    def _cool(self, backend: _Backend, seconds: float) -> None:
        with self._lock:
            backend.available_at = max(backend.available_at, self._clock() + seconds)
        log.warning("%s unavailable for %s", backend.label, "the rest of the run" if math.isinf(seconds) else f"{seconds:.0f}s")

    def _drop_sampling(self, backend: _Backend) -> None:
        with self._lock:
            backend.sampling = False
        log.warning("%s rejects temperature/seed; retrying without them", backend.label)

    def _create(self, backend: _Backend, messages: list[dict[str, Any]], schema_name: str, schema: dict,
                temperature: float, seed: int | None, reuse_prefix: bool = False) -> str:
        cached_messages, cache_kwargs = apply_explicit_prompt_cache(
            backend.config.model, messages, reuse_prefix=reuse_prefix
        )
        kwargs: dict[str, Any] = {
            "model": backend.config.model,
            "messages": cached_messages,
            **cache_kwargs,
        }
        if backend.config.model == "gpt-6-luna":
            # gpt-6-luna Chat Completions rejects max_tokens.
            kwargs["max_completion_tokens"] = backend.config.max_tokens
        else:
            kwargs["max_tokens"] = backend.config.max_tokens
        anthropic = backend.config.provider == "anthropic"
        if backend.sampling and not anthropic:
            kwargs["temperature"] = temperature
            if seed is not None:
                kwargs["seed"] = seed
        if backend.config.model == "gpt-6-luna":
            # Chat Completions on gpt-6-luna requires reasoning_effort=none, including with temperature=0.
            kwargs["reasoning_effort"] = "none"
        elif backend.config.provider == "xai" and backend.config.model == "grok-4.3":
            # Phase 3 judge: request zero reasoning tokens. Never omit this.
            kwargs["reasoning_effort"] = "none"
        elif backend.config.provider == "xai" and backend.config.model == "grok-4.7":
            kwargs["reasoning_effort"] = "low"
        if backend.schema_mode:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "schema": wire_schema(schema), "strict": True},
            }
        elif anthropic:
            raise LLMError("anthropic judge requires json_schema strict mode; json_object is unsupported")
        else:
            kwargs["response_format"] = {"type": "json_object"}
            schema_hint = (
                "Respond with a single JSON object that validates against this JSON Schema "
                f"(Draft-07):\n{json.dumps(schema)}"
            )
            hinted = [{"role": "system", "content": schema_hint}, *messages]
            cached_messages, cache_kwargs = apply_explicit_prompt_cache(
                backend.config.model, hinted, reuse_prefix=reuse_prefix
            )
            kwargs["messages"] = cached_messages
            kwargs.update(cache_kwargs)
        try:
            LEDGER.ensure_budget()
            response = backend.client.chat.completions.create(**kwargs)
        except _OPENAI_TRANSIENT as error:
            status = getattr(error, "status_code", None)
            raise _Transient(f"{type(error).__name__}: {error}", status, retry_after(error)) from error
        except openai.BadRequestError as error:
            if backend.sampling and _SAMPLING.search(str(error)):
                self._drop_sampling(backend)
                return self._create(backend, messages, schema_name, schema, temperature, seed, reuse_prefix)
            raise
        except openai.NotFoundError as error:
            if backend.sampling and "requested parameters" in str(error):
                self._drop_sampling(backend)
                return self._create(backend, messages, schema_name, schema, temperature, seed, reuse_prefix)
            raise _Fatal(f"{type(error).__name__}: {error}") from error
        except openai.APIStatusError as error:
            raise _Fatal(f"{type(error).__name__}: {error}") from error
        usage = getattr(response, "usage", None)
        prompt_details = getattr(usage, "prompt_tokens_details", None)
        completion_details = getattr(usage, "completion_tokens_details", None)
        raw_details = prompt_tokens_details_dict(prompt_details)
        ttl_30 = raw_details.get("ttl_30m_tokens")
        ttl_12 = raw_details.get("ttl_12h_tokens")
        cache_write = int(raw_details.get("cache_write_tokens") or 0)
        if ttl_30 is not None or ttl_12 is not None:
            cache_write = int(ttl_30 or 0) + int(ttl_12 or 0)
        self._last_usage = {
            "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
            "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
            "cached_tokens": int(raw_details.get("cached_tokens") or 0),
            "cache_write_tokens": cache_write,
            "ttl_30m_tokens": None if ttl_30 is None else int(ttl_30),
            "ttl_12h_tokens": None if ttl_12 is None else int(ttl_12),
            "prompt_tokens_details": raw_details,
            "reasoning_tokens": int(getattr(completion_details, "reasoning_tokens", 0) or 0),
            "served_model": str(getattr(response, "model", "") or backend.config.model),
        }
        self._last_usage["billed_completion_tokens"] = billed_completion_tokens(self._last_usage)
        if not response.choices:
            return ""
        return response.choices[0].message.content or ""

    def _run(self, backend: _Backend, messages: list[dict[str, str]], schema_name: str, schema: dict,
             temperature: float, seed: int | None, cache_path: Path | None, can_fail_over: bool,
             reuse_prefix: bool = False) -> dict[str, Any]:
        last_problem = "no attempt made"
        for attempt in range(backend.config.max_retries + 1):
            try:
                content = self._create(backend, messages, schema_name, schema, temperature, seed, reuse_prefix)
            except openai.BadRequestError as error:
                message = str(error).lower()
                if backend.schema_mode and ("response_format" in message or "json_schema" in message):
                    with self._lock:
                        backend.schema_mode = False
                    log.warning("%s rejected json_schema mode; falling back to JSON mode", backend.label)
                    continue
                if len(self._backends) > 1 and not self.strict_model:
                    raise _Failover(f"BadRequestError: {error}") from error
                raise
            except SpendCapExceeded:
                raise
            except _Fatal as error:
                if len(self._backends) > 1 and not self.strict_model:
                    self._cool(backend, math.inf)
                    raise _Failover(str(error)) from error
                raise error.__cause__ or error
            except _Transient as error:
                last_problem = str(error)
                if can_fail_over and error.exhausted:
                    self._cool(backend, error.retry_after or DEFAULT_COOLDOWN)
                    raise _Failover(last_problem) from error
                if attempt < backend.config.max_retries:
                    backoff = min(30.0, 2**attempt)
                    time.sleep(max(backoff, error.retry_after or 0.0) + random.random())
                continue
            try:
                result = json.loads(content)
            except json.JSONDecodeError as error:
                problems = [f"invalid JSON: {error}"]
            else:
                problems = schema_errors(schema_name, result)
                if not problems:
                    usage = dict(self._last_usage)
                    billed_out = billed_completion_tokens(usage)
                    usage["billed_completion_tokens"] = billed_out
                    try:
                        pricing = load_pricing()
                        usd = cost_usd(
                            pricing,
                            backend.label,
                            usage["prompt_tokens"],
                            billed_out,
                            cached_prompt_tokens=int(usage.get("cached_tokens") or 0),
                            cache_write_tokens=int(usage.get("cache_write_tokens") or 0),
                            ttl_30m_tokens=usage.get("ttl_30m_tokens"),
                            ttl_12h_tokens=usage.get("ttl_12h_tokens"),
                        )
                    except (OSError, ValueError, KeyError):
                        usd = 0.0
                    LEDGER.record_live(
                        self.role,
                        prompt_tokens=usage["prompt_tokens"],
                        completion_tokens=billed_out,
                        cost_usd=usd,
                        cached_tokens=int(usage.get("cached_tokens") or 0),
                        cache_write_tokens=int(usage.get("cache_write_tokens") or 0),
                        reasoning_tokens=int(usage.get("reasoning_tokens") or 0),
                        served_model=str(usage.get("served_model") or backend.label),
                    )
                    if cache_path is not None:
                        write_v2(
                            cache_path,
                            result,
                            usage=usage,
                            cost_usd=usd,
                            served_model=backend.label,
                        )
                    return result
            last_problem = "; ".join(problems[:5])
            messages = [
                *messages[:2],
                {"role": "assistant", "content": content},
                {
                    "role": "user",
                    "content": f"That output is invalid ({last_problem}). Reply again with corrected JSON only.",
                },
            ]
        raise _Failover(last_problem)

    def complete_json_with_source(
        self,
        system: str,
        user: str,
        schema_name: str,
        *,
        temperature: float | None = None,
        seed: int | None = None,
        messages: list[dict[str, str]] | None = None,
        reuse_prefix: bool = False,
    ) -> tuple[dict[str, Any], str]:
        """Like ``complete_json``, also returning the ``provider:model`` that produced the answer."""
        schema = load_schema(schema_name)
        messages = list(messages) if messages is not None else [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

        def payload(backend: _Backend) -> dict[str, Any]:
            temp = backend.config.temperature if temperature is None else temperature
            return {"messages": messages, "schema": schema, "temperature": temp, "seed": seed}

        paths = [self._cache_path(b, payload(b)) for b in self._backends]
        v1_paths = [self._v1_cache_path(b, payload(b)) for b in self._backends]
        for backend, path, legacy in zip(self._backends, paths, v1_paths):
            candidates = [path, legacy]
            hit = next((candidate for candidate in candidates if candidate is not None and candidate.exists()), None)
            if hit is None and self.role == "extract":
                hit = self._salvage_extract_path(backend, payload(backend))
            if hit is not None and hit.exists():
                result, meta = unwrap_cache_record(read_json(hit))
                LEDGER.record_hit(self.role, equiv_usd=float(meta.get("cost_usd") or 0.0))
                if path is not None and hit != path and not path.exists():
                    write_v2(
                        path,
                        result,
                        usage=meta.get("usage") if isinstance(meta.get("usage"), dict) else None,
                        cost_usd=float(meta.get("cost_usd") or 0.0),
                        served_model=str(meta.get("served_model") or backend.label),
                    )
                return result, backend.label

        live = [b for b in self._backends if not math.isinf(b.available_at)]
        if live and not any(self._ready(b) for b in live):
            wait = min(b.available_at for b in live) - self._clock()
            time.sleep(min(MAX_RETRY_AFTER, max(0.0, wait)))

        problems: list[str] = []
        for index, (backend, path) in enumerate(zip(self._backends, paths)):
            if not self._ready(backend):
                problems.append(f"{backend.label}: cooling down")
                continue
            can_fail_over = (not self.strict_model) and any(self._ready(b) for b in self._backends[index + 1:])
            temp = backend.config.temperature if temperature is None else temperature
            try:
                result = self._run(
                    backend, messages, schema_name, schema, temp, seed, path, can_fail_over, reuse_prefix
                )
            except _Failover as error:
                problems.append(f"{backend.label}: {error}")
                if can_fail_over:
                    log.warning("%s failed (%s); trying the next provider", backend.label, str(error)[:200])
                continue
            return result, backend.label
        raise LLMError(f"{schema_name}: no valid output after retries ({' | '.join(problems)})")

    def complete_json(
        self,
        system: str,
        user: str,
        schema_name: str,
        *,
        temperature: float | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Asks for a JSON object matching ``schema/<schema_name>.schema.json``."""
        return self.complete_json_with_source(system, user, schema_name, temperature=temperature, seed=seed)[0]


PROVIDER_KEY_ENV: dict[Provider, tuple[str, ...]] = {
    "xai": ("XAI_API_KEY", "GROK_API_KEY"),
    "groq": ("GROQ_API_KEY",),
    "openai": ("LLM_API_KEY", "OPENAI_API_KEY"),
    "anthropic": ("ANTHROPIC_API_KEY",),
}


def require_live_keys(*specs: str) -> None:
    """Validate only the keys needed by the models actually passed."""
    missing: list[str] = []
    seen: set[str] = set()
    for spec in specs:
        if not spec:
            continue
        for provider, model in parse_chain(spec):
            label = f"{provider}:{model}"
            if label in seen:
                continue
            seen.add(label)
            if provider_key(provider):
                continue
            names = " or ".join(PROVIDER_KEY_ENV[provider])
            missing.append(f"{label} needs {names}")
    if missing:
        raise SystemExit(
            "missing API key for " + "; ".join(missing) + ". "
            "Set only the keys for the models passed to --extract-llm, --answer-llm, and --judge-llm. "
            "No fallback keys or silent model swaps."
        )


PROMPT_CACHE_MIN_TOKENS = 1024


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        bits = []
        for part in content:
            if isinstance(part, dict):
                bits.append(str(part.get("text") or ""))
            else:
                bits.append(str(part))
        return "".join(bits)
    return str(content or "")


def _prefix_token_count(text: str) -> int:
    import tiktoken

    return len(tiktoken.get_encoding("o200k_base").encode(text or "", disallowed_special=()))


def apply_explicit_prompt_cache(
    model: str, messages: list[dict[str, Any]], *, reuse_prefix: bool = False
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Mark a gpt-6-luna static prefix for explicit 30m prompt caching."""
    # GPT-5.6+ defaults to implicit writes. Explicit mode with no breakpoint disables them.
    disable_implicit = {"prompt_cache_options": {"mode": "explicit", "ttl": "30m"}}
    if model != "gpt-6-luna":
        return messages, {}
    if not reuse_prefix or len(messages) < 2:
        return messages, disable_implicit
    last_text = _content_text(messages[-1].get("content"))
    if not last_text.startswith("Question:"):
        return messages, disable_implicit
    static_text = "\n".join(_content_text(m.get("content")) for m in messages[:-1])
    if _prefix_token_count(static_text) < PROMPT_CACHE_MIN_TOKENS:
        return messages, disable_implicit
    rewritten = [dict(m) for m in messages]
    idx = len(rewritten) - 2
    content = rewritten[idx].get("content")
    if isinstance(content, str):
        rewritten[idx] = {
            **rewritten[idx],
            "content": [{
                "type": "text",
                "text": content,
                "prompt_cache_breakpoint": {"mode": "explicit"},
            }],
        }
    extra = {
        "prompt_cache_key": hashlib.sha256(static_text.encode()).hexdigest(),
        "prompt_cache_options": {"mode": "explicit", "ttl": "30m"},
    }
    return rewritten, extra


def prompt_tokens_details_dict(details: Any) -> dict[str, Any]:
    if details is None:
        return {}
    if isinstance(details, dict):
        return dict(details)
    if hasattr(details, "model_dump"):
        dumped = details.model_dump()
        if isinstance(dumped, dict):
            return dumped
    out: dict[str, Any] = {}
    for name in ("cached_tokens", "cache_write_tokens", "ttl_30m_tokens", "ttl_12h_tokens", "audio_tokens"):
        if hasattr(details, name):
            out[name] = getattr(details, name)
    return out


ANSWER_SYSTEM_PROMPT = (
    "Answer using only the provided context. Reply with JSON {\"answer\": ...}. "
    "Extract or synthesize the answer whenever the context contains any supporting fact, "
    "participant, relation, date, or structured line. "
    "Abstain with a brief factual statement or UNKNOWN only when the context has zero supporting evidence."
)


def retrieved_answer_messages(context: str, question: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}"},
        {"role": "user", "content": f"Question: {question}"},
    ]


def full_context_answer_messages(corpus: str, question: str) -> list[dict[str, str]]:
    """Static corpus first so OpenAI prompt caching can reuse the prefix."""
    return [
        {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
        {"role": "user", "content": corpus},
        {"role": "user", "content": f"Question: {question}"},
    ]


def _config_for_spec(spec: str) -> LLMConfig:
    provider, model = parse_chain(spec)[0]
    key = provider_key(provider)
    if not key:
        names = " or ".join(PROVIDER_KEY_ENV[provider])
        raise SystemExit(f"{provider}:{model} needs {names}")
    return LLMConfig(
        provider=provider,
        api_key=key,
        base_url=provider_base_url(provider),
        model=model,
        cache_dir=None,
    )


def ping_live_models(*specs: str) -> dict[str, Any]:
    """One tiny live call per requested model. Validates only those models' keys."""
    requested = [spec for spec in specs if spec]
    if not requested:
        raise SystemExit("ping_live_models requires at least one provider:model spec")
    require_live_keys(*requested)
    results: dict[str, Any] = {}
    seen: set[str] = set()
    for spec in requested:
        provider, model = parse_chain(spec)[0]
        label = f"{provider}:{model}"
        if label in seen:
            continue
        seen.add(label)
        role = "judge" if spec == requested[-1] and len(requested) > 1 else "answer"
        llm = LLM(config=_config_for_spec(label), strict_model=True, role=role)
        if role == "judge":
            result, served = llm.complete_json_with_source(
                "Judge the candidate. Reply with JSON only.",
                "Question: ping?\nGold: pong\nCandidate: pong\nReturn a verdict.",
                "judge",
            )
        else:
            result, served = llm.complete_json_with_source(
                "Reply with JSON only.",
                'Return {"answer":"pong"}',
                "answer",
                temperature=0.0,
            )
        usage = dict(llm._last_usage)
        served_model = str(usage.get("served_model") or served)
        if model not in served_model and served_model not in model:
            raise LLMError(f"{label} ping served unexpected model {served_model}")
        if model == "gpt-6-luna" and int(usage.get("reasoning_tokens") or 0) != 0:
            raise LLMError(f"gpt-6-luna ping returned reasoning_tokens={usage.get('reasoning_tokens')}")
        if model == "grok-4.3" and int(usage.get("reasoning_tokens") or 0) != 0:
            raise LLMError(
                f"grok-4.3 ping returned reasoning_tokens={usage.get('reasoning_tokens')} "
                "with reasoning_effort=none; stop and swap the judge explicitly to "
                "xai:grok-4.20-0309-non-reasoning"
            )
        try:
            usd = cost_usd(
                load_pricing(),
                label,
                int(usage.get("prompt_tokens") or 0),
                billed_completion_tokens(usage),
                cached_prompt_tokens=int(usage.get("cached_tokens") or 0),
                cache_write_tokens=int(usage.get("cache_write_tokens") or 0),
                ttl_30m_tokens=usage.get("ttl_30m_tokens"),
                ttl_12h_tokens=usage.get("ttl_12h_tokens"),
            )
        except (OSError, ValueError, KeyError):
            usd = 0.0
        results[label] = {
            "requested": model,
            "served_model": served_model,
            "reasoning_tokens": usage.get("reasoning_tokens"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "billed_completion_tokens": billed_completion_tokens(usage),
            "usd": usd,
            "result": result,
            "prompt_tokens_details": usage.get("prompt_tokens_details") or {},
        }
    luna_labels = [label for label in results if label.endswith(":gpt-6-luna") or label == "gpt-6-luna"]
    if luna_labels:
        results["cache_probe"] = probe_luna_prompt_cache(luna_labels[0])
    return results


def probe_luna_prompt_cache(spec: str = "openai:gpt-6-luna") -> dict[str, Any]:
    """Two identical >=1024-token prefix calls. Prints raw prompt_tokens_details."""
    llm = LLM(config=_config_for_spec(spec), strict_model=True, role="answer")
    corpus = ("cache probe prefix token " * 400).strip()
    details = []
    for i in range(2):
        messages = full_context_answer_messages(corpus, "ping?")
        llm.complete_json_with_source(
            messages[0]["content"],
            messages[-1]["content"],
            "answer",
            temperature=0.0,
            messages=messages,
            reuse_prefix=True,
        )
        usage = dict(llm._last_usage)
        raw = usage.get("prompt_tokens_details") or {}
        print(f"cache_probe call={i + 1} usage.prompt_tokens_details={json.dumps(raw, default=str)}")
        details.append({
            "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": usage.get("cached_tokens"),
            "cache_write_tokens": usage.get("cache_write_tokens"),
            "prompt_tokens_details": raw,
        })
    second_cached = int(details[1].get("cached_tokens") or 0)
    second_prompt = int(details[1].get("prompt_tokens") or 0)
    hit_rate = (second_cached / second_prompt) if second_prompt else 0.0
    report = {
        "calls": details,
        "second_call_hit_rate": hit_rate,
        "strict_json_schema_zero_hits": second_cached == 0,
    }
    if second_cached == 0:
        print("strict json_schema cache probe: 0% hits")
    return report

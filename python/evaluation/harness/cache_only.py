"""Cache-only extract client. Refuses live provider calls."""

from __future__ import annotations

from typing import Any

from hypergraph_evaluation.cache import cache_dir_from_env
from hypergraph_evaluation.llm import DEFAULT_BASE_URL, LLM, LLMConfig


class _RefuseLive:
    def __init__(self) -> None:
        self.chat = type("C", (), {"completions": self})()
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        raise RuntimeError("offline retrieval refused a live LLM call; extract cache miss")


def cache_only_extract_llm() -> LLM:
    """OpenAI gpt-6-luna extract client that may only read ``LLM_CACHE_DIR``."""
    return LLM(
        config=LLMConfig(
            provider="openai",
            api_key="sk-local-dummy",
            base_url=DEFAULT_BASE_URL,
            model="gpt-6-luna",
            max_tokens=65536,
            timeout=300.0,
            cache_dir=cache_dir_from_env(),
        ),
        client=_RefuseLive(),
        strict_model=True,
        role="extract",
    )

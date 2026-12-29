"""Live Phase 3 extract/answer/judge clients. strict_model=True; no silent swaps."""

from __future__ import annotations

import os
from typing import Any

from hypergraph_evaluation.cache import cache_dir_from_env
from hypergraph_evaluation.llm import (
    LLM,
    LLMConfig,
    full_context_answer_messages,
    parse_chain,
    provider_base_url,
    provider_key,
    retrieved_answer_messages,
)
from hypergraph_evaluation.metrics_phase3 import exact_match, token_f1


def live_llm(spec: str, *, role: str) -> LLM:
    provider, model = parse_chain(spec)[0]
    key = provider_key(provider)
    if not key:
        raise SystemExit(f"{spec} has no API key in the environment")
    # Dense LongMemEval/BEAM extracts can exceed the 8K default and truncate JSON.
    max_tokens = 65536 if role == "extract" else 8192
    timeout = 300.0 if role == "extract" else 120.0
    return LLM(
        config=LLMConfig(
            provider=provider,
            api_key=key,
            base_url=provider_base_url(provider),
            model=model,
            max_tokens=max_tokens,
            timeout=timeout,
            cache_dir=cache_dir_from_env(),
        ),
        strict_model=True,
        role=role,
    )


def answer_question(
    llm: LLM,
    *,
    question: str,
    context: str,
    full_context: bool = False,
    reuse_prefix: bool = False,
) -> str:
    messages = (
        full_context_answer_messages(context, question)
        if full_context
        else retrieved_answer_messages(context, question)
    )
    result, _served = llm.complete_json_with_source(
        messages[0]["content"],
        messages[-1]["content"],
        "answer",
        temperature=0.0,
        messages=messages,
        reuse_prefix=reuse_prefix,
    )
    return str(result.get("answer") or "UNKNOWN")


def judge_answer(llm: LLM, *, question: str, gold: str, candidate: str) -> str:
    result, _served = llm.complete_json_with_source(
        "Judge the candidate. Reply with JSON only.",
        f"Question: {question}\nGold: {gold}\nCandidate: {candidate}\nReturn a verdict.",
        "judge",
    )
    return str(result.get("verdict") or "wrong")


def score_prediction(pred: str, gold: str, *, metric: str | None = None) -> dict[str, float]:
    from hypergraph_evaluation.metrics_phase3 import substring_exact_match

    f1 = token_f1(pred, gold)
    em = exact_match(pred, gold)
    if metric == "substring_exact_match":
        score = substring_exact_match(pred, gold)
    elif metric == "exact_match":
        score = em
    else:
        score = f1
    return {"score": float(score), "em": float(em), "f1": float(f1)}


def llm_enabled() -> bool:
    return bool(os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY"))

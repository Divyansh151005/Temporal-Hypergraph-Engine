"""Cache v2 keys, v1 readability, cost ledger, strict_model, mock adapter."""

import json
from pathlib import Path

import pytest

from hypergraph_evaluation.adapters.mock import MockBackend
from hypergraph_evaluation.adapters.base import Turn
from hypergraph_evaluation.cache import (
    LEDGER,
    SpendCapExceeded,
    llm_cache_key,
    unwrap_cache_record,
    v1_path,
    v2_path,
    write_v2,
)
from hypergraph_evaluation.harness.pricing import billed_completion_tokens, cost_usd, load_pricing
from hypergraph_evaluation.llm import LLM, LLMConfig, LLMError, require_live_keys


ADA = json.dumps({"answer": "Ada"})


class ChatFake:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []
        self.chat = type("C", (), {"completions": self})()

    def create(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        usage = type("U", (), {"prompt_tokens": 11, "completion_tokens": 3})()
        return type("R", (), {"choices": [type("M", (), {"message": type("Msg", (), {"content": reply})()})()], "usage": usage})()


def _config(tmp_path: Path) -> LLMConfig:
    return LLMConfig(provider="openai", api_key="k", model="gpt-4o-mini", cache_dir=tmp_path, base_url="https://example.invalid/v1")


def test_v2_key_is_stable():
    a = llm_cache_key(model="openai:gpt-4o-mini", base_url="u", role="answer", prompt_hash="p",
                      input_hash="i", temperature=0.0, seed=1)
    b = llm_cache_key(model="openai:gpt-4o-mini", base_url="u", role="answer", prompt_hash="p",
                      input_hash="i", temperature=0.0, seed=1)
    assert a == b and len(a) == 64


def test_v1_record_unwraps_as_result():
    result, meta = unwrap_cache_record({"answer": "Ada"})
    assert result == {"answer": "Ada"} and meta["v"] == 1
    wrapped = {"v": 2, "result": {"answer": "Ada"}, "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
    result, meta = unwrap_cache_record(wrapped)
    assert result["answer"] == "Ada" and meta["v"] == 2


def test_cache_v2_hit_costs_zero(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_CACHE_DIR", str(tmp_path))
    LEDGER.live_usd = 0.0
    LEDGER.cache_hits = 0
    LEDGER.live_calls = 0
    llm = LLM(config=_config(tmp_path), client=ChatFake(ADA), role="answer")
    assert llm.complete_json("s", "u", "answer") == {"answer": "Ada"}
    assert LEDGER.live_calls == 1
    again = LLM(config=_config(tmp_path), client=ChatFake(), role="answer")
    assert again.complete_json("s", "u", "answer") == {"answer": "Ada"}
    assert again._backends[0].client.calls == []
    assert LEDGER.cache_hits >= 1
    files = list(tmp_path.glob("v2/*/*.json"))
    assert files
    record = json.loads(files[0].read_text())
    assert record["v"] == 2 and record["result"]["answer"] == "Ada"
    assert record["usage"]["prompt_tokens"] == 11


def test_v1_cache_file_still_readable(tmp_path):
    cfg = _config(tmp_path)
    llm = LLM(config=cfg, client=ChatFake(ADA), role="answer")
    payload_messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "legacy"}]
    from hypergraph_evaluation.schema import load as load_schema
    from hypergraph_evaluation.cache import v1_key

    schema = load_schema("answer")
    payload = {"messages": payload_messages, "schema": schema, "temperature": 0.0, "seed": None}
    key = v1_key(cfg.provider, cfg.base_url, cfg.model, payload)
    path = v1_path(tmp_path, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"answer": "Ada"}))
    fake = ChatFake()
    reader = LLM(config=cfg, client=fake, role="answer")
    assert reader.complete_json("s", "legacy", "answer") == {"answer": "Ada"}
    assert fake.calls == []


def test_strict_model_rejects_failover_chain():
    a = LLMConfig(provider="openai", api_key="k", model="gpt-4o-mini", cache_dir=None)
    b = LLMConfig(provider="xai", api_key="k", model="grok-4.7", cache_dir=None)
    with pytest.raises(LLMError, match="strict_model"):
        LLM(chain=[a, b], clients=[ChatFake(), ChatFake()], strict_model=True)


def test_spend_cap_aborts_before_next_live_call_and_ignores_cache_hits(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_CACHE_DIR", str(tmp_path))
    LEDGER.live_usd = 0.0
    LEDGER.cache_hits = 0
    LEDGER.live_calls = 0
    LEDGER.set_max_spend(0.0)
    llm = LLM(config=_config(tmp_path), client=ChatFake(ADA), role="answer")
    with pytest.raises(SpendCapExceeded):
        llm.complete_json("s", "u", "answer")
    LEDGER.set_max_spend(8.0)
    llm = LLM(config=_config(tmp_path), client=ChatFake(ADA), role="answer")
    assert llm.complete_json("s", "cached", "answer") == {"answer": "Ada"}
    LEDGER.live_usd = 8.0
    again = LLM(config=_config(tmp_path), client=ChatFake(), role="answer")
    assert again.complete_json("s", "cached", "answer") == {"answer": "Ada"}
    assert LEDGER.cache_hits >= 1
    blocked = LLM(config=_config(tmp_path), client=ChatFake(ADA), role="answer")
    with pytest.raises(SpendCapExceeded):
        blocked.complete_json("s", "new-live", "answer")
    LEDGER.set_max_spend(None)
    LEDGER.live_usd = 0.0


def test_luna_and_haiku_request_params():
    luna_client = ChatFake(ADA)
    luna = LLM(config=LLMConfig(provider="openai", api_key="k", model="gpt-6-luna", cache_dir=None,
                                base_url="https://example.invalid/v1"),
               client=luna_client, role="answer", strict_model=True)
    luna.complete_json("s", "u", "answer", temperature=0.0)
    assert luna_client.calls[0]["reasoning_effort"] == "none"
    assert luna_client.calls[0]["temperature"] == 0.0
    assert "max_completion_tokens" in luna_client.calls[0]
    assert "max_tokens" not in luna_client.calls[0]
    assert luna_client.calls[0]["prompt_cache_options"] == {"mode": "explicit", "ttl": "30m"}
    assert "prompt_cache_key" not in luna_client.calls[0]


def test_explicit_cache_only_on_reused_prefix():
    from hypergraph_evaluation.llm import apply_explicit_prompt_cache, full_context_answer_messages

    corpus = ("cache prefix token " * 400).strip()
    messages = full_context_answer_messages(corpus, "ping?")
    unmarked, extra = apply_explicit_prompt_cache("gpt-6-luna", messages, reuse_prefix=False)
    assert extra == {"prompt_cache_options": {"mode": "explicit", "ttl": "30m"}}
    assert unmarked[1]["content"] == corpus
    marked, extra = apply_explicit_prompt_cache("gpt-6-luna", messages, reuse_prefix=True)
    assert extra["prompt_cache_options"] == {"mode": "explicit", "ttl": "30m"}
    assert extra["prompt_cache_key"]
    part = marked[1]["content"][0]
    assert part["prompt_cache_breakpoint"] == {"mode": "explicit"}

    haiku_client = ChatFake(json.dumps({"verdict": "correct"}))
    haiku = LLM(config=LLMConfig(provider="anthropic", api_key="k", model="claude-haiku-5-5", cache_dir=None,
                                 base_url="https://api.anthropic.com/v1/"),
                client=haiku_client, role="judge", strict_model=True)
    haiku.complete_json("s", "u", "judge")
    call = haiku_client.calls[0]
    assert "temperature" not in call
    assert "seed" not in call
    assert "reasoning_effort" not in call
    assert call["response_format"]["type"] == "json_schema"
    assert call["response_format"]["json_schema"]["strict"] is True


def test_grok_43_always_sends_none_reasoning_effort():
    client = ChatFake(json.dumps({"verdict": "correct"}))
    llm = LLM(
        config=LLMConfig(provider="xai", api_key="k", model="grok-4.3", cache_dir=None,
                         base_url="https://api.x.ai/v1"),
        client=client, role="judge", strict_model=True,
    )
    llm.complete_json("s", "u", "judge", temperature=0.0)
    assert client.calls[0]["reasoning_effort"] == "none"


def test_grok_420_non_reasoning_omits_reasoning_effort():
    client = ChatFake(ADA)
    llm = LLM(
        config=LLMConfig(provider="xai", api_key="k", model="grok-4.20-0309-non-reasoning",
                         cache_dir=None, base_url="https://api.x.ai/v1"),
        client=client, role="answer", strict_model=True,
    )
    llm.complete_json("s", "u", "answer", temperature=0.0)
    assert "reasoning_effort" not in client.calls[0]


def test_require_live_keys_checks_only_passed_models(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("XAI_API_KEY", "xai-test")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
    require_live_keys("xai:grok-4.3", "xai:grok-4.3", "groq:qwen/qwen3.8-27b")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="groq:qwen/qwen3.8-27b"):
        require_live_keys("xai:grok-4.3", "groq:qwen/qwen3.8-27b")
    with pytest.raises(SystemExit, match="OPENAI_API_KEY"):
        require_live_keys("openai:gpt-6-luna")


class XaiUsageFake(ChatFake):
    def create(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        details = type("D", (), {"reasoning_tokens": 133, "cached_tokens": 0})()
        usage = type("U", (), {
            "prompt_tokens": 196,
            "completion_tokens": 2,
            "total_tokens": 331,
            "prompt_tokens_details": details,
            "completion_tokens_details": details,
        })()
        return type("R", (), {
            "choices": [type("M", (), {"message": type("Msg", (), {"content": reply})()})()],
            "usage": usage,
            "model": "grok-4.3",
        })()


def test_xai_reasoning_tokens_are_logged_and_billed(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_CACHE_DIR", str(tmp_path))
    LEDGER.live_usd = 0.0
    LEDGER.live_calls = 0
    LEDGER.reasoning_tokens = 0
    LEDGER.completion_tokens = 0
    LEDGER.set_max_spend(None)
    llm = LLM(
        config=LLMConfig(provider="xai", api_key="k", model="grok-4.3", cache_dir=tmp_path,
                         base_url="https://api.x.ai/v1"),
        client=XaiUsageFake(ADA), role="answer", strict_model=True,
    )
    assert llm.complete_json("s", "u", "answer") == {"answer": "Ada"}
    assert LEDGER.reasoning_tokens == 133
    assert LEDGER.completion_tokens == 135
    expected = cost_usd(load_pricing(), "xai:grok-4.3", 196, 135)
    assert LEDGER.live_usd == pytest.approx(expected)
    record = json.loads(next(tmp_path.glob("v2/*/*.json")).read_text())
    assert record["usage"]["reasoning_tokens"] == 133
    assert record["usage"]["billed_completion_tokens"] == 135
    LEDGER.live_usd = 0.0
    LEDGER.reasoning_tokens = 0
    LEDGER.completion_tokens = 0


def test_billed_completion_tokens_detects_xai_split_usage():
    assert billed_completion_tokens({
        "prompt_tokens": 196, "completion_tokens": 2, "reasoning_tokens": 133, "total_tokens": 331,
    }) == 135
    assert billed_completion_tokens({
        "prompt_tokens": 10, "completion_tokens": 20, "reasoning_tokens": 8, "total_tokens": 30,
    }) == 20


def test_openai_billing_does_not_double_count_reasoning_tokens():
    assert billed_completion_tokens({"prompt_tokens": 10, "completion_tokens": 20, "reasoning_tokens": 8, "total_tokens": 30}) == 20


def test_xai_billing_adds_split_reasoning_tokens():
    assert billed_completion_tokens({"prompt_tokens": 196, "completion_tokens": 2, "reasoning_tokens": 133, "total_tokens": 331}) == 135


EXTRACTION = json.dumps({
    "entities": [
        {"id": "person:ada", "name": "Ada", "type": "PERSON", "aliases": ["Ada"]},
        {"id": "org:acme", "name": "Acme", "type": "ORGANIZATION", "aliases": ["Acme"]},
    ],
    "hyperedges": [{
        "id": "edge:joined",
        "event_type": "EMPLOYMENT",
        "summary": "Ada joined Acme in 2020.",
        "participants": [
            {"entity_id": "person:ada", "role": "EMPLOYEE"},
            {"entity_id": "org:acme", "role": "EMPLOYER"},
        ],
        "temporal_boundary": {
            "valid_from": "2020-01-01T00:00:00Z",
            "valid_to": None,
            "is_ongoing": True,
            "raw_temporal_expression": "2020",
        },
        "confidence_score": 0.9,
    }],
})


def test_extract_reference_timestamp_ignores_session_dates():
    from hypergraph_evaluation.extract.cache_keys import EXTRACT_CACHE_TIMESTAMP, extract_reference_timestamp

    assert extract_reference_timestamp(["March 15, 2024, and I need to plan"]) == EXTRACT_CACHE_TIMESTAMP
    assert extract_reference_timestamp(["1:56 pm on 8 May, 2023"]) == EXTRACT_CACHE_TIMESTAMP
    assert extract_reference_timestamp() == EXTRACT_CACHE_TIMESTAMP


def test_extract_cache_key_stable_across_wall_clock_and_answer_prompt(tmp_path, monkeypatch):
    from datetime import datetime, timezone

    from hypergraph_evaluation.cache import llm_cache_key
    from hypergraph_evaluation.extract.cache_keys import extract_prompt_hash, reset_extract_cache_index
    from hypergraph_evaluation.extract_graph import SYSTEM_PROMPT
    from hypergraph_evaluation.llm import _extract_input_hash
    from hypergraph_evaluation.schema import load as load_schema
    from hypergraph_evaluation import llm as llm_mod

    monkeypatch.setenv("LLM_CACHE_DIR", str(tmp_path))
    reset_extract_cache_index()
    payload = '[["user","Ada joined Acme in 2020."]]'
    schema = load_schema("extraction")
    input_hash = _extract_input_hash(payload)

    def _key_at(stamp: datetime) -> tuple[str, str]:
        monkeypatch.setattr("time.time", lambda: stamp.timestamp())
        hashed = extract_prompt_hash(SYSTEM_PROMPT, schema)
        key = llm_cache_key(
            model="openai:gpt-4o-mini",
            base_url="https://example.invalid/v1",
            role="extract",
            prompt_hash=hashed,
            input_hash=input_hash,
            temperature=0.0,
            seed=None,
        )
        return hashed, key

    first_hash, first_key = _key_at(datetime(2026, 12, 28, 22, 19, 13, tzinfo=timezone.utc))
    monkeypatch.setattr(llm_mod, "ANSWER_SYSTEM_PROMPT", llm_mod.ANSWER_SYSTEM_PROMPT + " CHANGED")
    second_hash, second_key = _key_at(datetime(2026, 12, 29, 12, 20, 34, tzinfo=timezone.utc))
    assert "{current_timestamp}" not in SYSTEM_PROMPT
    assert "The current execution timestamp is:" not in SYSTEM_PROMPT
    assert first_hash == second_hash
    assert first_key == second_key


def test_extract_cache_ignores_answer_prompt_and_wall_clock(tmp_path, monkeypatch):
    from hypergraph_evaluation.extract.cache_keys import reset_extract_cache_index
    from hypergraph_evaluation.extract_graph import SYSTEM_PROMPT
    from hypergraph_evaluation import llm as llm_mod

    monkeypatch.setenv("LLM_CACHE_DIR", str(tmp_path))
    reset_extract_cache_index()
    LEDGER.live_usd = 0.0
    LEDGER.cache_hits = 0
    LEDGER.live_calls = 0
    payload = '[["user","Ada joined Acme in 2020."]]'
    writer = LLM(config=_config(tmp_path), client=ChatFake(EXTRACTION), role="extract")
    assert writer.complete_json(SYSTEM_PROMPT, payload, "extraction")["hyperedges"]
    assert LEDGER.live_calls == 1

    monkeypatch.setattr(llm_mod, "ANSWER_SYSTEM_PROMPT", llm_mod.ANSWER_SYSTEM_PROMPT + " CHANGED")
    reader = LLM(config=_config(tmp_path), client=ChatFake(), role="extract")
    assert reader.complete_json(SYSTEM_PROMPT, payload, "extraction")["hyperedges"]
    assert reader._backends[0].client.calls == []
    assert LEDGER.cache_hits >= 1


def test_extract_cache_salvages_wall_clock_timestamp_records(tmp_path, monkeypatch):
    from hypergraph_evaluation.cache import llm_cache_key, prompt_hash, write_v2
    from hypergraph_evaluation.extract.cache_keys import historical_extract_system_prompt, reset_extract_cache_index
    from hypergraph_evaluation.extract_graph import SYSTEM_PROMPT
    from hypergraph_evaluation.llm import _extract_input_hash
    from hypergraph_evaluation.schema import load as load_schema

    monkeypatch.setenv("LLM_CACHE_DIR", str(tmp_path))
    reset_extract_cache_index()
    payload = '[["user","Ada joined Acme in 2020."]]'
    stamped = historical_extract_system_prompt(SYSTEM_PROMPT, "2026-12-29T09:01:15Z")
    schema = load_schema("extraction")
    key = llm_cache_key(
        model="openai:gpt-4o-mini",
        base_url="https://example.invalid/v1",
        role="extract",
        prompt_hash=prompt_hash(stamped, schema),
        input_hash=_extract_input_hash(payload),
        temperature=0.0,
        seed=None,
    )
    path = v2_path(tmp_path, key)
    write_v2(path, json.loads(EXTRACTION), usage={"prompt_tokens": 4, "completion_tokens": 4})
    record = json.loads(path.read_text())
    record["created_at"] = "2026-12-29T09:01:23Z"
    path.write_text(json.dumps(record, indent=2) + "\n")
    reset_extract_cache_index()
    LEDGER.cache_hits = 0
    reader = LLM(config=_config(tmp_path), client=ChatFake(), role="extract")
    result = reader.complete_json(SYSTEM_PROMPT, payload, "extraction")
    assert result["hyperedges"][0]["summary"].startswith("Ada joined Acme")
    assert reader._backends[0].client.calls == []
    assert LEDGER.cache_hits >= 1


def test_mock_adapter_contract(tmp_path):
    backend = MockBackend()
    backend.reset(run_id="t", storage_dir=tmp_path)
    turn = Turn("s1", "t1", "user", "Ada", "Ada joined Acme in 2020", 1_600_000_000)
    receipt = backend.ingest_turn(turn)
    assert receipt.n_turns == 1
    result = backend.search("Acme", top_k=5)
    assert result.contexts and result.latency_ns >= 0
    stats = backend.get_stats()
    assert stats.known_at_supported is True

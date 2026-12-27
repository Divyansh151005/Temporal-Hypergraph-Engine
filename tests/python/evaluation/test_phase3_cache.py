"""Cache v2 keys, v1 readability, cost ledger, strict_model, mock adapter."""

import json
from pathlib import Path

import pytest

from hypergraph_evaluation.adapters.mock import MockBackend
from hypergraph_evaluation.adapters.base import Turn
from hypergraph_evaluation.cache import (
    LEDGER,
    llm_cache_key,
    unwrap_cache_record,
    v1_path,
    v2_path,
    write_v2,
)
from hypergraph_evaluation.llm import LLM, LLMConfig, LLMError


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

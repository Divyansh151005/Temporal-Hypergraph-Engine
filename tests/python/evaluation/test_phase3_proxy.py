"""Metering proxy: model lock, MiniLM embeddings, cache hits, spend cap."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from hypergraph_evaluation.cache import LEDGER
from hypergraph_evaluation.harness.proxy import MeteringProxy


class _StubEmbedder:
    dim = 384
    name = "all-MiniLM-L6-v2"

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(384, dtype=np.float32)
        vec[0] = 1.0
        return vec


class _MockUpstream:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        assert self._httpd is not None
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}/v1"

    def start(self) -> str:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(length).decode() or "{}")
                outer.calls.append({"path": self.path, "payload": payload})
                if self.path.endswith("/embeddings"):
                    body = {"error": "embeddings should be served by the proxy"}
                    status = 500
                elif self.path.endswith("/responses"):
                    body = {
                        "id": "resp_mock",
                        "object": "response",
                        "status": "completed",
                        "model": payload.get("model"),
                        "output": [{
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "{\"ok\": true}"}],
                        }],
                        "usage": {
                            "input_tokens": 12,
                            "output_tokens": 4,
                            "total_tokens": 16,
                            "input_tokens_details": {"cached_tokens": 3, "cache_write_tokens": 2},
                            "output_tokens_details": {"reasoning_tokens": 0},
                        },
                    }
                    status = 200
                else:
                    body = {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion",
                        "model": payload.get("model"),
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": "{\"answer\": \"Ada\"}"},
                            "finish_reason": "stop",
                        }],
                        "usage": {
                            "prompt_tokens": 12,
                            "completion_tokens": 4,
                            "total_tokens": 16,
                            "prompt_tokens_details": {"cached_tokens": 2, "cache_write_tokens": 1},
                            "completion_tokens_details": {"reasoning_tokens": 0},
                        },
                    }
                    status = 200
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self.base_url

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None


def _post(url: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    request = Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read().decode())
    except HTTPError as error:
        return error.code, json.loads(error.read().decode())


@pytest.fixture
def proxy_stack(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LLM_CACHE_DIR", str(tmp_path))
    LEDGER.live_usd = 0.0
    LEDGER.live_calls = 0
    LEDGER.cache_hits = 0
    LEDGER.prompt_tokens = 0
    LEDGER.completion_tokens = 0
    LEDGER.cached_tokens = 0
    LEDGER.cache_write_tokens = 0
    LEDGER.reasoning_tokens = 0
    LEDGER.by_role.clear()
    LEDGER.by_slice.clear()
    LEDGER.set_slice("1", "graphiti")
    LEDGER.set_max_spend(None)
    upstream = _MockUpstream()
    upstream.start()
    proxy = MeteringProxy(
        upstream_base_url=upstream.base_url,
        upstream_api_key="parent-secret",
        cache_dir=tmp_path,
        embedder=_StubEmbedder(),
    )
    proxy.start()
    try:
        yield proxy, upstream
    finally:
        proxy.stop()
        upstream.stop()
        LEDGER.set_max_spend(None)
        LEDGER.set_slice("", "")
        LEDGER.live_usd = 0.0


def test_chat_enforces_luna_none_reasoning_and_meters(proxy_stack):
    proxy, upstream = proxy_stack
    status, body = _post(proxy.base_url + "/chat/completions", {
        "model": "openai/gpt-6-luna",
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "high",
    })
    assert status == 200
    assert body["choices"][0]["message"]["content"]
    assert upstream.calls[0]["payload"]["model"] == "gpt-6-luna"
    assert upstream.calls[0]["payload"]["reasoning_effort"] == "none"
    assert LEDGER.live_calls == 1
    assert LEDGER.prompt_tokens == 12
    assert LEDGER.cached_tokens == 2
    assert LEDGER.cache_write_tokens == 1
    slice_row = LEDGER.slice_snapshot()["by_role"]["competitor_internal"]
    assert slice_row["live_calls"] == 1
    bad_status, bad = _post(proxy.base_url + "/chat/completions", {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hi"}],
    })
    assert bad_status == 400
    assert bad["error"]["code"] == "model_not_allowed"
    assert len(upstream.calls) == 1


def test_chat_rewrites_max_tokens_for_luna(proxy_stack):
    proxy, upstream = proxy_stack
    status, _ = _post(proxy.base_url + "/chat/completions", {
        "model": "gpt-6-luna",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 128,
    })
    assert status == 200
    forwarded = upstream.calls[0]["payload"]
    assert forwarded["max_completion_tokens"] == 128
    assert "max_tokens" not in forwarded


def test_embeddings_return_384d_without_upstream(proxy_stack):
    proxy, upstream = proxy_stack
    status, body = _post(proxy.base_url + "/embeddings", {
        "model": "all-MiniLM-L6-v2",
        "input": "Ada joined Acme",
    })
    assert status == 200
    assert len(body["data"][0]["embedding"]) == 384
    assert upstream.calls == []


def test_duplicate_chat_is_zero_cost_cache_hit(proxy_stack):
    proxy, upstream = proxy_stack
    payload = {"model": "gpt-6-luna", "messages": [{"role": "user", "content": "cache-me"}]}
    first_status, _ = _post(proxy.base_url + "/chat/completions", payload)
    second_status, _ = _post(proxy.base_url + "/chat/completions", payload)
    assert first_status == 200 and second_status == 200
    assert len(upstream.calls) == 1
    assert LEDGER.live_calls == 1
    assert LEDGER.cache_hits >= 1
    slice_row = LEDGER.slice_snapshot()["by_role"]["competitor_internal"]
    assert slice_row["cache_hits"] >= 1
    assert slice_row["cache_hit_equiv_usd"] > 0


def test_responses_enforces_reasoning_effort_object_and_meters_usage(proxy_stack):
    proxy, upstream = proxy_stack
    status, body = _post(proxy.base_url + "/responses", {
        "model": "openai/gpt-6-luna",
        "input": [{"role": "user", "content": "extract"}],
        "reasoning_effort": "high",
        "reasoning": {"effort": "high"},
    })
    assert status == 200
    assert body["object"] == "response"
    forwarded = upstream.calls[0]["payload"]
    assert forwarded["model"] == "gpt-6-luna"
    assert forwarded["reasoning"] == {"effort": "none"}
    assert "reasoning_effort" not in forwarded
    assert LEDGER.live_calls == 1
    assert LEDGER.prompt_tokens == 12
    assert LEDGER.completion_tokens == 4
    assert LEDGER.cached_tokens == 3
    assert LEDGER.cache_write_tokens == 2
    assert LEDGER.reasoning_tokens == 0


def test_spend_cap_returns_429(proxy_stack):
    proxy, upstream = proxy_stack
    LEDGER.live_usd = 1.0
    LEDGER.set_max_spend(1.0)
    status, body = _post(proxy.base_url + "/chat/completions", {
        "model": "gpt-6-luna",
        "messages": [{"role": "user", "content": "blocked"}],
    })
    assert status == 429
    assert "max-spend-usd" in body["error"]["message"]
    assert upstream.calls == []

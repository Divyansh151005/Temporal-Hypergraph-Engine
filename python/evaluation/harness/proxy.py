"""Local OpenAI-compatible metering proxy for competitor workers.

Workers receive a dummy key and ``OPENAI_BASE_URL=http://127.0.0.1:<port>/v1``.
The parent process keeps the real ``OPENAI_API_KEY``. Chat/Responses traffic is
fail-closed to ``gpt-6-luna`` with reasoning disabled, disk-cached, spend-capped,
and metered into ``CostLedger`` as role ``competitor_internal``. Embeddings are
served from the main-process MiniLM embedder at $0.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from hypergraph_evaluation.cache import (
    LEDGER,
    SpendCapExceeded,
    cache_dir_from_env,
    canonical_json,
    llm_cache_key,
    read_json,
    sha256_text,
    unwrap_cache_record,
    v2_path,
    write_v2,
)
from hypergraph_evaluation.harness.pricing import billed_completion_tokens, cost_usd, load_pricing

ALLOWED_MODEL = "gpt-6-luna"
COMPETITOR_ROLE = "competitor_internal"
MINILM_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MINILM_DIM = 384
PROXY_URL_ENV = "PHASE3_METERING_PROXY_URL"

_ACTIVE: "MeteringProxy | None" = None
_ACTIVE_LOCK = threading.Lock()


def normalize_model(model: str | None) -> str:
    raw = str(model or "").strip()
    if raw.startswith("openai/"):
        raw = raw.split("/", 1)[1]
    return raw


def active_proxy_url() -> str | None:
    env = (os.getenv(PROXY_URL_ENV) or "").strip()
    if env:
        return env.rstrip("/")
    with _ACTIVE_LOCK:
        if _ACTIVE is None:
            return None
        return _ACTIVE.base_url


def require_minilm_parent() -> None:
    model = (os.getenv("EMBEDDING_MODEL") or "").strip().lower()
    if model not in {"all-minilm-l6-v2", "sentence-transformers/all-minilm-l6-v2"}:
        raise SystemExit(
            "Stage B competitor runs require EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2"
        )


class MeteringProxy:
    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        upstream_base_url: str | None = None,
        upstream_api_key: str | None = None,
        cache_dir: Any = None,
        embedder: Any = None,
    ) -> None:
        self.host = host
        self.port = port
        self.upstream_base_url = (
            upstream_base_url
            or os.getenv("METERING_PROXY_UPSTREAM")
            or os.getenv("LLM_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        self.upstream_api_key = upstream_api_key if upstream_api_key is not None else (
            os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY") or ""
        )
        self.cache_dir = cache_dir if cache_dir is not None else cache_dir_from_env()
        self._embedder = embedder
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.upstream_calls = 0

    @property
    def base_url(self) -> str:
        if self._httpd is None:
            raise RuntimeError("metering proxy is not running")
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}/v1"

    def start(self) -> str:
        handler = _make_handler(self)
        self._httpd = ThreadingHTTPServer((self.host, self.port), handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="metering-proxy", daemon=True)
        self._thread.start()
        return self.base_url

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None

    def embedder(self) -> Any:
        if self._embedder is not None:
            return self._embedder
        from hypergraph_evaluation.embedder import shared_embedder

        embedder = shared_embedder()
        if embedder.dim != MINILM_DIM:
            raise RuntimeError(f"proxy embeddings require MiniLM {MINILM_DIM}-d, got {embedder.name} dim={embedder.dim}")
        self._embedder = embedder
        return embedder


def start_proxy(**kwargs: Any) -> MeteringProxy:
    global _ACTIVE
    proxy = MeteringProxy(**kwargs)
    url = proxy.start()
    os.environ[PROXY_URL_ENV] = url
    with _ACTIVE_LOCK:
        _ACTIVE = proxy
    return proxy


def stop_proxy() -> None:
    global _ACTIVE
    with _ACTIVE_LOCK:
        proxy = _ACTIVE
        _ACTIVE = None
    if proxy is not None:
        proxy.stop()
    os.environ.pop(PROXY_URL_ENV, None)


def _make_handler(proxy: MeteringProxy) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
            return

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path.rstrip("/")
            if path in {"/v1/models", "/models"}:
                self._json(200, {
                    "object": "list",
                    "data": [{"id": ALLOWED_MODEL, "object": "model", "owned_by": "phase3-proxy"}],
                })
                return
            if path in {"/health", "/v1/health"}:
                self._json(200, {"status": "ok"})
                return
            self._json(404, {"error": {"message": f"unknown path {path}", "type": "invalid_request_error"}})

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path.rstrip("/")
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            try:
                payload = json.loads(raw.decode() or "{}")
            except json.JSONDecodeError:
                self._json(400, {"error": {"message": "invalid JSON", "type": "invalid_request_error"}})
                return
            try:
                if path in {"/v1/chat/completions", "/chat/completions"}:
                    status, body, content_type = proxy.handle_chat(payload)
                elif path in {"/v1/responses", "/responses"}:
                    status, body, content_type = proxy.handle_responses(payload)
                elif path in {"/v1/embeddings", "/embeddings"}:
                    status, body, content_type = proxy.handle_embeddings(payload)
                else:
                    status, body, content_type = 404, {
                        "error": {"message": f"unknown path {path}", "type": "invalid_request_error"}
                    }, "application/json"
            except SpendCapExceeded as error:
                status, body, content_type = 429, {
                    "error": {"message": str(error), "type": "spend_cap", "code": "max_spend_usd"}
                }, "application/json"
            except Exception as error:  # noqa: BLE001
                status, body, content_type = 500, {
                    "error": {"message": f"{type(error).__name__}: {error}", "type": "proxy_error"}
                }, "application/json"
            if content_type == "text/event-stream":
                data = body if isinstance(body, (bytes, bytearray)) else str(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self._json(status, body)

        def _json(self, status: int, payload: Any) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return Handler


def _attach_proxy_methods() -> None:
    def handle_chat(self: MeteringProxy, payload: dict[str, Any]) -> tuple[int, Any, str]:
        return _handle_generation(self, payload, kind="chat")

    def handle_responses(self: MeteringProxy, payload: dict[str, Any]) -> tuple[int, Any, str]:
        return _handle_generation(self, payload, kind="responses")

    def handle_embeddings(self: MeteringProxy, payload: dict[str, Any]) -> tuple[int, Any, str]:
        raw_input = payload.get("input")
        if raw_input is None:
            return 400, {"error": {"message": "input is required", "type": "invalid_request_error"}}, "application/json"
        texts = raw_input if isinstance(raw_input, list) else [raw_input]
        texts = [str(item if not isinstance(item, list) else " ") for item in texts]
        embedder = self.embedder()
        vectors = [embedder.embed(text or " ") for text in texts]
        encoding = str(payload.get("encoding_format") or "float")
        data = []
        for index, vector in enumerate(vectors):
            values = [float(x) for x in list(vector)]
            if len(values) != MINILM_DIM:
                raise RuntimeError(f"embedder returned dim {len(values)}, expected {MINILM_DIM}")
            embedding: Any = values
            if encoding == "base64":
                import base64
                import struct

                embedding = base64.b64encode(struct.pack(f"<{len(values)}f", *values)).decode()
            data.append({"object": "embedding", "index": index, "embedding": embedding})
        LEDGER.record_live("embed", prompt_tokens=0, completion_tokens=0, cost_usd=0.0)
        return 200, {
            "object": "list",
            "data": data,
            "model": payload.get("model") or "all-MiniLM-L6-v2",
            "usage": {"prompt_tokens": 0, "total_tokens": 0},
        }, "application/json"

    MeteringProxy.handle_chat = handle_chat  # type: ignore[attr-defined]
    MeteringProxy.handle_responses = handle_responses  # type: ignore[attr-defined]
    MeteringProxy.handle_embeddings = handle_embeddings  # type: ignore[attr-defined]


_attach_proxy_methods()


def _handle_generation(proxy: MeteringProxy, payload: dict[str, Any], *, kind: str) -> tuple[int, Any, str]:
    model = normalize_model(payload.get("model"))
    if model != ALLOWED_MODEL:
        return 400, {
            "error": {
                "message": f"model must be {ALLOWED_MODEL}",
                "type": "invalid_request_error",
                "code": "model_not_allowed",
            }
        }, "application/json"
    forwarded = dict(payload)
    forwarded["model"] = ALLOWED_MODEL
    stream = bool(forwarded.pop("stream", False))
    if "max_tokens" in forwarded:
        if "max_completion_tokens" not in forwarded:
            forwarded["max_completion_tokens"] = forwarded["max_tokens"]
        forwarded.pop("max_tokens", None)
    if kind == "chat":
        forwarded["reasoning_effort"] = "none"
        forwarded.pop("reasoning", None)
        path = "/chat/completions"
    else:
        forwarded.pop("reasoning_effort", None)
        forwarded["reasoning"] = {"effort": "none"}
        path = "/responses"
    cache_key = llm_cache_key(
        model=ALLOWED_MODEL,
        base_url=proxy.upstream_base_url,
        role=COMPETITOR_ROLE,
        prompt_hash=sha256_text(kind),
        input_hash=sha256_text(canonical_json(forwarded)),
        temperature=float(forwarded.get("temperature") or 0.0),
        seed=forwarded.get("seed"),
    )
    cached = _read_cache(proxy, cache_key)
    if cached is not None:
        result, meta = cached
        LEDGER.record_hit(COMPETITOR_ROLE, equiv_usd=float(meta.get("cost_usd") or 0.0))
        return _maybe_stream(result, stream, kind)
    LEDGER.ensure_budget()
    result = _forward(proxy, path, forwarded)
    usage = _usage_from_result(result, kind)
    billed_out = billed_completion_tokens(usage)
    try:
        usd = cost_usd(
            load_pricing(),
            f"openai:{ALLOWED_MODEL}",
            int(usage.get("prompt_tokens") or 0),
            billed_out,
            cached_prompt_tokens=int(usage.get("cached_tokens") or 0),
            cache_write_tokens=int(usage.get("cache_write_tokens") or 0),
        )
    except (OSError, ValueError, KeyError):
        usd = 0.0
    LEDGER.record_live(
        COMPETITOR_ROLE,
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=billed_out,
        cost_usd=usd,
        cached_tokens=int(usage.get("cached_tokens") or 0),
        cache_write_tokens=int(usage.get("cache_write_tokens") or 0),
        reasoning_tokens=int(usage.get("reasoning_tokens") or 0),
        served_model=str(result.get("model") or ALLOWED_MODEL),
    )
    _write_cache(proxy, cache_key, result, usage, usd)
    return _maybe_stream(result, stream, kind)


def _maybe_stream(result: dict[str, Any], stream: bool, kind: str) -> tuple[int, Any, str]:
    if not stream:
        return 200, result, "application/json"
    if kind == "chat":
        chunk = {
            "id": result.get("id") or "chatcmpl-proxy",
            "object": "chat.completion.chunk",
            "created": result.get("created") or int(time.time()),
            "model": result.get("model") or ALLOWED_MODEL,
            "choices": [{
                "index": 0,
                "delta": {
                    "role": "assistant",
                    "content": (((result.get("choices") or [{}])[0].get("message") or {}).get("content") or ""),
                },
                "finish_reason": "stop",
            }],
        }
        body = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()
        return 200, body, "text/event-stream"
    body = f"data: {json.dumps(result)}\n\ndata: [DONE]\n\n".encode()
    return 200, body, "text/event-stream"


def _read_cache(proxy: MeteringProxy, key: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
    if not proxy.cache_dir:
        return None
    path = v2_path(proxy.cache_dir, key)
    if not path.exists():
        return None
    return unwrap_cache_record(read_json(path))


def _write_cache(proxy: MeteringProxy, key: str, result: dict[str, Any], usage: dict[str, Any], usd: float) -> None:
    if not proxy.cache_dir:
        return
    write_v2(v2_path(proxy.cache_dir, key), result, usage=usage, cost_usd=usd, served_model=str(result.get("model") or ""))


def _forward(proxy: MeteringProxy, path: str, payload: dict[str, Any]) -> dict[str, Any]:
    url = proxy.upstream_base_url.rstrip("/") + path
    data = json.dumps(payload).encode()
    headers = {"Content-Type": "application/json"}
    if proxy.upstream_api_key:
        headers["Authorization"] = f"Bearer {proxy.upstream_api_key}"
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    proxy.upstream_calls += 1
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            raw = response.read().decode()
    except urllib.error.HTTPError as error:
        detail = error.read().decode() if error.fp is not None else str(error)
        raise RuntimeError(f"upstream HTTP {error.code}: {detail[:500]}") from error
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise RuntimeError("upstream returned a non-object JSON body")
    return parsed


def _usage_from_result(result: dict[str, Any], kind: str) -> dict[str, Any]:
    usage = dict(result.get("usage") or {})
    if kind == "responses":
        prompt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        completion = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        usage["prompt_tokens"] = prompt
        usage["completion_tokens"] = completion
        usage["total_tokens"] = int(usage.get("total_tokens") or (prompt + completion))
    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    if isinstance(details, dict):
        usage["cached_tokens"] = int(details.get("cached_tokens") or usage.get("cached_tokens") or 0)
        usage["cache_write_tokens"] = int(details.get("cache_write_tokens") or usage.get("cache_write_tokens") or 0)
    completion_details = usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}
    if isinstance(completion_details, dict):
        usage["reasoning_tokens"] = int(completion_details.get("reasoning_tokens") or usage.get("reasoning_tokens") or 0)
    usage.setdefault("cached_tokens", 0)
    usage.setdefault("cache_write_tokens", 0)
    usage.setdefault("reasoning_tokens", 0)
    return usage

from __future__ import annotations

import base64
import http.client
import json
import time
import urllib.error
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from embedparity.core.engines import _http, request_body
from embedparity.core.guard import guarded

TIMEOUT_S = 600.0


@dataclass(frozen=True)
class Reply:
    status: int
    vectors: np.ndarray | None
    usage: int | None
    body: str | None
    seconds: float


def _vector(value: Any) -> Any:
    # encoding_format base64 sends little-endian float32 bytes in place of a list (DESIGN-HUNT 4, oracle E)
    if isinstance(value, str):
        return np.frombuffer(base64.b64decode(value), dtype="<f4").tolist()
    return value


def _rows(api: str, payload: Any, count: int) -> list[list[float]]:
    if api == "tei":
        return payload
    if api == "ollama":
        return payload["embeddings"]
    rows: list[Any] = [None] * count
    for item in payload["data"]:
        rows[item["index"]] = _vector(item["embedding"])
    return rows


def _usage(api: str, payload: Any) -> int | None:
    if api == "openai":
        return (payload.get("usage") or {}).get("prompt_tokens")
    if api == "ollama":
        return payload.get("prompt_eval_count")
    return None


def embed_raw(
    base_url: str, api: str, served_model: str, texts: Sequence[str], extra_body: Mapping[str, Any] | None = None
) -> Reply:
    path, body = request_body(api, served_model, texts, dict(extra_body or {}))
    started = time.monotonic()
    try:
        status, text = guarded(
            base_url, list(texts), lambda limit: _http("POST", base_url + path, body, timeout=limit), TIMEOUT_S
        )
    except (urllib.error.URLError, ConnectionError, TimeoutError, http.client.HTTPException) as error:
        # A dropped connection is a rejection, never a vector (FINDINGS M58)
        return Reply(0, None, None, f"{type(error).__name__}: {error}", time.monotonic() - started)
    seconds = time.monotonic() - started
    if status != 200:
        return Reply(status, None, None, text, seconds)
    try:
        payload = json.loads(text)
        rows = _rows(api, payload, len(texts))
        widths = {len(row) for row in rows if row is not None}
        if None in rows or len(rows) != len(texts) or len(widths) != 1:
            return Reply(-1, None, None, f"malformed rows: {len(rows)} rows, widths {sorted(widths)}", seconds)
        vectors = np.asarray(rows, dtype=np.float64)
    except (ValueError, KeyError, TypeError) as error:
        return Reply(-1, None, None, f"{type(error).__name__}: {error}: {text}", seconds)
    return Reply(200, vectors, _usage(api, payload), None, seconds)


def tokenize(base_url: str, engine: str, text: str) -> list[int] | None:
    # Request and response shapes read at each pin: TEI router/src/http/types.rs:537-571, llama.cpp server.cpp:229
    if engine == "tei":
        status, body = _http("POST", base_url + "/tokenize", {"inputs": text, "add_special_tokens": True})
        return [token["id"] for token in json.loads(body)[0]] if status == 200 else None
    if engine == "llamacpp":
        status, body = _http("POST", base_url + "/tokenize", {"content": text, "add_special": True})
        return list(json.loads(body)["tokens"]) if status == 200 else None
    return None


@dataclass(frozen=True)
class Route:
    engine: str
    path: str
    batch: bool = True


# DESIGN-HUNT 14.9: every embedding route each engine serves at its pin; the first is the one V1 used
ROUTES: dict[str, tuple[Route, ...]] = {
    "tei": (Route("tei", "/embed"), Route("tei", "/v1/embeddings")),
    "llamacpp": (
        Route("llamacpp", "/v1/embeddings"),
        Route("llamacpp", "/embeddings"),
        Route("llamacpp", "/embedding"),
    ),
    "ollama": (
        Route("ollama", "/api/embed"),
        Route("ollama", "/api/embeddings", batch=False),
        Route("ollama", "/v1/embeddings"),
    ),
    "vllm": (Route("vllm", "/v1/embeddings"), Route("vllm", "/v2/embed"), Route("vllm", "/pooling")),
    "sglang": (Route("sglang", "/v1/embeddings"), Route("sglang", "/encode")),
}


def route_body(route: Route, served_model: str, texts: Sequence[str]) -> dict[str, Any]:
    if route.path == "/embed":
        return {"inputs": list(texts), "truncate": True}
    if route.path == "/v1/embeddings":
        return {"model": served_model, "input": list(texts), "encoding_format": "float"}
    if route.path in ("/embeddings", "/embedding"):
        return {"input": list(texts)}
    if route.path == "/api/embed":
        return {"model": served_model, "input": list(texts)}
    if route.path == "/api/embeddings":
        return {"model": served_model, "prompt": texts[0]}
    if route.path == "/v2/embed":
        return {"model": served_model, "texts": list(texts), "embedding_types": ["float"]}
    if route.path == "/pooling":
        return {"model": served_model, "input": list(texts), "task": "embed"}
    if route.path == "/encode":
        return {"text": list(texts)}
    raise ValueError(f"Unknown route {route.path!r}")


def _route_rows(route: Route, payload: Any, count: int) -> tuple[list[Any], int | None]:
    if route.path == "/embed":
        return payload, None
    if route.path == "/v1/embeddings":
        return _rows("openai", payload, count), _usage("openai", payload)
    if route.path == "/api/embed":
        return payload["embeddings"], payload.get("prompt_eval_count")
    if route.path == "/api/embeddings":
        return [payload["embedding"]], None
    if route.path == "/v2/embed":
        return payload["embeddings"]["float"], None
    if route.path == "/encode":
        return [item["embedding"] for item in payload], None
    if route.path == "/pooling":
        ordered = sorted(payload["data"], key=lambda item: item["index"])
        return [item["data"] for item in ordered], _usage("openai", payload)
    rows: list[Any] = [None] * count
    for item in payload:
        # The native llama.cpp reply nests one pooled row per input; any other count is malformed
        if len(item["embedding"]) != 1:
            raise ValueError(f"input {item['index']}: {len(item['embedding'])} rows, expected one pooled row")
        rows[item["index"]] = item["embedding"][0]
    return rows, None


def _embed_once(
    base_url: str, route: Route, served_model: str, texts: Sequence[str], extra: Mapping[str, Any]
) -> Reply:
    body = {**route_body(route, served_model, texts), **extra}
    started = time.monotonic()
    url = base_url + route.path
    try:
        status, text = guarded(base_url, list(texts), lambda limit: _http("POST", url, body, timeout=limit), TIMEOUT_S)
    except (urllib.error.URLError, ConnectionError, TimeoutError, http.client.HTTPException) as error:
        return Reply(0, None, None, f"{type(error).__name__}: {error}", time.monotonic() - started)
    seconds = time.monotonic() - started
    if status != 200:
        return Reply(status, None, None, text, seconds)
    try:
        rows, usage = _route_rows(route, json.loads(text), len(texts))
        widths = {len(row) for row in rows if row is not None}
        if None in rows or len(rows) != len(texts) or len(widths) != 1:
            return Reply(-1, None, None, f"malformed rows: {len(rows)} rows, widths {sorted(widths)}", seconds)
        vectors = np.asarray(rows, dtype=np.float64)
    except (ValueError, KeyError, TypeError) as error:
        return Reply(-1, None, None, f"{type(error).__name__}: {error}: {text}", seconds)
    return Reply(200, vectors, usage, None, seconds)


def embed_route(
    base_url: str, route: Route, served_model: str, texts: Sequence[str], extra: Mapping[str, Any] | None = None
) -> Reply:
    if route.batch:
        return _embed_once(base_url, route, served_model, texts, dict(extra or {}))
    # A route that takes one input per request is sent one by one, and its replies joined in order
    replies = [_embed_once(base_url, route, served_model, [text], dict(extra or {})) for text in texts]
    failed = next((reply for reply in replies if reply.status != 200), None)
    if failed is not None:
        return failed
    widths = sorted({reply.vectors.shape[1] for reply in replies})
    if len(widths) != 1:
        # Ollama's legacy route can answer 200 with an empty vector; one width per batch, as for batched routes
        seconds = sum(reply.seconds for reply in replies)
        return Reply(-1, None, None, f"malformed rows: widths {widths} across single requests", seconds)
    vectors = np.concatenate([reply.vectors for reply in replies])
    return Reply(200, vectors, None, None, sum(reply.seconds for reply in replies))

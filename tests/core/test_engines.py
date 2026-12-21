from __future__ import annotations

import contextlib
import hashlib
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
from transformers import AutoTokenizer

import embedparity.core.engines as engines
from embedparity.core.engines import EngineStartError, InputsRejected, client_cut, embed, parse_rows, request_body

MINILM = ("sentence-transformers/all-MiniLM-L6-v2", "8b3219a92973c328a8e22fadcfa821b5dc75636a")
E5 = ("intfloat/multilingual-e5-large", "ab10c1a7f42e74530fe7ae5be82e6d4f11a719eb")
SECRET = "sk-not-a-real-key-7f3a"


class StubEngine:
    def __init__(self) -> None:
        self.shuffle = False
        self.batch_limit: int | None = None
        self.requests: list[tuple[str, dict, dict]] = []
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                pass

            def reply(self, status: int, payload) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub.requests.append((self.path, payload, dict(self.headers)))
                texts = payload["inputs"] if self.path == "/embed" else payload["input"]
                if any("BAD" in t for t in texts):
                    return self.reply(413, {"error": "input too long"})
                if stub.batch_limit is not None and len(texts) > stub.batch_limit:
                    return self.reply(500, {"error": "batch too large"})
                rows = [[math.nan if "NAN" in t else float(len(t)), 1.0] for t in texts]
                if self.path == "/embed":
                    return self.reply(200, rows)
                if self.path == "/api/embed":
                    return self.reply(200, {"embeddings": rows})
                data = [{"object": "embedding", "index": i, "embedding": row} for i, row in enumerate(rows)]
                self.reply(200, {"data": data[::-1] if stub.shuffle else data})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def stub():
    engine = StubEngine()
    yield engine
    engine.server.shutdown()


def test_request_body_per_api() -> None:
    assert request_body("tei", "m", ["a"], {}) == ("/embed", {"inputs": ["a"], "truncate": True})
    assert request_body("openai", "m", ["a"], {"truncate_prompt_tokens": -1}) == (
        "/v1/embeddings",
        {"model": "m", "input": ["a"], "encoding_format": "float", "truncate_prompt_tokens": -1},
    )
    assert request_body("ollama", "m", ["a"], {}) == ("/api/embed", {"model": "m", "input": ["a"]})
    with pytest.raises(ValueError, match="Unknown API"):
        request_body("grpc", "m", ["a"], {})


def test_openai_rows_are_placed_by_index() -> None:
    data = [{"index": 2, "embedding": [2.0]}, {"index": 0, "embedding": [0.0]}, {"index": 1, "embedding": [1.0]}]
    assert parse_rows("openai", json.dumps({"data": data}), 3) == [[0.0], [1.0], [2.0]]
    repeated = [{"index": 0, "embedding": [0.0]}, {"index": 0, "embedding": [1.0]}]
    with pytest.raises(ValueError, match="indices"):
        parse_rows("openai", json.dumps({"data": repeated}), 2)
    with pytest.raises(ValueError, match="indices"):
        parse_rows("openai", json.dumps({"data": data[:2]}), 3)
    with pytest.raises(ValueError, match="2 rows for 3"):
        parse_rows("tei", json.dumps([[0.0], [1.0]]), 3)


@pytest.mark.parametrize("api", ["tei", "openai", "ollama"])
def test_embed_keeps_input_order(stub: StubEngine, api: str) -> None:
    stub.shuffle = True
    texts = ["a" * n for n in range(1, 71)]
    vectors = embed(stub.url, api, "m", texts, 32)
    assert vectors.dtype == np.float32 and vectors.shape == (70, 2)
    assert vectors[:, 0].tolist() == [float(n) for n in range(1, 71)]
    assert [len(p["inputs" if api == "tei" else "input"]) for _, p, _ in stub.requests] == [32, 32, 6]


def test_embed_names_each_rejected_input(stub: StubEngine) -> None:
    texts = ["ok"] * 40 + ["BAD one"] + ["ok"] * 5 + ["BAD two"] + ["ok"] * 20 + ["BAD three"]
    with pytest.raises(InputsRejected) as raised:
        embed(stub.url, "openai", "m", texts, 32)
    # The second batch holds inputs 32 to 63; the third, with input 67, is never sent
    assert [r["index"] for r in raised.value.rejected] == [40, 46]
    assert raised.value.rejected[0]["status"] == 413


def test_embed_reports_a_batch_only_failure(stub: StubEngine) -> None:
    stub.batch_limit = 8
    with pytest.raises(InputsRejected) as raised:
        embed(stub.url, "openai", "m", ["ok"] * 10, 10)
    (only,) = raised.value.rejected
    assert only["index"] is None and only["status"] == 500 and "accepted alone" in only["note"]


def test_embed_refuses_non_finite_rows(stub: StubEngine) -> None:
    with pytest.raises(ValueError, match=r"Non-finite vectors at rows \[1\]"):
        embed(stub.url, "tei", "m", ["ok", "NAN"], 2)


def test_embed_sends_the_key_and_never_reports_it(stub: StubEngine) -> None:
    embed(stub.url, "openai", "m", ["ok"], 1, api_key=SECRET)
    assert stub.requests[0][2]["Authorization"] == f"Bearer {SECRET}"
    with pytest.raises(InputsRejected) as raised:
        embed(stub.url, "openai", "m", ["BAD"], 1, api_key=SECRET)
    assert SECRET not in str(raised.value) and SECRET not in json.dumps(raised.value.rejected)


def _tokenizer(repo: str, revision: str):
    # Pinned revisions: a fresh machine fetches the same files the cache holds
    return AutoTokenizer.from_pretrained(repo, revision=revision)


@pytest.mark.parametrize("pinned", [MINILM, E5], ids=["wordpiece", "sentencepiece"])
def test_client_cut_keeps_the_longest_fitting_prefix(pinned: tuple[str, str]) -> None:
    tokenizer = _tokenizer(*pinned)

    def count(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=True)["input_ids"])

    limit = 24
    texts = [
        "short claim",
        " ".join(["protein binding assays"] * 20),
        "Café au lait \U0001f44d\U0001f3fd  " * 10 + "中文文本" * 12,
    ]
    cut = client_cut(texts, tokenizer, count, limit)
    assert cut[0] == texts[0]
    for text, prefix in zip(texts[1:], cut[1:], strict=True):
        assert text.startswith(prefix) and prefix != text
        assert count(prefix) <= limit
        ends = sorted(
            {
                e
                for _, e in tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
                if e > 0
            }
        )
        longer = [e for e in ends if e > len(prefix)]
        assert count(text[: longer[0]]) > limit


def test_client_cut_obeys_the_engine_count() -> None:
    tokenizer = _tokenizer(*MINILM)

    def model_count(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=True)["input_ids"])

    def engine_count(text: str) -> int:
        return model_count(text) + 3

    text = " ".join(["protein binding assays"] * 20)
    (by_model,) = client_cut([text], tokenizer, model_count, 24)
    (by_engine,) = client_cut([text], tokenizer, engine_count, 24)
    assert engine_count(by_engine) <= 24 and len(by_engine) < len(by_model)


def test_container_is_removed_when_start_fails(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[tuple[str, ...]] = []

    def fake_docker(*args: str) -> str:
        calls.append(args)
        return "log line\n"

    def never_healthy(url: str, name: str) -> None:
        raise EngineStartError("stopped before it was healthy")

    monkeypatch.setattr(engines, "_docker", fake_docker)
    monkeypatch.setattr(engines, "_wait_healthy", never_healthy)
    with pytest.raises(EngineStartError), engines.container("vllm", "img@sha256:00", ["m"], 9, tmp_path / "e.log"):
        pytest.fail("the body must not run")
    name = calls[0][calls[0].index("--name") + 1]
    assert ("rm", "-f", name) in calls
    assert (tmp_path / "e.log").read_text() == "log line\n"


def _ollama_pins(layer: str) -> dict:
    return {
        "engines": {
            "ollama": {
                "images": {"serve": "img@sha256:00"},
                "library": {"minilm-l6": {"name": "all-minilm", "model_layer": layer}},
            }
        }
    }


@pytest.mark.parametrize("matches", [True, False])
def test_ollama_checks_the_pulled_model_layer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, matches: bool) -> None:
    blob = b"GGUF pretend weights"
    digest = hashlib.sha256(blob).hexdigest()
    layer = f"sha256:{digest}" if matches else "sha256:" + "0" * 64
    blobs = tmp_path / "ollama" / "models" / "blobs"
    blobs.mkdir(parents=True)
    (blobs / f"sha256-{digest}").write_bytes(blob)

    class Replies(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            body = json.dumps({"status": "success"} if self.path == "/api/pull" else {"details": {}}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Replies)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    @contextlib.contextmanager
    def fake_container(*args, **kwargs):
        yield f"http://127.0.0.1:{server.server_address[1]}", "name"

    monkeypatch.setattr(engines, "DATA", tmp_path)
    monkeypatch.setattr(engines, "container", fake_container)
    serving = engines.serve("ollama", _ollama_pins(layer), "minilm-l6", "m", "r", tmp_path, tmp_path, 9)
    if matches:
        with serving as served:
            assert served.served_model == "all-minilm" and served.settings["pull"] == {"status": "success"}
    else:
        with pytest.raises(EngineStartError, match="model layer"), serving:
            pytest.fail("a wrong layer must not serve")
    server.shutdown()


def test_ollama_pull_error_event_stops_the_cell() -> None:
    class Replies(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            body = b'{"status": "pulling manifest"}\n{"error": "pull model manifest: file does not exist"}\n'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Replies)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with pytest.raises(EngineStartError, match="file does not exist"):
        engines._pull_ollama(f"http://127.0.0.1:{server.server_address[1]}", "all-minilm")
    server.shutdown()


def test_serve_creates_mount_sources_before_docker(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: list[bool] = []

    @contextlib.contextmanager
    def fake_container(engine, image, args, port, log_path, *, docker_args=()):
        seen.extend((tmp_path / folder).is_dir() for folder in ("tei", "hf", "ollama", "llamacpp"))
        yield "http://127.0.0.1:9", "name"

    monkeypatch.setattr(engines, "DATA", tmp_path / "engines")
    tmp_path = tmp_path / "engines"
    monkeypatch.setattr(engines, "container", fake_container)
    monkeypatch.setattr(engines, "_get_json", lambda url, *args: {"model_dtype": "float16"})
    pins = {"engines": {"tei": {"images": {"serve": "img@sha256:00"}}}}
    with engines.serve("tei", pins, "k", "m", "r", tmp_path, tmp_path / "cell", 9):
        pass
    assert seen == [True, True, True, True] and (tmp_path / "cell").is_dir()


def test_convert_mounts_the_whole_hub_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runs: list[tuple[str, ...]] = []

    def fake_docker(*args: str) -> str:
        runs.append(args)
        raise RuntimeError("stop after the convert command")

    snapshot = tmp_path / "hub" / "models--org--m" / "snapshots" / "abc"
    monkeypatch.setattr(engines, "DATA", tmp_path / "engines")
    monkeypatch.setattr(engines, "_docker", fake_docker)
    pins = {"engines": {"llamacpp": {"images": {"serve": "s@sha256:00", "convert": "c@sha256:00"}}}}
    with (
        pytest.raises(RuntimeError, match="stop after"),
        engines.serve("llamacpp", pins, "k", "org/m", "abc", snapshot, tmp_path, 9),
    ):
        pytest.fail("the server must not start")
    (convert,) = runs
    assert f"{tmp_path / 'hub'}:/hub:ro" in convert
    assert "/hub/models--org--m/snapshots/abc" in convert


def test_a_server_that_stops_answering_is_given_up(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    class Stalls(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def do_GET(self) -> None:
            calls["n"] += 1
            if calls["n"] > 2:
                threading.Event().wait(1.0)
            self.send_response(503)
            self.send_header("Content-Length", "0")
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Stalls)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(engines, "_docker", lambda *args: "true")
    monkeypatch.setattr(engines, "HEALTH_PROBE_S", 0.2)
    monkeypatch.setattr(engines, "SILENT_PROBES", 3)
    monkeypatch.setattr(engines, "HEALTH_TIMEOUT_S", 20.0)
    monkeypatch.setattr(engines.time, "sleep", lambda seconds: None)
    with pytest.raises(EngineStartError, match="no answer to 3 probes"):
        engines._wait_healthy(f"http://127.0.0.1:{server.server_address[1]}/health", "stub")
    server.shutdown()


def test_an_engine_that_drops_the_connection_rejects_the_inputs() -> None:
    class Drops(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            self.close_connection = True
            self.connection.shutdown(2)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Drops)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with pytest.raises(InputsRejected) as raised:
        embed(f"http://127.0.0.1:{server.server_address[1]}", "openai", "m", ["a", "b"], 2)
    assert [r["index"] for r in raised.value.rejected] == [0, 1]
    assert all(r["status"] == 0 for r in raised.value.rejected)
    server.shutdown()


def test_a_failed_conversion_is_the_engine_failing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def fake_docker(*args: str) -> str:
        raise RuntimeError("docker run failed with 1:\nImportError: cannot import name 'runtime_version'")

    snapshot = tmp_path / "hub" / "models--org--m" / "snapshots" / "abc"
    monkeypatch.setattr(engines, "DATA", tmp_path / "engines")
    monkeypatch.setattr(engines, "_docker", fake_docker)
    pins = {"engines": {"llamacpp": {"images": {"serve": "s@sha256:00", "convert": "c@sha256:00"}}}}
    with (
        pytest.raises(EngineStartError, match="converter failed"),
        engines.serve("llamacpp", pins, "k", "org/m", "abc", snapshot, tmp_path / "cell", 9),
    ):
        pytest.fail("the server must not start")
    assert "runtime_version" in (tmp_path / "cell" / "convert.log").read_text()

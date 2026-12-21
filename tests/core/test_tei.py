from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

import embedparity.core.tei as tei
from embedparity.core.tei import ContainerOutOfMemory, TeiServer, embed, parse_backend, tei_server, tokenize

DIGEST = "sha256:65757d88aaaa"
IMAGE = "ghcr.io/huggingface/text-embeddings-inference:cpu-1.10.1"
CANDLE_LINE = '{"level":"INFO","message":"Starting Bert model on Cpu","target":"text_embeddings_backend_candle"}'
ORT_LINE = '{"level":"INFO","message":"Model ONNX weights downloaded in 1.2s","target":"text_embeddings_backend"}'
ORT_FAILED_LINE = (
    '{"level":"ERROR","message":"Could not start ORT backend: no output","target":"text_embeddings_backend"}'
)


@pytest.fixture(autouse=True)
def laptop_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    # The memory guard reads this machine's RAM; a 7 GiB CI runner would refuse the 8 GB default before the test runs
    pages = {"SC_PAGE_SIZE": 4096, "SC_PHYS_PAGES": 16 * 2**30 // 4096}
    monkeypatch.setattr(tei.os, "sysconf", lambda name: pages[name])


class StubTei:
    def __init__(self) -> None:
        self.unhealthy = 2
        self.health_calls = 0
        self.dtype = "float32"
        self.embed_status = 200
        self.short_response = False
        self.tokenize_status = 200
        # With a limit the stub answers as TEI 0.3.0: a batch over it is refused whatever `truncate` says
        self.v030_limit: int | None = None
        self.delays: dict[str, float] = {}
        self.embed_requests: list[dict] = []
        self.in_flight = self.most_in_flight = 0
        self.lock = threading.Lock()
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

            def do_GET(self) -> None:
                if self.path == "/health":
                    stub.health_calls += 1
                    self.reply(503 if stub.health_calls <= stub.unhealthy else 200, {})
                elif self.path == "/info":
                    self.reply(200, {"model_dtype": stub.dtype})
                else:
                    self.reply(200, {"openapi": "3.0.3"})

            def do_POST(self) -> None:
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                inputs = payload["inputs"]
                if self.path == "/embed":
                    with stub.lock:
                        stub.embed_requests.append(payload)
                        stub.in_flight += 1
                        stub.most_in_flight = max(stub.most_in_flight, stub.in_flight)
                    limit = stub.v030_limit
                    if isinstance(inputs, str):
                        threading.Event().wait(stub.delays.get(inputs, 0.0))
                        cut = len(inputs) if limit is None or not payload["truncate"] else min(len(inputs), limit)
                        rows = [[float(cut), 1.0]]
                    else:
                        rows = [[float(len(text)), 1.0] for text in inputs]
                    with stub.lock:
                        stub.in_flight -= 1
                    if limit is not None and isinstance(inputs, list) and any(len(t) > limit for t in inputs):
                        self.reply(413, {"error": "too long"})
                    else:
                        self.reply(stub.embed_status, rows[:-1] if stub.short_response else rows)
                else:
                    tokens = [[{"id": len(text), "text": text, "special": False}] for text in inputs]
                    self.reply(stub.tokenize_status, tokens if stub.tokenize_status == 200 else {"error": "no route"})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


class FakeDocker:
    def __init__(
        self, running: str = "true", digests: tuple[str, ...] = (f"ghcr.io/x@{DIGEST}",), oom: str = "false"
    ) -> None:
        self.oom = oom
        self.calls: list[tuple[str, ...]] = []
        self.running = running
        self.digests = list(digests)

    def __call__(self, *args: str) -> str:
        self.calls.append(args)
        if args[:2] == ("image", "inspect"):
            return json.dumps(self.digests)
        if args[:2] == ("run", "--rm"):
            return "Usage: text-embeddings-router"
        if args[0] == "inspect":
            return self.oom if "{{.State.OOMKilled}}" in args else self.running
        if args[0] == "logs":
            return CANDLE_LINE
        return ""


@pytest.fixture
def stub(monkeypatch: pytest.MonkeyPatch):
    server = StubTei()
    monkeypatch.setattr(tei.time, "sleep", lambda seconds: None)
    yield server
    server.server.shutdown()


def server_for(stub: StubTei, version: str = "1.10.1") -> TeiServer:
    return TeiServer(f"http://127.0.0.1:{stub.port}", IMAGE, version, "", {}, None, "candle", Path("log"))


def test_backend_is_read_from_the_log() -> None:
    assert parse_backend(CANDLE_LINE, "0.3.0") == "candle"
    assert parse_backend(ORT_LINE, "1.10.1") == "ort"
    assert parse_backend(ORT_FAILED_LINE + "\n" + CANDLE_LINE, "1.10.1") == "candle"
    with pytest.raises(ValueError, match="neither"):
        parse_backend(ORT_LINE, "1.0.0")
    with pytest.raises(ValueError, match="neither"):
        parse_backend(ORT_FAILED_LINE, "1.10.1")


def test_a_digest_mismatch_is_refused_before_any_container_starts(monkeypatch, tmp_path: Path) -> None:
    docker = FakeDocker(digests=("ghcr.io/x@sha256:other",))
    monkeypatch.setattr(tei, "_docker", docker)

    with (
        pytest.raises(ValueError, match="expected sha256:65757d88aaaa"),
        tei_server(IMAGE, DIGEST, "org/model", "abc", 1, tmp_path / "tei.log"),
    ):
        pass
    assert not any(call[:2] == ("run", "-d") for call in docker.calls)


def test_the_server_is_yielded_only_after_health(stub: StubTei, monkeypatch, tmp_path: Path) -> None:
    docker = FakeDocker()
    monkeypatch.setattr(tei, "_docker", docker)

    with tei_server(IMAGE, DIGEST, "org/model", "abc", stub.port, tmp_path / "tei.log") as server:
        assert stub.health_calls == 3
        assert server.backend == "candle" and server.version == "1.10.1"
        assert server.help_text.startswith("Usage") and server.openapi == {"openapi": "3.0.3"}

    run = next(call for call in docker.calls if call[:2] == ("run", "-d"))
    assert run[-1] == "--json-output" and "--revision" in run and "abc" in run
    assert run[run.index("--cpuset-cpus") + 1] == "0-3" and run[run.index("--memory") + 1] == "8g"
    assert docker.calls[-1][:2] == ("rm", "-f")
    assert (tmp_path / "tei.log").read_text(encoding="utf-8") == CANDLE_LINE


def hub_snapshot(hub: Path) -> Path:
    snapshot = hub / "models--org--model" / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    (hub / "blobs" / "ab").mkdir(parents=True)
    (hub / "blobs" / "ab" / "abcd").write_bytes(b"weights")
    (hub / "models--org--model" / "blobs").mkdir()
    (hub / "models--org--model" / "blobs" / "abcd").symlink_to("../../blobs/ab/abcd")
    (snapshot / "model.safetensors").symlink_to("../../blobs/abcd")
    return snapshot


def test_a_mounted_snapshot_replaces_the_hub_download(stub: StubTei, monkeypatch, tmp_path: Path) -> None:
    docker = FakeDocker()
    monkeypatch.setattr(tei, "_docker", docker)
    snapshot = hub_snapshot(tmp_path)

    with tei_server(IMAGE, DIGEST, "org/model", "abc", stub.port, tmp_path / "tei.log", mount=snapshot):
        pass

    run = next(call for call in docker.calls if call[:2] == ("run", "-d"))
    assert f"{tmp_path}:/hub:ro" in run
    assert run[run.index("--model-id") + 1] == "/hub/models--org--model/snapshots/abc" and "--revision" not in run


def test_a_memory_limit_near_the_machine_s_ram_is_refused_before_docker(
    stub: StubTei, monkeypatch, tmp_path: Path
) -> None:
    docker = FakeDocker()
    monkeypatch.setattr(tei, "_docker", docker)
    pages = {"SC_PAGE_SIZE": 4096, "SC_PHYS_PAGES": 16 * 2**30 // 4096}
    monkeypatch.setattr(tei.os, "sysconf", lambda name: pages[name])

    with (
        pytest.raises(ValueError, match="over three quarters of this machine's 16.0 GiB"),
        tei_server(IMAGE, DIGEST, "org/model", "abc", stub.port, tmp_path / "tei.log", memory="24g"),
    ):
        pass
    assert docker.calls == []
    assert tei.memory_bytes("24g") == 25769803776 and tei.memory_bytes("512m") == 2**29


def test_a_container_killed_for_memory_raises_its_own_error(stub: StubTei, monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(tei, "_docker", FakeDocker(running="false", oom="true"))

    with (
        pytest.raises(ContainerOutOfMemory, match="killed for memory before it was healthy"),
        tei_server(IMAGE, DIGEST, "org/model", "abc", stub.port, tmp_path / "tei.log"),
    ):
        pass


def test_a_container_stopped_for_another_reason_is_not_called_out_of_memory(
    stub: StubTei, monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(tei, "_docker", FakeDocker(running="false", oom="false"))

    with (
        pytest.raises(RuntimeError, match="stopped before it was healthy") as caught,
        tei_server(IMAGE, DIGEST, "org/model", "abc", stub.port, tmp_path / "tei.log"),
    ):
        pass
    assert not isinstance(caught.value, ContainerOutOfMemory)


def test_the_token_budget_reaches_docker_only_when_given(stub: StubTei, monkeypatch, tmp_path: Path) -> None:
    runs = []
    for budget in (None, 4096):
        docker = FakeDocker()
        monkeypatch.setattr(tei, "_docker", docker)
        with tei_server(IMAGE, DIGEST, "org/model", "abc", stub.port, tmp_path / "tei.log", max_batch_tokens=budget):
            pass
        runs.append(next(call for call in docker.calls if call[:2] == ("run", "-d")))

    assert "--max-batch-tokens" not in runs[0]
    assert runs[1][-3:] == ("--max-batch-tokens", "4096", "--json-output")


def test_the_cpu_set_and_memory_reach_docker(stub: StubTei, monkeypatch, tmp_path: Path) -> None:
    docker = FakeDocker()
    monkeypatch.setattr(tei, "_docker", docker)
    pages = {"SC_PAGE_SIZE": 4096, "SC_PHYS_PAGES": 64 * 2**30 // 4096}
    monkeypatch.setattr(tei.os, "sysconf", lambda name: pages[name])

    with tei_server(IMAGE, DIGEST, "org/model", "abc", stub.port, tmp_path / "tei.log", cpus="8,9", memory="24g"):
        pass

    run = next(call for call in docker.calls if call[:2] == ("run", "-d"))
    assert run[run.index("--cpuset-cpus") + 1] == "8,9" and run[run.index("--memory") + 1] == "24g"


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("absolute", "links to the absolute path"),
        ("outside-the-hub", "model.safetensors does not resolve to a file under"),
        ("dangling", "model.safetensors does not resolve to a file under"),
    ],
)
def test_a_snapshot_the_container_cannot_resolve_is_refused(case: str, message: str, monkeypatch, tmp_path) -> None:
    docker = FakeDocker()
    monkeypatch.setattr(tei, "_docker", docker)
    hub = tmp_path / "hub"
    snapshot = hub_snapshot(hub)
    (tmp_path / "outside").write_bytes(b"weights")
    link = {
        "absolute": str(hub / "blobs" / "ab" / "abcd"),
        "outside-the-hub": "../../../outside",
        "dangling": "../../blobs/ab/missing",
    }[case]
    repository_blob = hub / "models--org--model" / "blobs" / "abcd"
    repository_blob.unlink()
    repository_blob.symlink_to(link)
    assert (repository_blob.resolve() == (tmp_path / "outside").resolve()) == (case == "outside-the-hub")

    with (
        pytest.raises(ValueError, match=message),
        tei_server(IMAGE, DIGEST, "org/model", "abc", 1, tmp_path / "tei.log", mount=snapshot),
    ):
        pass

    assert not any(call[:2] == ("run", "-d") for call in docker.calls)


def test_an_early_exit_keeps_the_log_and_removes_the_container(stub: StubTei, monkeypatch, tmp_path: Path) -> None:
    docker = FakeDocker(running="false")
    monkeypatch.setattr(tei, "_docker", docker)

    with (
        pytest.raises(RuntimeError, match="stopped before it was healthy"),
        tei_server(IMAGE, DIGEST, "org/model", "abc", stub.port, tmp_path / "tei.log"),
    ):
        pass
    assert (tmp_path / "tei.log").exists()
    assert docker.calls[-1][:2] == ("rm", "-f")


def test_a_non_float32_server_is_refused(stub: StubTei, monkeypatch, tmp_path: Path) -> None:
    stub.dtype = "float16"
    docker = FakeDocker()
    monkeypatch.setattr(tei, "_docker", docker)

    with (
        pytest.raises(ValueError, match="float16"),
        tei_server(IMAGE, DIGEST, "org/model", "abc", stub.port, tmp_path / "tei.log"),
    ):
        pass
    assert docker.calls[-1][:2] == ("rm", "-f")


def test_embed_returns_rows_in_order(stub: StubTei) -> None:
    vectors = embed(server_for(stub), ["a", "bbb", "cc"], batch_size=2)

    assert vectors.dtype == np.float32
    np.testing.assert_array_equal(vectors[:, 0], [1.0, 3.0, 2.0])


def test_embed_raises_on_errors_and_short_responses(stub: StubTei) -> None:
    stub.embed_status = 500
    with pytest.raises(RuntimeError, match="returned 500"):
        embed(server_for(stub), ["a"], batch_size=1)
    stub.embed_status = 200
    stub.short_response = True
    with pytest.raises(ValueError, match="1 rows for 2 inputs"):
        embed(server_for(stub), ["a", "b"], batch_size=2)
    with pytest.raises(ValueError, match="between 1 and 32"):
        embed(server_for(stub), ["a"], batch_size=33)


def test_tei_0_3_0_gets_each_input_alone_and_at_once_in_input_order(stub: StubTei) -> None:
    stub.v030_limit = 3
    stub.delays = {"a": 0.3, "bbbbb": 0.1}
    vectors = embed(server_for(stub, version="0.3.0"), ["a", "bbbbb", "cc"], batch_size=2)

    np.testing.assert_array_equal(vectors[:, 0], [1.0, 3.0, 2.0])
    assert sorted(r["inputs"] for r in stub.embed_requests) == ["a", "bbbbb", "cc"]
    assert all(r["truncate"] for r in stub.embed_requests)
    assert stub.most_in_flight == 2


def test_tei_0_4_0_gets_whole_batches(stub: StubTei) -> None:
    embed(server_for(stub, version="0.4.0"), ["a", "bbb", "cc"], batch_size=2)

    assert [r["inputs"] for r in stub.embed_requests] == [["a", "bbb"], ["cc"]]


def test_tokenize_reads_ids_and_refuses_missing_routes(stub: StubTei) -> None:
    assert tokenize(server_for(stub), ["ab", "cde"]) == [[2], [3]]
    with pytest.raises(RuntimeError, match="no /tokenize"):
        tokenize(server_for(stub, version="0.6.0"), ["ab"])
    stub.tokenize_status = 404
    with pytest.raises(RuntimeError, match="404"):
        tokenize(server_for(stub), ["ab"])


def test_docker_calls_use_the_native_engine(monkeypatch) -> None:
    seen = []

    class Done:
        returncode, stdout, stderr = 0, "[]", ""

    monkeypatch.setattr(tei.subprocess, "run", lambda command, **kwargs: seen.append(command) or Done())
    tei._docker("images")

    assert seen == [["docker", "--context", "default", "images"]]


def test_progress_prints_at_most_once_a_second_and_ends_its_line(capsys, monkeypatch: pytest.MonkeyPatch) -> None:
    ticks = [0.0, 0.2, 0.5, 1.3, 1.4]
    monkeypatch.setattr(tei.time, "monotonic", lambda: ticks.pop(0) if len(ticks) > 1 else ticks[0])
    progress = tei.Progress("embed", 4)
    for _ in range(4):
        progress.advance(1)

    assert capsys.readouterr().err == "\rembed: 3/4, 2.3/s\rembed: 4/4, 2.9/s\n"

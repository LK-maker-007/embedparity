from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from embedparity.core import guard
from embedparity.core.guard import EngineStartError
from embedparity.core.tei import CLIENT_BATCH_LIMIT, DOCKER_CONTEXT, Progress

ENGINES = ("tei", "vllm", "sglang", "ollama", "llamacpp")
APIS = ("tei", "openai", "ollama")
API = {"tei": "tei", "vllm": "openai", "sglang": "openai", "ollama": "ollama", "llamacpp": "openai"}
INNER_PORT = {"tei": 80, "vllm": 8000, "sglang": 30000, "ollama": 11434, "llamacpp": 8080}
HEALTH = {"tei": "/health", "vllm": "/health", "sglang": "/health", "ollama": "/api/version", "llamacpp": "/health"}
# The one change each engine needs to return a vector for every SciFact input (DESIGN-PHASE3 section 4)
EXTRA_BODY: dict[str, dict[str, Any]] = {"vllm": {"truncate_prompt_tokens": -1}}
# The box runs every container on its GPU without limits; the laptop's CPU run (step S5) sets these instead
# The 4090 hosts' container runtime refuses vLLM v0.35.0's "cuda>=13.2" label on their CUDA 13.0 driver, which the
# L40S hosts with the same driver do not check; this switches off only that label check (FINDINGS P21)
GPU_ARGS: tuple[str, ...] = ("--gpus", "all", "-e", "NVIDIA_DISABLE_REQUIRE=1")
RUN_ARGS: tuple[str, ...] = GPU_ARGS
LIMIT_ARGS: tuple[str, ...] = ()
HEALTH_TIMEOUT_S = 1800.0
# A server that answered once and then answers none of this many 10 s probes has hung, as SGLang did (FINDINGS M57)
HEALTH_PROBE_S, SILENT_PROBES = 10.0, 6
REQUEST_TIMEOUT_S = 600.0
DATA = Path.home() / ".cache" / "embedparity" / "engines"
# Every container command of this process, in order, so a finding's reproduction repeats the exact one
LAUNCHED: list[list[str]] = []


class InputsRejected(RuntimeError):
    def __init__(self, rejected: list[dict[str, Any]]) -> None:
        super().__init__(f"{len(rejected)} inputs rejected; first: {rejected[0]}")
        self.rejected = rejected


class _BatchRejected(Exception):
    def __init__(self, status: int, body: str) -> None:
        super().__init__(status, body)
        self.status, self.body = status, body


@dataclass(frozen=True)
class Served:
    engine: str
    base_url: str
    served_model: str
    settings: dict[str, Any]
    limit: int | None
    log_path: Path


def _docker(*args: str) -> str:
    process = subprocess.run(["docker", "--context", DOCKER_CONTEXT, *args], capture_output=True, text=True)
    if process.returncode != 0:
        raise RuntimeError(
            f"docker {' '.join(args)} failed with {process.returncode}:\n{process.stdout}{process.stderr}"
        )
    return process.stdout + process.stderr


def pulled(images: Mapping[str, str]) -> bool:
    command = ["docker", "--context", DOCKER_CONTEXT, "image", "inspect", *images.values()]
    return subprocess.run(command, capture_output=True).returncode == 0


def _http(
    method: str,
    url: str,
    body: Any = None,
    headers: Mapping[str, str] | None = None,
    timeout: float = REQUEST_TIMEOUT_S,
) -> tuple[int, str]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        url, data=data, method=method, headers={"Content-Type": "application/json", **(headers or {})}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode("utf-8")


def _get_json(url: str, method: str = "GET", body: Any = None) -> Any:
    status, text = _http(method, url, body)
    if status != 200:
        raise RuntimeError(f"{method} {url} returned {status}: {text}")
    return json.loads(text)


def request_body(api: str, served_model: str, batch: Sequence[str], extra_body: Mapping[str, Any]) -> tuple[str, dict]:
    if api == "tei":
        return "/embed", {"inputs": list(batch), "truncate": True, **extra_body}
    if api == "openai":
        return "/v1/embeddings", {
            "model": served_model,
            "input": list(batch),
            "encoding_format": "float",
            **extra_body,
        }
    if api == "ollama":
        return "/api/embed", {"model": served_model, "input": list(batch), **extra_body}
    raise ValueError(f"Unknown API {api!r}, expected one of {APIS}")


def parse_rows(api: str, text: str, count: int) -> list[list[float]]:
    payload = json.loads(text)
    if api == "tei":
        rows = payload
    elif api == "ollama":
        rows = payload["embeddings"]
    else:
        # Rows are placed by their index field; the OpenAI schema does not promise list order
        indices = [item["index"] for item in payload["data"]]
        if sorted(indices) != list(range(count)):
            raise ValueError(f"/v1/embeddings returned indices {indices} for {count} inputs")
        rows = [None] * count
        for item in payload["data"]:
            rows[item["index"]] = item["embedding"]
    if len(rows) != count:
        raise ValueError(f"{api} returned {len(rows)} rows for {count} inputs")
    return rows


def _send(
    base_url: str, api: str, served_model: str, batch: Sequence[str], extra_body: Mapping[str, Any], headers: dict
) -> list[list[float]]:
    path, body = request_body(api, served_model, batch, extra_body)
    try:
        status, text = _http("POST", base_url + path, body, headers)
    except (urllib.error.URLError, ConnectionError, TimeoutError, http.client.HTTPException) as error:
        # An engine that dies mid-request rejects it with no status, as SGLang's crashed scheduler did (M58)
        raise _BatchRejected(0, f"{type(error).__name__}: {error}") from None
    if status != 200:
        raise _BatchRejected(status, text)
    return parse_rows(api, text, len(batch))


def embed(
    base_url: str,
    api: str,
    served_model: str,
    texts: Sequence[str],
    batch_size: int = CLIENT_BATCH_LIMIT,
    extra_body: Mapping[str, Any] | None = None,
    api_key: str | None = None,
    label: str = "embed",
) -> np.ndarray:
    if not 1 <= batch_size <= CLIENT_BATCH_LIMIT:
        raise ValueError(f"batch_size must be between 1 and {CLIENT_BATCH_LIMIT}, got {batch_size}")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    extra = dict(extra_body or {})
    rows: list[list[float]] = []
    progress = Progress(label, len(texts))
    for start in range(0, len(texts), batch_size):
        batch = list(texts[start : start + batch_size])
        try:
            rows.extend(_send(base_url, api, served_model, batch, extra, headers))
        except _BatchRejected as failed:
            # Each input of the failed batch is sent once on its own, so every rejected input is named
            rejected = []
            for offset, text in enumerate(batch):
                try:
                    _send(base_url, api, served_model, [text], extra, headers)
                except _BatchRejected as one:
                    rejected.append({"index": start + offset, "status": one.status, "body": one.body})
            if not rejected:
                rejected = [
                    {
                        "index": None,
                        "status": failed.status,
                        "body": failed.body,
                        "batch_start": start,
                        "note": "the batch was rejected, and each of its inputs was accepted alone",
                    }
                ]
            raise InputsRejected(rejected) from None
        progress.advance(len(batch))
    vectors = np.asarray(rows, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(texts):
        raise ValueError(f"Expected {len(texts)} rows of one width, got shape {vectors.shape}")
    bad = np.flatnonzero(~np.isfinite(vectors).all(axis=1))
    if bad.size:
        raise ValueError(f"Non-finite vectors at rows {bad.tolist()}")
    return vectors


def client_cut(texts: Sequence[str], tokenizer: Any, count: Callable[[str], int], limit: int) -> list[str]:
    cut = []
    for text in texts:
        if count(text) <= limit:
            cut.append(text)
            continue
        ends = [
            end for _, end in tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        ]
        ends = sorted({end for end in ends if end > 0})
        keep = len(ends) - 1
        # The cut is at a token boundary of the model's tokenizer, and the engine's own count must accept it
        while keep >= 0 and count(text[: ends[keep]]) > limit:
            keep -= 1
        if keep < 0:
            raise ValueError(f"No prefix of a {len(text)}-character input fits {limit} tokens")
        cut.append(text[: ends[keep]])
    return cut


def _wait_healthy(url: str, name: str) -> None:
    started = time.monotonic()
    answered, silent = False, 0
    while time.monotonic() - started < HEALTH_TIMEOUT_S:
        print(f"\rwaiting for {name}: {time.monotonic() - started:.0f} s", end="", file=sys.stderr, flush=True)
        if _docker("inspect", "--format", "{{.State.Running}}", name).strip() != "true":
            oom = _docker("inspect", "--format", "{{.State.OOMKilled}}", name).strip()
            raise EngineStartError(f"{name} stopped before it was healthy (OOMKilled={oom}):\n{_docker('logs', name)}")
        try:
            status, _ = _http("GET", url, timeout=HEALTH_PROBE_S)
            answered, silent = True, 0
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            status = 0
            silent += answered
            if silent >= SILENT_PROBES:
                raise EngineStartError(
                    f"{name} answered its health check, then no answer to {silent} probes in a row:\n"
                    f"{_docker('logs', name)}"
                ) from None
        if status == 200:
            print(file=sys.stderr, flush=True)
            return
        time.sleep(2.0)
    raise EngineStartError(f"{name} was not healthy after {HEALTH_TIMEOUT_S:.0f} s:\n{_docker('logs', name)}")


@contextmanager
def container(
    engine: str, image: str, args: Sequence[str], port: int, log_path: Path, *, docker_args: Sequence[str] = ()
) -> Iterator[tuple[str, str]]:
    # A box runs two lanes at once; the lane in the name lets one lane clean up after itself alone
    lane = os.environ.get("EMBEDPARITY_LANE", "")
    name = f"embedparity-{lane + '-' if lane else ''}{engine}-{uuid.uuid4().hex[:12]}"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    published = f"127.0.0.1:{port}:{INNER_PORT[engine]}"
    command = ["run", "-d", "--name", name, *RUN_ARGS, *LIMIT_ARGS, "-p", published, *docker_args, image, *args]
    LAUNCHED.append(command)
    _docker(*command)
    base_url = f"http://127.0.0.1:{port}"
    health = base_url + HEALTH[engine]

    def restart() -> None:
        # Same name and port, so every sender built on this URL reaches the new server
        _docker("rm", "-f", name)
        _docker(*command)
        _wait_healthy(health, name)

    try:
        _wait_healthy(health, name)
        watched = guard.Server(
            name, log_path.parent, restart, lambda: _state(name), lambda: _logs(name), lambda: _answers(health)
        )
        guard.register(base_url, watched)
        yield base_url, name
    finally:
        guard.unregister(base_url)
        log_path.write_text(_docker("logs", name), encoding="utf-8")
        _docker("rm", "-f", name)


def _state(name: str) -> dict[str, Any]:
    try:
        return json.loads(_docker("inspect", "--format", "{{json .State}}", name))
    except (RuntimeError, ValueError):
        # A container that is gone has no state; for the guard it is not running
        return {"Running": False}


def _logs(name: str) -> str:
    try:
        return _docker("logs", name)
    except RuntimeError as error:
        return str(error)


def _answers(url: str) -> bool:
    for _ in range(3):
        try:
            if _http("GET", url, timeout=HEALTH_PROBE_S)[0] == 200:
                return True
        except (urllib.error.URLError, ConnectionError, TimeoutError, http.client.HTTPException):
            continue
    return False


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def _pull_ollama(base_url: str, name: str) -> dict[str, Any]:
    request = urllib.request.Request(
        base_url + "/api/pull",
        data=json.dumps({"model": name}).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    last: dict[str, Any] = {}
    shown = 0.0
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
            # One JSON event per line, shown every 5 s; an error event ends the stream and fails the check below
            for line in response:
                last = json.loads(line)
                if time.monotonic() - shown >= 5.0 or last.get("status") == "success":
                    shown = time.monotonic()
                    done, total = last.get("completed", "-"), last.get("total", "-")
                    print(f"ollama pull {name}: {last.get('status')} {done}/{total}", file=sys.stderr, flush=True)
    except urllib.error.HTTPError as error:
        raise EngineStartError(f"ollama pull {name}: HTTP {error.code} {error.read().decode('utf-8')}") from None
    if last.get("status") != "success":
        raise EngineStartError(f"ollama pull {name} ended without success: {last}")
    return last


def log_lines(log: str, marker: str) -> list[str]:
    return [line for line in log.splitlines() if marker in line]


def startup_pairs(lines: Sequence[str]) -> dict[str, str]:
    pairs: dict[str, str] = {}
    for name, value in re.findall(r"(\w+)=('[^']*'|[^\s,()]+)", " ".join(lines)):
        pairs.setdefault(name, value.strip("'"))
    return pairs


@contextmanager
def serve(
    engine: str,
    pins: Mapping[str, Any],
    key: str,
    model: str,
    revision: str,
    snapshot: Path,
    out: Path,
    port: int,
    extra_args: Sequence[str] = (),
    env: Mapping[str, str] | None = None,
    model_dir: Path | None = None,
    gguf: Path | None = None,
) -> Iterator[Served]:
    images = pins["engines"][engine]["images"]
    # The hunter's settings (DESIGN-HUNT 6): flags after the engine's own arguments, variables through docker
    env_args = [arg for name, value in sorted((env or {}).items()) for arg in ("-e", f"{name}={value}")]
    log = out / f"{engine}.log"
    hf = (DATA / "hf").as_posix()
    # Two lanes of one box may serve one model at once: files an engine writes per model stay in its lane's folder
    lane = os.environ.get("EMBEDPARITY_LANE", "")
    tei_data, gguf_dir = (DATA / folder / lane if lane else DATA / folder for folder in ("tei", "llamacpp"))
    # Created here, so docker does not create a mount source as root, which then blocks its siblings
    for folder in (tei_data, DATA / "hf", DATA / "ollama", gguf_dir):
        folder.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    # DESIGN-HUNT 14.9: a local model copy (TEI) and a given GGUF file (llama.cpp) are the hunter's file paths
    if model_dir is not None and engine != "tei":
        raise ValueError(f"model_dir is implemented for tei only, not {engine!r}")
    if gguf is not None and engine != "llamacpp":
        raise ValueError(f"gguf is implemented for llamacpp only, not {engine!r}")
    if engine == "tei":
        source = ["--model-id", model, "--revision", revision] if model_dir is None else ["--model-id", "/model"]
        local = [] if model_dir is None else ["-v", f"{model_dir}:/model:ro"]
        with container(
            engine,
            images["serve"],
            [*source, *extra_args],
            port,
            log,
            docker_args=["-v", f"{tei_data}:/data", *local, *env_args],
        ) as (url, _):
            yield Served(engine, url, model, {"info": _get_json(url + "/info")}, None, log)
    elif engine == "vllm":
        with container(
            engine,
            images["serve"],
            [model, "--revision", revision, *extra_args],
            port,
            log,
            docker_args=["--ipc=host", "-v", f"{hf}:/root/.cache/huggingface", *env_args],
        ) as (url, name):
            lines = log_lines(_docker("logs", name), "Initializing a V1 LLM engine")
            settings = {"startup": lines, "config": startup_pairs(lines), "models": _get_json(url + "/v1/models")}
            yield Served(engine, url, model, settings, None, log)
    elif engine == "sglang":
        command = [
            "python3",
            "-m",
            "sglang.launch_server",
            "--model-path",
            model,
            "--revision",
            revision,
            "--is-embedding",
            "--allow-auto-truncate",
            "--host",
            "0.0.0.0",
            "--port",
            "30000",
            *extra_args,
        ]
        with container(
            engine,
            images["serve"],
            command,
            port,
            log,
            docker_args=["--ipc=host", "--shm-size", "32g", "-v", f"{hf}:/root/.cache/huggingface", *env_args],
        ) as (url, _):
            settings = {"model_info": _get_json(url + "/model_info"), "server_info": _get_json(url + "/server_info")}
            yield Served(engine, url, model, settings, None, log)
    elif engine == "ollama":
        library = pins["engines"]["ollama"]["library"][key]
        store = DATA / "ollama"
        with container(
            engine, images["serve"], [*extra_args], port, log, docker_args=["-v", f"{store}:/root/.ollama", *env_args]
        ) as (
            url,
            _,
        ):
            pulled = _pull_ollama(url, library["name"])
            # Ollama keeps each layer as models/blobs/sha256-<hex>; the GGUF itself is hashed, not the manifest
            blob = store / "models" / "blobs" / library["model_layer"].replace(":", "-")
            found = _sha256(blob) if blob.exists() else None
            if found != library["model_layer"].split(":", 1)[1]:
                raise EngineStartError(f"{library['name']}: model layer {found}, pinned {library['model_layer']}")
            show = _get_json(url + "/api/show", "POST", {"model": library["name"]})
            yield Served(engine, url, library["name"], {"pull": pulled, "show": show}, None, log)
    elif engine == "llamacpp" and gguf is not None:
        mounts = ["-v", f"{gguf.parent}:/models:ro"]
        base = ["-m", f"/models/{gguf.name}", "--embedding", "--host", "0.0.0.0", "--port", "8080"]
        with container(engine, images["serve"], base, port, out / "llamacpp-first.log", docker_args=mounts) as (
            url,
            _,
        ):
            n_ctx_train = _get_json(url + "/v1/models")["data"][0]["meta"]["n_ctx_train"]
        sized = [*base, "-ub", str(n_ctx_train), "-b", str(n_ctx_train), *extra_args]
        with container(engine, images["serve"], sized, port, log, docker_args=[*mounts, *env_args]) as (url, _):
            props, models = _get_json(url + "/props"), _get_json(url + "/v1/models")
            settings = {"props": props, "models": models, "n_ctx_train": n_ctx_train, "gguf_sha256": _sha256(gguf)}
            yield Served(engine, url, key, settings, int(props["default_generation_settings"]["n_ctx"]), log)
    elif engine == "llamacpp":
        # Snapshot files link into the repository's blobs/, which link on into the cache-wide blobs/ (tei.py)
        hub, repo = snapshot.parent.parent.parent, snapshot.parent.parent.name
        mounted = ["-v", f"{hub}:/hub:ro", "-v", f"{gguf_dir}:/out"]
        source = f"/hub/{repo}/snapshots/{snapshot.name}"
        convert = [images["convert"], "--convert", source, "--outfile", f"/out/{key}.gguf"]
        LAUNCHED.append(["run", "--rm", *LIMIT_ARGS, *mounted, *convert])
        try:
            convert_log = _docker(*LAUNCHED[-1])
        except RuntimeError as error:
            # The pinned converter is part of the engine's path, so its failure is the engine's (M59)
            (out / "convert.log").write_text(str(error), encoding="utf-8")
            raise EngineStartError(f"{key}: the pinned converter failed:\n{error}") from None
        (out / "convert.log").write_text(convert_log, encoding="utf-8")
        mounts = ["-v", f"{gguf_dir}:/models:ro"]
        base = ["-m", f"/models/{key}.gguf", "--embedding", "--host", "0.0.0.0", "--port", "8080"]
        with container(engine, images["serve"], base, port, out / "llamacpp-first.log", docker_args=mounts) as (
            url,
            _,
        ):
            n_ctx_train = _get_json(url + "/v1/models")["data"][0]["meta"]["n_ctx_train"]
        # The README's remedy for inputs over the physical batch: raise -ub, here to the model's trained context
        sized = [*base, "-ub", str(n_ctx_train), "-b", str(n_ctx_train), *extra_args]
        with container(engine, images["serve"], sized, port, log, docker_args=[*mounts, *env_args]) as (url, _):
            props, models = _get_json(url + "/props"), _get_json(url + "/v1/models")
            settings = {
                "props": props,
                "models": models,
                "n_ctx_train": n_ctx_train,
                "gguf_sha256": _sha256(gguf_dir / f"{key}.gguf"),
            }
            yield Served(engine, url, key, settings, int(props["default_generation_settings"]["n_ctx"]), log)
    else:
        raise ValueError(f"Unknown engine {engine!r}, expected one of {ENGINES}")


def llamacpp_count(base_url: str) -> Callable[[str], int]:
    def count(text: str) -> int:
        return len(_get_json(base_url + "/tokenize", "POST", {"content": text, "add_special": True})["tokens"])

    return count


_MANIFEST_TYPES = ", ".join(
    [
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    ]
)


def registry_digest(tagged: str) -> str:
    host, _, rest = tagged.partition("/")
    repository, _, tag = rest.rpartition(":")
    if host == "docker.io":
        token_url = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repository}:pull"
        api = "https://registry-1.docker.io"
    else:
        token_url, api = f"https://{host}/token?scope=repository:{repository}:pull", f"https://{host}"
    with urllib.request.urlopen(token_url, timeout=60) as response:
        token = json.load(response)["token"]
    request = urllib.request.Request(
        f"{api}/v2/{repository}/manifests/{tag}",
        method="HEAD",
        headers={"Authorization": f"Bearer {token}", "Accept": _MANIFEST_TYPES},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.headers["Docker-Content-Digest"]

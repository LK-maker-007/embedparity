from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

HEALTH_TIMEOUT_S = 3600.0
REQUEST_TIMEOUT_S = 600.0
CLIENT_BATCH_LIMIT = 32
DOCKER_CONTEXT = "default"
CPU_SET = "0-3"
MEMORY_LIMIT = "8g"
DATA_DIR = Path.home() / ".cache" / "embedparity" / "tei-data"
_CANDLE_START = re.compile(r"Starting \w+ model on")
_ORT_FAILED = "Could not start ORT backend"
_FIRST_ORT_VERSION = (1, 7, 2)
_FIRST_TOKENIZE_VERSION = (1, 0, 0)
_FIRST_BATCH_TRUNCATE_VERSION = (0, 4, 0)


class ContainerOutOfMemory(RuntimeError):
    pass


class Progress:
    def __init__(self, label: str, total: int) -> None:
        self.label, self.total, self.done = label, total, 0
        self.started = self.shown = time.monotonic()

    def advance(self, count: int) -> None:
        self.done += count
        now = time.monotonic()
        # One line rewritten in place at most once a second keeps a streamed log live without flooding it
        if now - self.shown >= 1.0 or self.done >= self.total:
            self.shown = now
            rate = self.done / max(now - self.started, 1e-9)
            end = "\n" if self.done >= self.total else ""
            print(f"\r{self.label}: {self.done}/{self.total}, {rate:.1f}/s", end=end, file=sys.stderr, flush=True)


@dataclass(frozen=True)
class TeiServer:
    base_url: str
    image: str
    version: str
    help_text: str
    info: dict[str, Any]
    openapi: dict[str, Any] | None
    backend: str
    log_path: Path


def _version_tuple(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def _image_version(image: str) -> str:
    match = re.search(r":cpu-(\d+\.\d+\.\d+)$", image)
    if match is None:
        raise ValueError(f"Expected a TEI CPU image tagged cpu-X.Y.Z, got {image}")
    return match.group(1)


def _docker(*args: str) -> str:
    process = subprocess.run(["docker", "--context", DOCKER_CONTEXT, *args], capture_output=True, text=True)
    if process.returncode != 0:
        raise RuntimeError(
            f"docker {' '.join(args)} failed with {process.returncode}:\n{process.stdout}{process.stderr}"
        )
    return process.stdout + process.stderr


def _request(method: str, url: str, body: Any = None) -> tuple[int, str]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
            return response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode("utf-8")


def parse_backend(log: str, version: str) -> str:
    if _CANDLE_START.search(log):
        return "candle"
    if _version_tuple(version) >= _FIRST_ORT_VERSION and _ORT_FAILED not in log:
        return "ort"
    raise ValueError(f"TEI {version} log shows neither a Candle start line nor a working ORT backend")


def memory_bytes(memory: str) -> int:
    match = re.fullmatch(r"([1-9][0-9]*)([kmg])", memory)
    if match is None:
        raise ValueError(f"{memory!r} is not a Docker memory size such as 8g")
    return int(match.group(1)) * 1024 ** ("kmg".index(match.group(2)) + 1)


def _wait_healthy(base_url: str, name: str) -> None:
    started = time.monotonic()
    deadline = started + HEALTH_TIMEOUT_S
    while time.monotonic() < deadline:
        print(
            f"\rwaiting for {name} to be healthy: {time.monotonic() - started:.0f} s",
            end="",
            file=sys.stderr,
            flush=True,
        )
        if _docker("inspect", "--format", "{{.State.Running}}", name).strip() != "true":
            logs = _docker("logs", name)
            if _docker("inspect", "--format", "{{.State.OOMKilled}}", name).strip() == "true":
                raise ContainerOutOfMemory(f"Container {name} was killed for memory before it was healthy:\n{logs}")
            raise RuntimeError(f"Container {name} stopped before it was healthy:\n{logs}")
        try:
            status, _ = _request("GET", base_url + "/health")
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            status = 0
        if status == 200:
            print(file=sys.stderr, flush=True)
            return
        time.sleep(2.0)
    raise TimeoutError(f"Container {name} was not healthy after {HEALTH_TIMEOUT_S} s")


def _get_json(url: str) -> dict[str, Any]:
    status, body = _request("GET", url)
    if status != 200:
        raise RuntimeError(f"GET {url} returned {status}: {body}")
    return json.loads(body)


@contextmanager
def tei_server(
    image: str,
    digest: str,
    model_id: str,
    revision: str,
    port: int,
    log_path: Path,
    *,
    mount: Path | None = None,
    cpus: str = CPU_SET,
    memory: str = MEMORY_LIMIT,
    max_batch_tokens: int | None = None,
) -> Iterator[TeiServer]:
    physical = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    # A limit near the machine's RAM lets one container push the whole machine into an out-of-memory kill
    if memory_bytes(memory) > 0.75 * physical:
        raise ValueError(f"--memory {memory} is over three quarters of this machine's {physical / 2**30:.1f} GiB")
    version = _image_version(image)
    repo_digests = json.loads(_docker("image", "inspect", "--format", "{{json .RepoDigests}}", image))
    if not any(entry.endswith(f"@{digest}") for entry in repo_digests):
        raise ValueError(f"{image} has digests {repo_digests}, expected {digest}")
    help_text = _docker("run", "--rm", image, "--help")

    name = f"embedparity-{uuid.uuid4().hex[:12]}"
    run = [
        "run",
        "-d",
        "--name",
        name,
        "--cpuset-cpus",
        cpus,
        "--memory",
        memory,
        "-p",
        f"127.0.0.1:{port}:80",
    ]
    # Passing arguments replaces the image's CMD ["--json-output"], so it is added back explicitly
    if mount is None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        run += ["-v", f"{DATA_DIR}:/data", image, "--model-id", model_id, "--revision", revision]
    else:
        hub, repository = mount.parent.parent.parent, mount.parent.parent.name
        if mount.parent.name != "snapshots" or not repository.startswith("models--"):
            raise ValueError(f"{mount} is not a snapshot directory inside a Hub cache")
        # Snapshot files link into the repository's blobs/, and new downloads link on into the cache-wide blobs/
        for path in mount.rglob("*"):
            if path.is_dir():
                continue
            hop, hops = path, 0
            while hop.is_symlink() and hops < 8:
                target = Path(os.readlink(hop))
                if target.is_absolute():
                    raise ValueError(f"{hop} links to the absolute path {target}, which the container cannot see")
                hop, hops = hop.parent / target, hops + 1
            if hop.is_symlink() or not hop.is_file() or not hop.resolve().is_relative_to(hub.resolve()):
                raise ValueError(f"{path} does not resolve to a file under {hub}")
        run += ["-v", f"{hub}:/hub:ro", image, "--model-id", f"/hub/{repository}/snapshots/{mount.name}"]
    if max_batch_tokens is not None:
        run += ["--max-batch-tokens", str(max_batch_tokens)]
    _docker(*run, "--json-output")
    try:
        base_url = f"http://127.0.0.1:{port}"
        _wait_healthy(base_url, name)
        info = _get_json(base_url + "/info")
        if info.get("model_dtype") != "float32":
            raise ValueError(f"TEI reports model_dtype {info.get('model_dtype')}, expected float32")
        yield TeiServer(
            base_url=base_url,
            image=image,
            version=version,
            help_text=help_text,
            info=info,
            openapi=_get_json(base_url + "/api-doc/openapi.json"),
            backend=parse_backend(_docker("logs", name), version),
            log_path=log_path,
        )
    finally:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(_docker("logs", name), encoding="utf-8")
        _docker("rm", "-f", name)


def _batches(texts: Sequence[str], batch_size: int) -> Iterator[list[str]]:
    if not 1 <= batch_size <= CLIENT_BATCH_LIMIT:
        raise ValueError(f"batch_size must be between 1 and {CLIENT_BATCH_LIMIT}, got {batch_size}")
    for start in range(0, len(texts), batch_size):
        yield list(texts[start : start + batch_size])


def sends_single_inputs(version: str) -> bool:
    return _version_tuple(version) < _FIRST_BATCH_TRUNCATE_VERSION


def embed(server: TeiServer, texts: Sequence[str], batch_size: int) -> np.ndarray:
    rows: list[list[float]] = []
    progress = Progress(f"embed via TEI {server.version}", len(texts))
    url, fields = server.base_url + "/embed", {"truncate": True, "normalize": True}
    for batch in _batches(texts, batch_size):
        if sends_single_inputs(server.version):
            # 0.3.0's batch branch drops `truncate`; it runs one embed per input concurrently, as this does
            with ThreadPoolExecutor(len(batch)) as pool:
                replies = list(pool.map(lambda text: _request("POST", url, {"inputs": text, **fields}), batch))
        else:
            replies = [_request("POST", url, {"inputs": batch, **fields})]
        vectors = []
        for status, body in replies:
            if status != 200:
                raise RuntimeError(f"/embed returned {status}: {body}")
            vectors.extend(json.loads(body))
        if len(vectors) != len(batch):
            raise ValueError(f"/embed returned {len(vectors)} rows for {len(batch)} inputs")
        rows.extend(vectors)
        progress.advance(len(batch))
    return np.asarray(rows, dtype=np.float32)


def tokenize(server: TeiServer, texts: Sequence[str]) -> list[list[int]]:
    if _version_tuple(server.version) < _FIRST_TOKENIZE_VERSION:
        raise RuntimeError(f"TEI {server.version} has no /tokenize route")
    ids: list[list[int]] = []
    progress = Progress(f"tokenize via TEI {server.version}", len(texts))
    for batch in _batches(texts, CLIENT_BATCH_LIMIT):
        status, body = _request("POST", server.base_url + "/tokenize", {"inputs": batch, "add_special_tokens": True})
        if status == 404:
            raise RuntimeError(f"TEI {server.version} answered 404 on /tokenize: {body}")
        if status != 200:
            raise RuntimeError(f"/tokenize returned {status}: {body}")
        sequences = json.loads(body)
        if len(sequences) != len(batch):
            raise ValueError(f"/tokenize returned {len(sequences)} rows for {len(batch)} inputs")
        ids.extend([token["id"] for token in sequence] for sequence in sequences)
        progress.advance(len(batch))
    return ids

from __future__ import annotations

import http.client
import json
import re
import threading
import time
import urllib.error
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

FIRST_LIMIT_S = 600.0
MIN_LIMIT_S = 60.0
LIMIT_RATIO = 20.0
LIMIT_AFTER = 20
UNSTABLE_AFTER = 3
FINDING_KINDS = ("errored", "hung", "died")
NO_ANSWER = (urllib.error.URLError, ConnectionError, TimeoutError, http.client.HTTPException)
ERROR_LINE = re.compile(
    r"\w*Error\b|\w*Exception\b|\bERROR\b|\bpanic|\bassert|\bFATAL\b|\bAborted\b|Segmentation fault"
)


class EngineStartError(RuntimeError):
    pass


class ServerUnstable(EngineStartError):
    pass


@dataclass
class Server:
    name: str
    out: Path
    restart: Callable[[], None]
    state: Callable[[], dict[str, Any]]
    logs: Callable[[], str]
    healthy: Callable[[], bool]
    lock: threading.Lock = field(default_factory=threading.Lock)
    generation: int = 0
    in_a_row: int = 0
    latencies: list[float] = field(default_factory=list)
    lost: int = 0
    restarts: bool = True
    fixed: float | None = None

    def limit(self) -> float:
        if self.fixed is not None:
            return self.fixed
        if len(self.latencies) < LIMIT_AFTER:
            return FIRST_LIMIT_S
        return max(MIN_LIMIT_S, LIMIT_RATIO * float(np.percentile(self.latencies, 99)))

    def answered(self, seconds: float) -> None:
        with self.lock:
            self.latencies.append(seconds)
            self.in_a_row = 0


SERVERS: dict[str, Server] = {}


def register(base_url: str, server: Server) -> None:
    SERVERS[base_url] = server


def unregister(base_url: str) -> None:
    SERVERS.pop(base_url, None)


def signature(logs: str, body: str | None) -> str:
    lines = [line for line in logs.splitlines() if ERROR_LINE.search(line)]
    text = lines[-1] if lines else (body or "no error line")
    # Numbers, addresses, paths and quoted values differ between runs of one fault; the words that name it do not
    text = re.sub(r"0x[0-9a-fA-F]+|\b[0-9a-f]{12,}\b", "#", text)
    text = re.sub(r"(/[\w.@-]+)+", "/…", text)
    text = re.sub(r"'[^']*'|\"[^\"]*\"", "'…'", text)
    text = re.sub(r"\d+(\.\d+)?", "#", text)
    return re.sub(r"\s+", " ", text).strip()[:300]


def _classify(server: Server, status: int | None) -> str:
    if not server.state().get("Running", False):
        return "died"
    if status is not None:
        return "errored"
    return "dropped" if server.healthy() else "hung"


def _record(server: Server, entry: dict[str, Any]) -> None:
    server.out.mkdir(parents=True, exist_ok=True)
    with (server.out / "loud.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _lose(
    server: Server,
    generation: int,
    status: int | None,
    body: str | None,
    texts: list[str],
    seconds: float,
    limit: float,
) -> None:
    kind = _classify(server, status)
    entry: dict[str, Any] = {"kind": kind, "status": status, "texts": texts, "body": body, "seconds": seconds}
    entry["limit"] = limit
    with server.lock:
        logs = server.logs()
        entry["signature"] = signature(logs, body)
        if kind in ("hung", "died") and generation == server.generation:
            server.lost += 1
            # The log goes to disk before the restart, which would replace it
            path = server.out / "loud" / f"{server.lost}.log"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(logs, encoding="utf-8")
            entry["log"] = str(path)
            server.in_a_row += 1
            if server.in_a_row >= UNSTABLE_AFTER:
                _record(server, {**entry, "restart_seconds": None})
                last = f"last {kind}: {entry['signature']}"
                raise ServerUnstable(f"{server.name}: {server.in_a_row} losses in a row, {last}")
            started = time.monotonic()
            if server.restarts:
                server.restart()
            server.generation += 1
            entry["restart_seconds"] = time.monotonic() - started if server.restarts else None
    _record(server, entry)


def guarded(
    base_url: str, texts: list[str], call: Callable[[float], tuple[int, str]], timeout: float
) -> tuple[int, str]:
    server = SERVERS.get(base_url)
    if server is None:
        return call(timeout)
    generation, started, limit = server.generation, time.monotonic(), server.limit()
    try:
        status, body = call(limit)
    except NO_ANSWER:
        _lose(server, generation, None, None, texts, time.monotonic() - started, limit)
        raise
    seconds = time.monotonic() - started
    if status == 200:
        server.answered(seconds)
    elif status >= 500:
        _lose(server, generation, status, body, texts, seconds, limit)
    return status, body

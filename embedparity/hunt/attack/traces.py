from __future__ import annotations

import json
import socket
import threading
import time
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np

from embedparity.core.gate import TAU
from embedparity.hunt.attack.client import Reply, Route, embed_route, route_body
from embedparity.hunt.attack.inputs import Probe
from embedparity.hunt.judge.oracles import OracleResult, row_cosines

# DESIGN-HUNT 14.9: trace sizes, times and the search budget, fixed before any run
MIN_EVENTS, MAX_EVENTS, HORIZON_MS, MAX_CANCEL_MS = 2, 40, 500, 50
CANCEL_SHARE = 0.2
SEEDS, ROUNDS, MUTANTS, TOP, REPLAYS = 100, 5, 50, 20, 3


@dataclass(frozen=True)
class Event:
    kind: Literal["send", "cancel"]
    at_ms: int
    probe: int
    cancel_ms: int | None = None


@dataclass(frozen=True)
class Trace:
    id: str
    events: tuple[Event, ...]


def _pool(probes: Sequence[Probe]) -> list[int]:
    return [i for i, p in enumerate(probes) if p.family in ("prefix", "natural")]


def _event(rng: np.random.Generator, pool: Sequence[int]) -> Event:
    probe = int(pool[int(rng.integers(len(pool)))])
    at_ms = int(rng.integers(HORIZON_MS + 1))
    if rng.random() < CANCEL_SHARE:
        return Event("cancel", at_ms, probe, int(rng.integers(1, MAX_CANCEL_MS + 1)))
    return Event("send", at_ms, probe)


def _ordered(events: Sequence[Event]) -> tuple[Event, ...]:
    return tuple(sorted(events, key=lambda e: (e.at_ms, e.probe, e.kind)))


def seed_traces(probes: Sequence[Probe], n: int, seed: int) -> list[Trace]:
    rng, pool = np.random.default_rng([seed, 11]), _pool(probes)
    out = []
    for index in range(n):
        size = int(rng.integers(MIN_EVENTS, MAX_EVENTS + 1))
        out.append(Trace(f"t{index}", _ordered([_event(rng, pool) for _ in range(size)])))
    return out


def mutate(trace: Trace, other: Trace, rng: np.random.Generator, probes: Sequence[Probe], name: str) -> Trace:
    events, pool = list(trace.events), _pool(probes)
    operator = ("timing", "event", "splice")[int(rng.integers(3))]
    if operator == "timing":
        events = [replace(e, at_ms=int(np.clip(e.at_ms + rng.normal(0, 50), 0, HORIZON_MS))) for e in events]
    elif operator == "event":
        action = int(rng.integers(3))
        if action == 0 and len(events) < MAX_EVENTS:
            events.append(_event(rng, pool))
        elif action == 1 and len(events) > MIN_EVENTS:
            events.pop(int(rng.integers(len(events))))
        else:
            at = int(rng.integers(len(events)))
            flipped = "send" if events[at].kind == "cancel" else "cancel"
            events[at] = replace(events[at], kind=flipped, cancel_ms=None if flipped == "send" else MAX_CANCEL_MS // 2)
    else:
        cut = len(events) // 2
        events = events[:cut] + list(other.events[len(other.events) // 2 :])
        events = events[:MAX_EVENTS] if len(events) >= MIN_EVENTS else list(trace.events)
    return Trace(name, _ordered(events))


def _cancel(base_url: str, route: Route, served_model: str, text: str, wait_ms: int, extra: Mapping[str, Any]) -> None:
    url = urllib.parse.urlsplit(base_url)
    body = json.dumps({**route_body(route, served_model, [text]), **extra}).encode("utf-8")
    head = (
        f"POST {route.path} HTTP/1.1\r\nHost: {url.hostname}:{url.port}\r\nContent-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n"
    ).encode("ascii")
    # The client sends the whole request and then hangs up without reading the reply
    with socket.create_connection((url.hostname, url.port), timeout=10) as connection:
        connection.sendall(head + body)
        time.sleep(wait_ms / 1000)


def execute(
    base_url: str, route: Route, served_model: str, trace: Trace, probes: Sequence[Probe], extra: Mapping[str, Any]
) -> dict[int, Reply]:
    replies: dict[int, Reply] = {}
    errors: list[BaseException] = []
    start = time.monotonic() + 0.05

    def run(position: int, event: Event) -> None:
        try:
            time.sleep(max(0.0, start + event.at_ms / 1000 - time.monotonic()))
            text = probes[event.probe].text
            if event.kind == "cancel":
                _cancel(base_url, route, served_model, text, event.cancel_ms or 0, extra)
            else:
                replies[position] = embed_route(base_url, route, served_model, [text], extra)
        except BaseException as error:
            errors.append(error)

    threads = [threading.Thread(target=run, args=(i, e), daemon=True) for i, e in enumerate(trace.events)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise RuntimeError(f"trace {trace.id}: an event failed") from errors[0]
    return replies


def judge(
    trace: Trace, replies: Mapping[int, Reply], solo: np.ndarray, probes: Sequence[Probe], tau: float = TAU
) -> OracleResult:
    names, rows, expected = [], [], []
    for position, reply in sorted(replies.items()):
        probe = trace.events[position].probe
        if reply.status != 200 or reply.vectors is None or not np.isfinite(solo[probe]).all():
            continue
        names.append(f"{trace.id}#{position}:{probes[probe].id}")
        rows.append(reply.vectors[0])
        expected.append(solo[probe])
    if not names:
        return OracleResult("C", (), np.zeros(0), {"completed": 0}, ())
    widths = {len(row) for row in rows} | {solo.shape[1]}
    if len(widths) != 1:
        return OracleResult("C", (), np.zeros(0), {"not_applicable": "wrong width"}, tuple(names))
    values = row_cosines(np.asarray(rows), np.asarray(expected))
    failing = tuple(n for n, v in zip(names, values, strict=True) if not np.isnan(v) and v < tau)
    detail = {"completed": len(names), "min": float(np.nanmin(values, initial=1.0)), "tau": tau}
    return OracleResult("C", failing, values, detail, tuple(names))


def score(result: OracleResult) -> float:
    finite = result.values[np.isfinite(result.values)] if len(result.values) else np.zeros(0)
    return float(1.0 - finite.min()) if finite.size else 0.0


def search(
    base_url: str,
    route: Route,
    served_model: str,
    probes: Sequence[Probe],
    solo: np.ndarray,
    out: Path,
    extra: Mapping[str, Any],
    seed: int = 0,
    seeds: int = SEEDS,
    rounds: int = ROUNDS,
    tau: float = TAU,
) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng([seed, 12])
    population = seed_traces(probes, seeds, seed)
    judged: dict[str, tuple[Trace, OracleResult]] = {}

    def run(trace: Trace) -> OracleResult:
        return judge(trace, execute(base_url, route, served_model, trace, probes, extra), solo, probes, tau)

    for round_index in range(rounds + 1):
        for trace in population:
            judged[trace.id] = (trace, run(trace))
        record = [
            {"trace": asdict(t), "failing": list(r.failing), "detail": r.detail}
            for t, r in (judged[t.id] for t in population)
        ]
        (out / f"round-{round_index}.json").write_text(json.dumps(record), encoding="utf-8")
        failing = sum(bool(judged[t.id][1].failing) for t in population)
        print(f"traces round {round_index}: {len(population)} run, {failing} failing", flush=True)
        if round_index == rounds:
            break
        # The highest-scoring traces seed the next round, as in DESIGN-HUNT 8a and GRIEF (FINDINGS A31)
        ranked = sorted(judged.values(), key=lambda item: score(item[1]), reverse=True)[:TOP]
        population = []
        for index in range(MUTANTS):
            parent = ranked[int(rng.integers(len(ranked)))][0]
            other = ranked[int(rng.integers(len(ranked)))][0]
            population.append(mutate(parent, other, rng, probes, f"r{round_index + 1}m{index}"))
    confirmed = []
    for trace, result in judged.values():
        if not result.failing:
            continue
        # A failing trace counts only when it fails again in 2 of 3 replays (DESIGN-HUNT 14.3)
        replays = [bool(run(trace).failing) for _ in range(REPLAYS)]
        entry = {
            "trace": asdict(trace),
            "failing": list(result.failing),
            "replays": replays,
            "confirmed": sum(replays) >= 2,
        }
        confirmed.append(entry)
    (out / "confirmed.json").write_text(json.dumps(confirmed), encoding="utf-8")
    return {"traces": len(judged), "failing": len(confirmed), "confirmed": sum(e["confirmed"] for e in confirmed)}

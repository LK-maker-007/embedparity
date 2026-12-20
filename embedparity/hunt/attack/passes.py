from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from embedparity.core.guard import EngineStartError
from embedparity.hunt.attack.client import Reply, embed_raw
from embedparity.hunt.attack.inputs import Probe

BATCH = 32
DUPLICATE_BATCH = 16
CONCURRENCY = (8, 32)
# Under load every input was sent beside up to 32 others, which took 85 of pmpnet's 101 minutes (FINDINGS P11).
# A fault that hits 1.5% of inputs is still met by 200 of them with 95% probability
UNDER_LOAD = 200
SEED = 0
# Apart from 0 (dropped connection) and -1 (malformed 200 body), both set by the client
NOT_SENT = -2


@dataclass(frozen=True)
class Target:
    engine: str
    base_url: str
    api: str
    served_model: str
    extra_body: dict[str, Any] = field(default_factory=dict)


@dataclass
class PassResult:
    name: str
    vectors: np.ndarray
    status: np.ndarray
    usage: np.ndarray
    seconds: float
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def accepted(self) -> np.ndarray:
        return self.status == 200


Send = Callable[[Sequence[str]], Reply]


def sender(target: Target) -> Send:
    def send(texts: Sequence[str]) -> Reply:
        return embed_raw(target.base_url, target.api, target.served_model, texts, target.extra_body)

    return send


class _Collector:
    def __init__(self, name: str, n: int) -> None:
        self.name, self.n = name, n
        self.rows: dict[int, np.ndarray] = {}
        self.status = np.full(n, NOT_SENT, dtype=np.int64)
        self.usage = np.full(n, -1, dtype=np.int64)
        self.bodies: dict[int, str] = {}
        self.started = time.monotonic()
        self.shown = 0.0

    def put(self, index: int, reply: Reply, row: np.ndarray | None) -> None:
        self.status[index] = reply.status
        if row is not None:
            self.rows[index] = row
        if reply.body is not None:
            self.bodies[index] = reply.body
        done = self.sent()
        if time.monotonic() - self.shown >= 5.0 or done == self.n:
            self.shown = time.monotonic()
            print(f"{self.name}: {done}/{self.n} ({time.monotonic() - self.started:.0f} s)", flush=True)

    def sent(self) -> int:
        return int(np.count_nonzero(self.status != NOT_SENT))

    def result(self, detail: dict[str, Any] | None = None) -> PassResult:
        widths = {row.shape[0] for row in self.rows.values()}
        width = max(widths) if widths else 0
        vectors = np.full((self.n, width), np.nan)
        for index, row in self.rows.items():
            vectors[index, : row.shape[0]] = row
        info = {"widths": sorted(widths), "bodies": {str(k): v for k, v in self.bodies.items()}, **(detail or {})}
        return PassResult(self.name, vectors, self.status, self.usage, time.monotonic() - self.started, info)


def _batch(send: Send, probes: Sequence[Probe], indices: Sequence[int], collector: _Collector) -> None:
    indices = list(indices)
    reply = send([probes[i].text for i in indices])
    if reply.status == 200 and reply.vectors is not None:
        for row, index in enumerate(indices):
            collector.put(index, reply, reply.vectors[row])
        return
    # Inputs rejected alone are recorded; the batch is resent without them, so the rest stay batched
    kept = []
    for index in indices:
        alone = send([probes[index].text])
        if alone.status == 200:
            kept.append(index)
        else:
            collector.put(index, alone, None)
    if kept and len(kept) < len(indices):
        _batch(send, probes, kept, collector)
    elif kept:
        for index in kept:
            collector.put(index, reply, None)


def batched(name: str, send: Send, probes: Sequence[Probe], batches: Sequence[Sequence[int]]) -> PassResult:
    collector = _Collector(name, len(probes))
    for indices in batches:
        _batch(send, probes, indices, collector)
    return collector.result({"batches": [list(map(int, b)) for b in batches]})


def alone(name: str, send: Send, probes: Sequence[Probe], order: Sequence[int]) -> PassResult:
    collector = _Collector(name, len(probes))
    for index in order:
        reply = send([probes[index].text])
        collector.put(index, reply, None if reply.vectors is None else reply.vectors[0])
        if reply.usage is not None:
            collector.usage[index] = reply.usage
    return collector.result({"order": [int(i) for i in order]})


def concurrent(
    name: str, send: Send, probes: Sequence[Probe], order: Sequence[int], threads: int, seed: int
) -> PassResult:
    # Natural inputs keep load apart from history; a set without them (mutants) draws from all its inputs
    pool = [p.text for p in probes if p.family == "natural"] or [p.text for p in probes]
    sent = [0] * threads
    errors: list[BaseException] = []
    stop = threading.Event()
    # Each probe leaves at the same instant as one request from every worker, so they overlap at the server
    release, settle = threading.Barrier(threads + 1), threading.Barrier(threads + 1)

    def background(worker: int) -> None:
        rng = np.random.default_rng([seed, worker])
        try:
            while True:
                release.wait()
                if stop.is_set():
                    return
                send([pool[int(rng.integers(len(pool)))]])
                sent[worker] += 1
                settle.wait()
        except threading.BrokenBarrierError:
            if not stop.is_set():
                errors.append(RuntimeError(f"worker {worker}: another thread broke the barrier"))
        except BaseException as error:
            # A failing worker breaks both barriers, so the pass fails instead of waiting forever
            errors.append(error)
            release.abort()
            settle.abort()

    workers = [threading.Thread(target=background, args=(w,), daemon=True) for w in range(threads)]
    for worker in workers:
        worker.start()
    collector = _Collector(name, len(probes))
    try:
        for index in order:
            release.wait()
            reply = send([probes[index].text])
            settle.wait()
            collector.put(index, reply, None if reply.vectors is None else reply.vectors[0])
            if reply.usage is not None:
                collector.usage[index] = reply.usage
    except threading.BrokenBarrierError:
        # A worker broke the barrier; its own error is raised below
        pass
    finally:
        # Whatever ended the loop, breaking both barriers releases every worker, so none is left waiting
        stop.set()
        release.abort()
        settle.abort()
        for worker in workers:
            worker.join()
    lost = next((error for error in errors if isinstance(error, EngineStartError)), None)
    if lost is not None:
        raise lost
    if errors:
        raise RuntimeError(f"{name}: a load worker failed") from errors[0]
    if collector.sent() < len(order):
        raise RuntimeError(f"{name}: the load barrier broke after {collector.sent()} inputs")
    return collector.result({"order": [int(i) for i in order], "background_requests": sum(sent)})


def duplicate(send: Send, probes: Sequence[Probe], seed: int) -> tuple[PassResult, PassResult]:
    order = np.random.default_rng([seed, 3]).permutation(len(probes))
    first, second = _Collector("duplicate-first", len(probes)), _Collector("duplicate-second", len(probes))
    for start in range(0, len(order), DUPLICATE_BATCH):
        chunk = [int(i) for i in order[start : start + DUPLICATE_BATCH]]
        reply = send([probes[i].text for i in chunk for _ in range(2)])
        if reply.status != 200 or reply.vectors is None:
            # As in a batched pass: inputs rejected as a pair are recorded, and the rest are resent as pairs
            kept = []
            for index in chunk:
                pair = send([probes[index].text] * 2)
                if pair.status == 200:
                    kept.append(index)
                else:
                    first.put(index, pair, None)
                    second.put(index, pair, None)
            chunk = kept
            reply = send([probes[i].text for i in chunk for _ in range(2)]) if chunk else reply
        for row, index in enumerate(chunk):
            if reply.status == 200 and reply.vectors is not None:
                first.put(index, reply, reply.vectors[2 * row])
                second.put(index, reply, reply.vectors[2 * row + 1])
            else:
                first.put(index, reply, None)
                second.put(index, reply, None)
    return first.result(), second.result()


def _apart(order: list[int], probes: Sequence[Probe]) -> list[int]:
    def group(index: int) -> int | None:
        probe = probes[index]
        return probe.meta.get("group") if probe.family == "prefix" else None

    order = list(order)
    for position in range(1, len(order)):
        here = group(order[position])
        if here is None or group(order[position - 1]) != here:
            continue
        # Swap in the next input that touches neither neighbour's group, so siblings are never adjacent
        for other in range(position + 1, len(order)):
            candidate = group(order[other])
            after = group(order[position + 1]) if position + 1 < len(order) else None
            if candidate != here and (candidate is None or candidate != after):
                order[position], order[other] = order[other], order[position]
                break
    return order


def plan(probes: Sequence[Probe], seed: int) -> dict[str, Any]:
    n = len(probes)
    rng = np.random.default_rng(seed)
    served = [list(range(start, min(start + BATCH, n))) for start in range(0, n, BATCH)]
    alone_order = _apart(rng.permutation(n).tolist(), probes)
    shuffled_order = rng.permutation(n).tolist()
    shuffled = [shuffled_order[start : start + BATCH] for start in range(0, n, BATCH)]
    permuted = [rng.permutation(batch).tolist() for batch in served]
    return {"served": served, "alone": alone_order, "shuffled": shuffled, "permuted": permuted}


def natural_batches(probes: Sequence[Probe]) -> list[list[int]]:
    natural = [index for index, probe in enumerate(probes) if probe.family == "natural"]
    return [natural[start : start + BATCH] for start in range(0, len(natural), BATCH)]


def run_all(
    send: Send,
    probes: Sequence[Probe],
    out: Path,
    seed: int = SEED,
    api: Mapping[str, Send] | None = None,
    load: bool = True,
) -> dict[str, PassResult]:
    out.mkdir(parents=True, exist_ok=True)
    layout = plan(probes, seed)
    (out / "plan.json").write_text(json.dumps(layout), encoding="utf-8")
    results: dict[str, PassResult] = {}

    def keep(result: PassResult) -> None:
        results[result.name] = result
        # Each pass is on disk as soon as it ends, so a later failure cannot lose it
        np.save(out / f"{result.name}.npy", result.vectors)
        np.save(out / f"{result.name}-status.npy", result.status)
        np.save(out / f"{result.name}-usage.npy", result.usage)
        record = {"seconds": result.seconds, **result.detail}
        (out / f"{result.name}.json").write_text(json.dumps(record), encoding="utf-8")

    keep(batched("served", send, probes, layout["served"]))
    keep(alone("alone", send, probes, layout["alone"]))
    keep(batched("shuffled", send, probes, layout["shuffled"]))
    keep(batched("permuted", send, probes, layout["permuted"]))
    keep(batched("repeat", send, probes, layout["served"]))
    for result in duplicate(send, probes, seed):
        keep(result)
    for threads in CONCURRENCY if load else ():
        keep(concurrent(f"concurrent-{threads}", send, probes, layout["alone"][:UNDER_LOAD], threads, seed))
    groups: dict[int, list[int]] = {}
    for index, probe in enumerate(probes):
        if probe.family == "prefix":
            groups.setdefault(probe.meta["group"], []).append(index)
    prefix_order = [index for group in sorted(groups) for index in sorted(groups[group])]
    keep(alone("prefix", send, probes, prefix_order))
    if api is not None:
        # DESIGN-HUNT 7 step 3: the dimensions field, then float, base64 and float again on one route
        batches = natural_batches(probes)
        keep(batched("dimensions", api["dimensions"], probes, batches))
        for name, key in (("e-float", "float"), ("e-base64", "base64"), ("e-float-again", "float")):
            keep(batched(name, api[key], probes, batches))
    return results


def statuses(results: Mapping[str, PassResult]) -> dict[str, dict[str, int]]:
    return {
        name: {
            "not sent" if code == NOT_SENT else str(code): int(count)
            for code, count in zip(*np.unique(r.status, return_counts=True), strict=True)
        }
        for name, r in results.items()
    }

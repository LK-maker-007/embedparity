from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from embedparity.core.engines import EXTRA_BODY, Served
from embedparity.core.gate import TAU
from embedparity.hunt.attack.client import Reply
from embedparity.hunt.attack.passes import SEED, plan
from embedparity.hunt.attack.traces import Event, Trace, execute, judge
from embedparity.hunt.judge.oracles import row_cosines
from embedparity.hunt.ledger import Finding
from embedparity.hunt.prove.bench import ATTEMPTS, Bench, fails_alone, route_of, send_for

TRIED_ALONE = 5
TRACE_BUDGET = 60
# The oracles one input can fail by itself, and so the ones whose input can be shrunk
ONE_INPUT = ("R", "P", "S7", "T", "D")
T = TypeVar("T")
BUDGET = 400


class _BudgetSpent(Exception):
    pass


def _split(items: list[T], parts: int) -> list[list[T]]:
    size, extra = divmod(len(items), parts)
    chunks, start = [], 0
    for index in range(parts):
        end = start + size + (1 if index < extra else 0)
        chunks.append(items[start:end])
        start = end
    return chunks


def ddmin(
    items: Sequence[T], fails: Callable[[list[T]], bool], budget: int = BUDGET
) -> tuple[list[T], dict[str, Any]]:
    calls = 0

    def test(candidate: list[T]) -> bool:
        nonlocal calls
        if calls >= budget:
            raise _BudgetSpent
        calls += 1
        return fails(candidate)

    current = list(items)
    if not test(current):
        raise ValueError("The full input does not fail, so there is nothing to shrink")
    parts = 2
    try:
        # Zeller and Hildebrandt's ddmin (TSE 2002): subsets first, then complements, then finer splits
        while len(current) >= 2:
            chunks = _split(current, min(parts, len(current)))
            subset = next((chunk for chunk in chunks if test(chunk)), None)
            if subset is not None:
                current, parts = subset, 2
                continue
            complement = None
            if len(chunks) > 2:
                for index in range(len(chunks)):
                    candidate = [item for j, chunk in enumerate(chunks) if j != index for item in chunk]
                    if test(candidate):
                        complement = candidate
                        break
            if complement is not None:
                current, parts = complement, max(parts - 1, 2)
                continue
            if len(chunks) >= len(current):
                break
            parts = min(len(current), 2 * len(chunks))
    except _BudgetSpent:
        return current, {"calls": calls, "budget": budget, "minimal": False}
    return current, {"calls": calls, "budget": budget, "minimal": True}


def _shrink_text(bench: Bench, finding: Finding, served: Served, text: str) -> dict[str, Any]:
    def broken(candidate: str) -> bool:
        return fails_alone(bench, finding, served, candidate) is True

    detail: dict[str, Any] = {}
    words = text.split()
    if len(words) > 1 and broken(" ".join(words)):
        words, detail["words"] = ddmin(words, lambda part: broken(" ".join(part)))
        text = " ".join(words)
    if len(text) > 1:
        letters, detail["characters"] = ddmin(list(text), lambda part: broken("".join(part)))
        text = "".join(letters)
    return {"unit": "input", "text": text, "characters": len(text), "words": len(text.split()), "detail": detail}


def _shrink_batch(bench: Bench, finding: Finding, served: Served, target: int) -> dict[str, Any] | None:
    send = send_for(finding, served)
    name = "shuffled" if finding.oracle == "S1" else "permuted" if finding.oracle == "S2" else "served"
    batch = next(batch for batch in plan(bench.probes, SEED)[name] if target in batch)
    text = bench.probes[target].text
    solo = send([text])
    if solo.status != 200:
        return None

    def broken(neighbours: list[int]) -> bool:
        order = [i for i in batch if i == target or i in neighbours]
        reply = send([bench.probes[i].text for i in order])
        if reply.status != 200 or reply.vectors is None:
            return False
        return bool(row_cosines(reply.vectors[[order.index(target)]], solo.vectors)[0] < TAU)

    others = [i for i in batch if i != target]
    if not broken(others):
        return None
    kept, detail = ddmin(others, broken)
    order = [i for i in batch if i == target or i in kept]
    texts = [bench.probes[i].text for i in order if i != target]
    return {"unit": "batch", "text": text, "neighbours": texts, "position": order.index(target), "detail": detail}


def _shrink_history(bench: Bench, finding: Finding, target: int) -> dict[str, Any] | None:
    group = bench.probes[target].meta.get("group")
    family = [i for i, p in enumerate(bench.probes) if p.family == "prefix" and p.meta["group"] == group]
    earlier = family[: family.index(target)]
    text = bench.probes[target].text

    def last(history: Sequence[int]) -> Reply:
        # What the server remembers is the fault here, so every candidate gets a server with no memory
        with bench.open(bench.engine, finding.config, finding.files) as served:
            send = send_for(finding, served)
            for i in history:
                send([bench.probes[i].text])
            return send([text])

    solo = last([])

    def broken(history: list[int]) -> bool:
        reply = last(history)
        return reply.status == 200 and bool(row_cosines(reply.vectors, solo.vectors)[0] < TAU)

    if solo.status != 200 or not earlier or not broken(earlier):
        return None
    kept, detail = ddmin(earlier, broken, budget=8)
    return {"unit": "history", "text": text, "earlier": [bench.probes[i].text for i in kept], "detail": detail}


def _shrink_trace(bench: Bench, finding: Finding) -> dict[str, Any]:
    saved = json.loads((Path(finding.source) / "confirmed.json").read_text(encoding="utf-8"))
    entry = next(entry["trace"] for entry in saved if entry["confirmed"])
    solo = np.load(Path(finding.source) / "alone.npy")
    route, extra = route_of(finding.engine, finding.route), EXTRA_BODY.get(finding.engine, {})

    def broken(events: list[Event]) -> bool:
        trace = Trace(entry["id"], tuple(events))
        # State left behind is the fault, so every candidate gets a server no other candidate has touched.
        # Timing decides these faults too, so one clean replay does not clear a candidate
        with bench.open(finding.engine, finding.config, finding.files) as served:
            url, name = served.base_url, served.served_model
            replies = (execute(url, route, name, trace, bench.probes, extra) for _ in range(ATTEMPTS))
            return any(judge(trace, reply, solo, bench.probes).failing for reply in replies)

    events = [Event(**event) for event in entry["events"]]
    if not broken(events):
        return {"unit": None, "reason": f"trace {entry['id']} did not fail again in {ATTEMPTS} replays"}
    kept, detail = ddmin(events, broken, budget=TRACE_BUDGET)
    return {"unit": "trace", "events": [asdict(event) for event in kept], "from": entry["id"], "detail": detail}


def shrink(bench: Bench, finding: Finding, served: Served, steady: Sequence[str]) -> dict[str, Any]:
    oracle = finding.oracle.split("/")[0]
    if oracle.startswith("A-"):
        return {"unit": None, "reason": "a setting that is ignored or misreported is already the smallest case"}
    if oracle == "C":
        return _shrink_trace(bench, finding)
    targets = sorted((bench.index[pid] for pid in steady), key=lambda i: len(bench.probes[i].text))[:TRIED_ALONE]
    if oracle in ONE_INPUT:
        for target in targets:
            if fails_alone(bench, finding, served, bench.probes[target].text):
                try:
                    small = _shrink_text(bench, finding, served, bench.probes[target].text)
                except ValueError as error:
                    return {"unit": None, "reason": f"the failure did not hold while shrinking: {error}"}
                return {**small, "from": bench.probes[target].id}
    if oracle in ("R", "S1", "S2"):
        for target in targets:
            small_batch = _shrink_batch(bench, finding, served, target)
            if small_batch is not None:
                return {**small_batch, "from": bench.probes[target].id}
    if oracle == "S5":
        for target in targets:
            small_history = _shrink_history(bench, finding, target)
            if small_history is not None:
                return {**small_history, "from": bench.probes[target].id}
    return {"unit": None, "reason": f"{finding.oracle} has no smaller case that fails by itself"}

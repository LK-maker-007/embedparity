from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from embedparity.core.engines import EXTRA_BODY, Served
from embedparity.hunt.attack.applied import effect, reported_check
from embedparity.hunt.attack.client import ROUTES, Reply, Route, tokenize
from embedparity.hunt.attack.flags import Config
from embedparity.hunt.attack.inputs import Probe
from embedparity.hunt.attack.passes import (
    SEED,
    PassResult,
    alone,
    batched,
    concurrent,
    duplicate,
    natural_batches,
    plan,
)
from embedparity.hunt.attack.paths import PathSpec, route_sender
from embedparity.hunt.base import api_senders
from embedparity.hunt.judge.declared import declaration
from embedparity.hunt.judge.evaluate import PAIRS, evaluate
from embedparity.hunt.judge.oracles import NORM_TOL, OracleResult, agree, row_cosines, sanity
from embedparity.hunt.ledger import DEFAULT, Finding

ATTEMPTS, NEEDED = 3, 2
SAMPLE, CONTROLS = 20, 40
E_PASSES = ("e-float", "e-base64", "e-float-again")
BY_MAJORITY = ("U", "N")
# These compare with the default path, the engine's own report or its tokenizer, not with a replayed pass
OWN_QUESTION = ("A-", "P", "T", "C")


Open = Callable[[str, Config, str], AbstractContextManager[Served]]


@dataclass
class Bench:
    engine: str
    probes: list[Probe]
    ref: np.ndarray
    floor: np.ndarray
    ref_ids: list[list[int]]
    counts: list[int]
    open: Open
    encode: Callable[[Sequence[str]], np.ndarray]
    reference_ids: Callable[[str], list[int]]
    paths: list[PathSpec] = field(default_factory=list)
    others: tuple[str, ...] = ()
    disputed: frozenset[str] = frozenset()
    says: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.index = {probe.id: i for i, probe in enumerate(self.probes)}


def route_of(engine: str, path: str) -> Route:
    return next(route for route in ROUTES[engine] if route.path == path)


def send_for(finding: Finding, served: Served) -> Callable[[Sequence[str]], Reply]:
    extra = {**EXTRA_BODY.get(finding.engine, {}), **finding.request}
    return route_sender(served.base_url, route_of(finding.engine, finding.route), served.served_model, extra)


def sample(bench: Bench, finding: Finding) -> list[int]:
    rng = np.random.default_rng(SEED)
    if finding.oracle.startswith("A-"):
        # A setting is judged on rows it must move: long inputs for a context limit, any input otherwise
        limit = int(finding.config.value or 0) if finding.kind == "context" else 0
        pool = [i for i, ids in enumerate(bench.ref_ids) if len(ids) > limit and bench.probes[i].text.strip()]
    else:
        pool = [bench.index[pid] for pid in finding.failing]
    return sorted(int(i) for i in rng.permutation(pool)[:SAMPLE])


def with_controls(bench: Bench, finding: Finding, chosen: Sequence[int]) -> list[int]:
    # U and N judge a row by what most rows do, so a replay of failing rows alone would change the verdict
    failing = set(finding.failing)
    others = [i for i, probe in enumerate(bench.probes) if probe.id not in failing]
    controls = np.random.default_rng([SEED, 1]).permutation(others)[:CONTROLS]
    return sorted({*chosen, *(int(i) for i in controls)})


def replay(
    bench: Bench, finding: Finding, served: Served, names: Iterable[str], chosen: Sequence[int]
) -> dict[str, PassResult]:
    send, wanted = send_for(finding, served), set(chosen)
    layout = plan(bench.probes, SEED)
    api = api_senders(finding.engine, served.base_url, served.served_model, bench.ref.shape[1])
    ordered = [i for i in layout["alone"] if i in wanted]

    def touched(batches: Sequence[Sequence[int]]) -> list[Sequence[int]]:
        # The original batch goes out whole: its other inputs can be the reason the chosen one fails
        return [batch for batch in batches if wanted & set(batch)]

    out: dict[str, PassResult] = {}
    for name in names:
        if name in out:
            continue
        if name in ("served", "repeat", "shuffled", "permuted"):
            batches = layout["served" if name == "repeat" else name]
            out[name] = batched(name, send, bench.probes, touched(batches))
        elif name == "alone":
            out[name] = alone(name, send, bench.probes, ordered)
        elif name.startswith("concurrent-"):
            out[name] = concurrent(name, send, bench.probes, ordered, int(name.split("-")[1]), SEED)
        elif name == "prefix":
            groups = {bench.probes[i].meta.get("group") for i in wanted if bench.probes[i].family == "prefix"}
            members = [i for i, p in enumerate(bench.probes) if p.family == "prefix" and p.meta["group"] in groups]
            out[name] = alone(name, send, bench.probes, members)
        elif name.startswith("duplicate-"):
            for half in duplicate(send, [bench.probes[i] for i in ordered], SEED):
                width = half.vectors.shape[1]
                rows, status = np.full((len(bench.probes), width), np.nan), np.full(len(bench.probes), -2)
                rows[ordered], status[ordered] = half.vectors, half.status
                out[half.name] = PassResult(half.name, rows, status, np.full(len(status), -1), half.seconds)
        else:
            sender = api["dimensions" if name == "dimensions" else "base64" if name == "e-base64" else "float"]
            out[name] = batched(name, sender, bench.probes, touched(natural_batches(bench.probes)))
    return out


def recheck(
    bench: Bench,
    finding: Finding,
    served: Served,
    chosen: Sequence[int],
    default: Mapping[str, PassResult] | None = None,
    shared: Mapping[tuple[str, str, str], Mapping[str, OracleResult]] | None = None,
) -> list[str]:
    oracle, _, which = finding.oracle.partition("/")
    ids = [probe.id for probe in bench.probes]
    if oracle == "A-reported":
        return list(reported_check(finding.config, served.settings).failing)
    if oracle == "A-declared":
        return list(declaration(bench.says, served.settings).failing)
    if oracle in ("A-effect", "P"):
        if default is None:
            raise ValueError(f"{finding.oracle} compares with the default path, whose vectors were not given")
        name = which or "served"
        here = replay(bench, finding, served, [name], chosen)[name]
        both = np.asarray([i for i in chosen if here.accepted[i] and default[name].accepted[i]], dtype=int)
        left, right = default[name].vectors[both], here.vectors[both]
        picked = [ids[i] for i in both]
        if left.shape != right.shape:
            return picked
        if oracle == "P":
            return list(agree("P", left, right, picked, finding.tau).failing)
        again = default["repeat"].vectors[both] if "repeat" in default else None
        return list(effect(finding.kind, finding.config.changed or "", left, right, picked, again).failing)
    if oracle == "T":
        texts = {i: bench.probes[i].text for i in chosen}
        return [ids[i] for i, t in texts.items() if tokenize(served.base_url, bench.engine, t) != bench.ref_ids[i]]
    judged = (shared or judge_together(bench, [finding], served))[_question(finding)]
    result = judged.get(finding.oracle)
    failing = set(result.failing) if result else set()
    if result and (oracle == "R" or finding.oracle in PAIRS):
        # The replay is judged at the loosest tolerance of its group; each finding keeps its own
        failing &= {pid for pid, value in zip(result.checked, result.values, strict=True) if value < finding.tau}
    return [ids[i] for i in chosen if ids[i] in failing]


def _needs(finding: Finding) -> tuple[str, ...]:
    oracle, _, which = finding.oracle.partition("/")
    if oracle.startswith("S7"):
        return (which,)
    single = {"R": ("served",), "N": ("served",), "U": ("alone",), "D": ("dimensions",), "E": E_PASSES}
    return single.get(oracle) or PAIRS[finding.oracle]


def _question(finding: Finding) -> tuple[str, str, str]:
    # U and N read a policy off most rows, so each gets its own rows; every other oracle can share one replay
    alone_with = finding.oracle if finding.oracle in BY_MAJORITY else ""
    return finding.route, json.dumps(finding.request, sort_keys=True), alone_with


def judge_together(
    bench: Bench, findings: Sequence[Finding], served: Served
) -> dict[tuple[str, str, str], dict[str, OracleResult]]:
    groups: dict[tuple[str, str, str], list[Finding]] = {}
    for finding in findings:
        if not finding.oracle.startswith(OWN_QUESTION):
            groups.setdefault(_question(finding), []).append(finding)
    out = {}
    for question, group in groups.items():
        names = list(dict.fromkeys(name for finding in group for name in _needs(finding)))
        wanted = {i for finding in group for i in sample(bench, finding)}
        if question[2]:
            wanted = set(with_controls(bench, group[0], sorted(wanted)))
        results = replay(bench, group[0], served, names, sorted(wanted))
        width = bench.ref.shape[1]
        tau = max(finding.tau for finding in group)
        out[question] = evaluate(
            results, bench.probes, bench.ref, bench.floor, width, ref_counts=bench.counts, model_check=False, tau=tau
        )
    return out


def baseline(bench: Bench, findings: Sequence[Finding], files: str = "hub") -> dict[str, PassResult]:
    wanted = sorted({i for finding in findings for i in sample(bench, finding)})
    like = Finding(bench.engine, "", "", "R", DEFAULT, "", Config(bench.engine), ROUTES[bench.engine][0].path,
                   {}, files, (), "")  # fmt: skip
    names = ["served", "alone", *(["repeat"] if any(f.kind == "dtype" for f in findings) else [])]
    with bench.open(bench.engine, like.config, files) as served:
        return replay(bench, like, served, names, wanted)


def by_server(findings: Sequence[Finding]) -> list[tuple[Finding, list[Finding]]]:
    groups: dict[str, list[Finding]] = {}
    for finding in findings:
        groups.setdefault(repr((finding.config, finding.files)), []).append(finding)
    return [(group[0], group) for group in groups.values()]


def off_length(served: np.ndarray, expected: np.ndarray) -> bool:
    # Both policies are fine, unit length and the reference's own; a vector that follows neither is not
    return bool(np.minimum(np.abs(served - 1), np.abs(served - expected))[0] > NORM_TOL)


def fails_alone(bench: Bench, finding: Finding, served: Served, text: str) -> bool | None:
    # A wrong width on the dimensions pass only shows when the dimensions field is sent
    oracle = "D" if finding.oracle == "S7/dimensions" else finding.oracle.split("/")[0]
    if oracle == "T":
        return tokenize(served.base_url, finding.engine, text) != bench.reference_ids(text)
    if oracle == "D":
        width = bench.ref.shape[1]
        reply = api_senders(finding.engine, served.base_url, served.served_model, width)["dimensions"]([text])
        expected = bench.encode([text])[:, : width // 2]
    else:
        reply = send_for(finding, served)([text])
        expected = bench.encode([text])
    if reply.status != 200 or reply.vectors is None:
        # A refusal is not a wrong vector
        return None
    if reply.vectors.shape != expected.shape or sanity(reply.vectors, ["x"], expected.shape[1]).failing:
        return True
    if oracle == "N":
        return off_length(np.linalg.norm(reply.vectors, axis=1), np.linalg.norm(expected, axis=1))
    return False if oracle == "S7" else bool(row_cosines(reply.vectors, expected.astype(np.float64))[0] < finding.tau)

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mteb
import numpy as np
from mteb._create_dataloaders import _retrieval_texts
from mteb.types import PromptType

from embedparity.core import guard
from embedparity.core.engines import InputsRejected
from embedparity.hunt.judge.oracles import NORM_TOL, norms, row_cosines

BENCHMARKS = ("MTEB(eng, v2)", "MTEB(Multilingual, v2)")
# DESIGN-HUNT 14.17.5: the largest corpus scanned, the texts drawn per task, and the time a whole score may take
CAP_DOCUMENTS = 60_000
BOX_SAMPLE = (500, 500)
SMALL_SAMPLE = (100, 100)
SCORE_SECONDS = 1800.0
SEED = 0
CHUNK = 32
Z95 = 1.959963984540054
Encode = Callable[[Sequence[str]], np.ndarray]


@dataclass(frozen=True)
class Plan:
    task: str
    subsets: tuple[str, ...]


@dataclass(frozen=True)
class Sent:
    served: dict[str, np.ndarray]
    lost: tuple[str, ...]
    seconds: float
    unstable: str | None


def documents(metadata: Any) -> int | None:
    stats = metadata.descriptive_stats or {}
    split = (metadata.eval_splits or ["test"])[0]
    found = stats.get(split, {}) if isinstance(stats, dict) else {}
    counted = (found.get("documents_statistics") or found.get("corpus_statistics") or {}).get("num_texts")
    return counted or found.get("num_documents")


def languages(name: str) -> list[str] | None:
    try:
        return list(mteb.get_model_meta(name).languages or []) or None
    except KeyError:
        # A model MTEB does not list, such as an ungated mirror, is scanned on every subset
        return None


def eligible(languages: Sequence[str] | None) -> tuple[list[Plan], dict[str, str]]:
    plans: list[Plan] = []
    dropped: dict[str, str] = {}
    for benchmark in BENCHMARKS:
        for task in mteb.get_benchmark(benchmark).tasks:
            meta = task.metadata
            if meta.type != "Retrieval" or meta.name in dropped or any(p.task == meta.name for p in plans):
                continue
            size = documents(meta)
            if size is None:
                dropped[meta.name] = "no document count in mteb's statistics"
                continue
            if size > CAP_DOCUMENTS:
                dropped[meta.name] = f"{size} documents, over the cap of {CAP_DOCUMENTS}"
                continue
            spoken = (
                meta.eval_langs
                if isinstance(meta.eval_langs, dict)
                else dict.fromkeys(task.hf_subsets, meta.eval_langs)
            )
            subsets = [s for s in task.hf_subsets if not languages or set(spoken.get(s, ())) <= set(languages)]
            # A subset counts only when the model claims every language in it, so a pair with another language is out
            if not subsets:
                dropped[meta.name] = "no subset is wholly in the model's languages"
                continue
            plans.append(Plan(meta.name, tuple(subsets)))
    return plans, dropped


def texts(plan: Plan, prefix: Mapping[str, str], wanted: tuple[int, int], seed: int = SEED) -> tuple[list[str], int]:
    task = mteb.get_task(plan.task, hf_subsets=list(plan.subsets))
    task.load_data()
    pools: dict[str, dict[str, None]] = {"query": {}, "document": {}}
    for subset in task.hf_subsets:
        for split in task.eval_splits:
            part = task.dataset[subset][split]
            for kind, rows, prompt in (
                ("query", part["queries"], PromptType.query),
                ("document", part["corpus"], PromptType.document),
            ):
                pools[kind].update(
                    dict.fromkeys(prefix.get(kind, "") + text for text in _retrieval_texts(rows, prompt))
                )
    rng = np.random.default_rng(seed)
    drawn: list[str] = []
    for kind, count in zip(("query", "document"), wanted, strict=True):
        pool = list(pools[kind])
        picks = sorted(rng.choice(len(pool), size=min(count, len(pool)), replace=False)) if pool else []
        drawn += [pool[int(i)] for i in picks]
    # The whole task's cost is every distinct text a full score embeds, which is what the encoder caches
    return list(dict.fromkeys(drawn)), len(set(pools["query"]) | set(pools["document"]))


def send(chosen: Sequence[str], encode: Encode) -> Sent:
    served: dict[str, np.ndarray] = {}
    lost: list[str] = []
    unstable = None
    started = time.monotonic()
    for start in range(0, len(chosen), CHUNK):
        chunk = list(chosen[start : start + CHUNK])
        try:
            served.update(zip(chunk, encode(chunk), strict=True))
        except InputsRejected:
            lost += chunk
        except guard.ServerUnstable as error:
            lost += list(chosen[start:])
            unstable = str(error)
            break
    return Sent(served, tuple(lost), time.monotonic() - started, unstable)


def loud_lines(base_url: str) -> list[dict[str, Any]]:
    server = guard.SERVERS.get(base_url)
    path = server.out / "loud.jsonl" if server is not None else None
    if path is None or not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def affected(
    oracle: str,
    chosen: Sequence[str],
    sent: Sent,
    ref: Mapping[str, np.ndarray],
    tau: float,
    loud: set[str],
) -> tuple[int, int]:
    if oracle.startswith("L"):
        return sum(text in loud for text in chosen), len(chosen)
    have = [text for text in chosen if text in sent.served]
    if not have:
        return 0, 0
    served = np.stack([sent.served[text] for text in have]).astype(np.float64)
    expected = np.stack([ref[text] for text in have]).astype(np.float64)
    if served.shape != expected.shape:
        return len(have), len(have)
    if oracle == "N":
        return len(norms(served, expected, have).failing), len(have)
    if oracle == "lengths":
        # A normalisation setting changes only lengths, which cosine cannot see
        mine, theirs = np.linalg.norm(served, axis=1), np.linalg.norm(expected, axis=1)
        return int(np.count_nonzero(np.abs(mine - theirs) > NORM_TOL * theirs)), len(have)
    # R and P are judged as the hunt judged them; any other oracle by what retrieval sees, the cosine to the reference
    return int(np.count_nonzero(row_cosines(served, expected) < tau)), len(have)


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    share, z2 = k / n, Z95**2
    centre = (share + z2 / (2 * n)) / (1 + z2 / n)
    half = Z95 * math.sqrt(share * (1 - share) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def choose(rates: Mapping[str, float], sizes: Mapping[str, int], speed: float) -> tuple[str | None, str]:
    hit = {task: rate for task, rate in rates.items() if rate > 0}
    if not hit:
        return None, "nothing fires: no sampled text of any scanned task triggered it"
    fits = {task: rate for task, rate in hit.items() if speed > 0 and sizes[task] / speed <= SCORE_SECONDS}
    if not fits:
        return None, f"not measured: too slow, {speed:.2f} texts a second"
    return min(fits, key=lambda task: (-fits[task], sizes[task], task)), "the highest rate that fits"


def reference_vectors(chosen: Sequence[str], reference: Encode, cache: Path) -> dict[str, np.ndarray]:
    known: dict[str, np.ndarray] = {}
    if cache.exists():
        saved = np.load(cache, allow_pickle=False)
        known = dict(zip(saved["texts"].tolist(), saved["vectors"], strict=True))
    missing = [text for text in chosen if text not in known]
    if missing:
        known.update(zip(missing, reference(missing), strict=True))
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, texts=np.asarray(list(known)), vectors=np.stack(list(known.values())))
    return {text: known[text] for text in chosen}


def scan(
    findings: Mapping[str, tuple[str, float]],
    plans: Sequence[Plan],
    prefix: Mapping[str, str],
    reference: Encode,
    engine: Encode,
    base_url: str,
    wanted: tuple[int, int],
    caches: Path,
) -> dict[str, Any]:
    tasks: dict[str, Any] = {}
    sizes: dict[str, int] = {}
    answered, seconds = 0, 0.0
    for plan in plans:
        chosen, sizes[plan.task] = texts(plan, prefix, wanted)
        ref = reference_vectors(chosen, reference, caches / f"{plan.task}.npz")
        before = len(loud_lines(base_url))
        sent = send(chosen, engine)
        loud = {
            text
            for entry in loud_lines(base_url)[before:]
            if entry.get("kind") in guard.FINDING_KINDS
            for text in entry.get("texts") or ()
        }
        answered, seconds = answered + len(sent.served), seconds + sent.seconds
        judged = {}
        for finding_id, (oracle, tau) in findings.items():
            k, n = affected(oracle, chosen, sent, ref, tau, loud)
            judged[finding_id] = {"affected": k, "judged": n, "rate": k / n if n else 0.0, "interval": wilson(k, n)}
        tasks[plan.task] = {
            "subsets": list(plan.subsets),
            "sampled": len(chosen),
            "size": sizes[plan.task],
            "lost": len(sent.lost),
            "unstable": sent.unstable,
            "findings": judged,
        }
        if sent.unstable:
            break
    speed = answered / seconds if seconds > 0 else 0.0
    picked = {}
    for finding_id in findings:
        rates = {task: row["findings"][finding_id]["rate"] for task, row in tasks.items()}
        task, why = choose(rates, {task: sizes[task] for task in rates}, speed)
        picked[finding_id] = {"task": task, "why": why}
    return {"sample": list(wanted), "seed": SEED, "speed": speed, "tasks": tasks, "chosen": picked}

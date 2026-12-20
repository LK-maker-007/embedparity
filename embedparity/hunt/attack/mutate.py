from __future__ import annotations

import json
import random
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from transformers import PreTrainedTokenizerBase

from embedparity.core.gate import TAU
from embedparity.hunt.attack.inputs import BLOCKS, Probe, draw
from embedparity.hunt.attack.passes import Send, run_all
from embedparity.hunt.judge.evaluate import evaluate, findings
from embedparity.hunt.judge.oracles import OracleResult

# DESIGN-HUNT 8a: the operators and their order are fixed; none is aimed at a known bug
OPERATORS = ("cut", "extend", "splice", "insert", "repeat", "whitespace", "case")
TOP, ROUNDS = 50, 5
# Seven children of one very long parent cost more than all other mutants; the length probes cover long texts
LONGEST_PARENT = 4000
WHITESPACE = ("  ", "\t", "\n", " \u00a0 ")


def _scored(name: str) -> bool:
    return name == "R" or (name.startswith("S") and not name.startswith("S7"))


def scores(oracles: Mapping[str, OracleResult]) -> dict[str, float]:
    worst: dict[str, float] = {}
    for name, result in oracles.items():
        if not _scored(name):
            continue
        for pid, value in zip(result.checked, result.values, strict=True):
            if np.isfinite(value):
                worst[pid] = max(worst.get(pid, 0.0), 1.0 - float(value))
    return worst


def parents(probes: Sequence[Probe], oracles: Mapping[str, OracleResult], top: int = TOP) -> list[Probe]:
    failing = {pid for result in oracles.values() for pid in result.failing}
    score = scores(oracles)
    ranked = sorted(
        (p for p in probes if p.id not in failing and p.id in score and len(p.text) <= LONGEST_PARENT),
        key=lambda p: (-score[p.id], p.id),
    )
    return ranked[:top]


def mutate(
    probe: Probe,
    operator: str,
    rng: random.Random,
    tokenizer: PreTrainedTokenizerBase,
    natural: Sequence[str],
    label: str,
) -> Probe:
    text = probe.text
    if operator == "cut":
        ends = [e for _, e in tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]]
        keep = rng.randint(1, len(ends) - 1) if len(ends) > 1 else 0
        mutated = text[: ends[keep - 1]] if keep else ""
    elif operator == "extend":
        mutated = f"{text} {natural[rng.randrange(len(natural))]}"
    elif operator == "splice":
        other = natural[rng.randrange(len(natural))]
        mutated = text[: len(text) // 2] + other[len(other) // 2 :]
    elif operator == "insert":
        at = rng.randint(0, len(text))
        mutated = text[:at] + draw(rng, rng.choice(list(BLOCKS))) + text[at:]
    elif operator == "repeat":
        start = rng.randint(0, max(len(text) - 1, 0))
        segment = text[start : start + rng.randint(1, 20)]
        mutated = text[:start] + segment * rng.randint(2, 5) + text[start:]
    elif operator == "whitespace":
        spaces = [i for i, ch in enumerate(text) if ch == " "]
        at = rng.choice(spaces) if spaces else len(text)
        mutated = text[:at] + rng.choice(WHITESPACE) + text[at + 1 :]
    elif operator == "case":
        mutated = rng.choice((str.upper, str.lower, str.swapcase))(text)
    else:
        raise ValueError(f"Unknown operator {operator!r}, expected one of {OPERATORS}")
    meta = {"parent": probe.id, "operator": operator, "parent_family": probe.family}
    return Probe(f"{probe.id}~{label}-{operator}", "mutant", mutated, meta)


def next_round(
    chosen: Sequence[Probe], round_index: int, seed: int, tokenizer: PreTrainedTokenizerBase, natural: Sequence[str]
) -> list[Probe]:
    rng = random.Random(f"{seed}-{round_index}")
    out = [mutate(p, op, rng, tokenizer, natural, f"r{round_index}") for p in chosen for op in OPERATORS]
    # Two operators can give the same text; each text is sent once
    seen: set[str] = set()
    unique = []
    for probe in out:
        if probe.text not in seen:
            seen.add(probe.text)
            unique.append(probe)
    return unique


def run_rounds(
    send: Send,
    probes: Sequence[Probe],
    oracles: Mapping[str, OracleResult],
    reference: Callable[[Sequence[str]], tuple[np.ndarray, np.ndarray]],
    width: int,
    tokenizer: PreTrainedTokenizerBase,
    natural: Sequence[str],
    out: Path,
    rounds: int = ROUNDS,
    top: int = TOP,
    seed: int = 0,
    tau: float = TAU,
) -> list[dict[str, Any]]:
    history: list[dict[str, Any]] = []
    for round_index in range(1, rounds + 1):
        chosen = parents(probes, oracles, top)
        if not chosen:
            break
        mutants = next_round(chosen, round_index, seed, tokenizer, natural)
        folder = out / f"round-{round_index}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "mutants.json").write_text(
            json.dumps([p.__dict__ for p in mutants], ensure_ascii=False), encoding="utf-8"
        )
        ref, floor = reference([p.text for p in mutants])
        # Saved so that prove can judge this round's failures again without the search
        np.save(folder / "ref.npy", ref)
        np.save(folder / "floor.npy", floor)
        # A mutant is a new text; what load does to a server was asked of the main set
        results = run_all(send, mutants, folder / "passes", seed, load=False)
        # In a round, unstable reference inputs are left out one by one; the model-level rule ran on the main set
        oracles = evaluate(results, mutants, ref, floor, width, model_check=False, tau=tau)
        failing = sorted({pid for result in oracles.values() for pid in result.failing})
        entry = {"round": round_index, "parents": [p.id for p in chosen], "mutants": len(mutants), "failing": failing}
        saved = {**entry, "findings": findings(oracles)}
        (folder / "round.json").write_text(json.dumps(saved), encoding="utf-8")
        print(json.dumps({k: entry[k] if k != "parents" else len(entry[k]) for k in entry}), flush=True)
        history.append(entry)
        probes = mutants
    return history

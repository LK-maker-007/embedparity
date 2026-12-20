from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from embedparity.core.gate import TAU
from embedparity.hunt.attack.inputs import Probe
from embedparity.hunt.attack.passes import PassResult
from embedparity.hunt.judge.oracles import (
    OracleResult,
    agree,
    counts,
    dimensions,
    encoding,
    norms,
    reference,
    sanity,
    tokens,
)

# DESIGN-HUNT section 4: each self-consistency oracle and the two passes it compares
PAIRS = {
    "S1": ("alone", "shuffled"),
    "S2": ("served", "permuted"),
    "S3": ("served", "repeat"),
    "S4-8": ("alone", "concurrent-8"),
    "S4-32": ("alone", "concurrent-32"),
    "S5": ("alone", "prefix"),
    "S6": ("duplicate-first", "duplicate-second"),
}


def _usable(results: Mapping[str, PassResult], names: Sequence[str], sane: Mapping[str, np.ndarray]) -> np.ndarray:
    mask = np.ones(len(next(iter(results.values())).status), dtype=bool)
    for name in names:
        mask &= results[name].accepted & sane[name]
    return mask


def evaluate(
    results: Mapping[str, PassResult],
    probes: Sequence[Probe],
    ref: np.ndarray,
    floor: np.ndarray,
    width: int,
    engine_ids: Sequence[Sequence[int] | None] | None = None,
    ref_ids: Sequence[Sequence[int]] | None = None,
    ref_counts: Sequence[int] | None = None,
    model_check: bool = True,
    tau: float = TAU,
) -> dict[str, Any]:
    ids = [p.id for p in probes]
    out: dict[str, Any] = {}
    sane: dict[str, np.ndarray] = {}
    for name, result in results.items():
        accepted = np.flatnonzero(result.accepted)
        vectors = result.vectors[accepted] if result.vectors.shape[1] else np.zeros((len(accepted), 0))
        # The dimensions pass asks for half the width, so that is the width its rows must have
        check = sanity(vectors, [ids[i] for i in accepted], width // 2 if name == "dimensions" else width)
        flags = np.zeros(len(ids), dtype=bool)
        flags[accepted] = check.values == 0
        sane[name] = flags
        out[f"S7/{name}"] = check
        # Status -1 is an HTTP 200 whose body did not hold one row of one width per input
        malformed = np.flatnonzero(result.status == -1)
        if malformed.size:
            out[f"S7-malformed/{name}"] = OracleResult(
                "S7-malformed", tuple(ids[i] for i in malformed), np.ones(malformed.size), {}
            )

    def rows(mask: np.ndarray) -> tuple[np.ndarray, list[str]]:
        index = np.flatnonzero(mask)
        return index, [ids[i] for i in index]

    # A replay runs only the passes its oracle compares, so every block below checks that its passes are here
    if "served" in results:
        index, chosen = rows(_usable(results, ["served"], sane))
        served_width = results["served"].vectors.shape[1]
        if served_width != ref.shape[1]:
            # A wrong width cannot be compared with the reference; S7 already reports it (DESIGN-HUNT 14.4)
            skipped = {"not_applicable": f"served width {served_width}, reference width {ref.shape[1]}"}
            out["R"] = OracleResult("R", (), np.zeros(0), skipped)
            out["N"] = OracleResult("N", (), np.zeros(0), skipped)
        else:
            served = results["served"].vectors[index]
            out["R"] = reference(served, ref[index], floor[index], chosen, tau, model_check)
            out["N"] = norms(served, ref[index], chosen)

    for oracle, (left, right) in PAIRS.items():
        if left not in results or right not in results:
            continue
        index, chosen = rows(_usable(results, [left, right], sane))
        if not len(index):
            # A pass with no usable rows, such as the prefix pass over mutants, has nothing to compare
            out[oracle] = OracleResult(oracle, (), np.zeros(0), {"not_applicable": "no input in both passes"})
            continue
        out[oracle] = agree(oracle, results[left].vectors[index], results[right].vectors[index], chosen, tau)

    if engine_ids is not None and ref_ids is not None:
        have = [i for i, served in enumerate(engine_ids) if served is not None]
        out["T"] = tokens([engine_ids[i] for i in have], [ref_ids[i] for i in have], [ids[i] for i in have])
    if ref_counts is not None and "alone" in results:
        usage = results["alone"].usage
        index, chosen = rows(results["alone"].accepted & (usage >= 0))
        if len(index):
            out["U"] = counts(usage[index], np.asarray(ref_counts)[index], chosen)
        else:
            out["U"] = OracleResult("U", (), np.zeros(0), {"not_applicable": "the API reported no token counts"})
    if "dimensions" in results:
        # Every accepted row, sane or not: a wrong width fails S7 and is still D's to report
        index, chosen = rows(results["dimensions"].accepted)
        if len(index):
            served = results["dimensions"].vectors[index]
            out["D"] = dimensions(served, ref[index], floor[index], chosen, width // 2)
        else:
            out["D"] = OracleResult("D", (), np.zeros(0), {"not_applicable": "the engine rejected the field"})
    if "e-float" in results:
        index, chosen = rows(_usable(results, ["e-float", "e-base64", "e-float-again"], sane))
        vectors = [results[name].vectors[index] for name in ("e-float", "e-base64", "e-float-again")]
        out["E"] = encoding(*vectors, chosen)
    return out


def findings(oracles: Mapping[str, OracleResult]) -> dict[str, list[str]]:
    return {name: list(result.failing) for name, result in oracles.items() if result.failing}


def summary(oracles: Mapping[str, OracleResult]) -> dict[str, Any]:
    return {
        name: {
            "checked": len(result.values),
            "failing": len(result.failing),
            "ids": list(result.failing),
            "detail": result.detail,
        }
        for name, result in oracles.items()
    }

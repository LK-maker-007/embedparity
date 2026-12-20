from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from embedparity.core.gate import TAU, floor_exceeded

NORM_TOL = 1e-4
NOISE_MARGIN = 10
ROUNDING_LIMIT = 0.01


@dataclass(frozen=True)
class OracleResult:
    name: str
    failing: tuple[str, ...]
    values: np.ndarray
    detail: dict[str, Any] = field(default_factory=dict)
    checked: tuple[str, ...] = ()


def _matrix(vectors: np.ndarray, ids: Sequence[str]) -> np.ndarray:
    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != len(ids):
        raise ValueError(f"Expected {len(ids)} rows, got shape {matrix.shape}")
    return matrix


def row_cosines(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.shape != b.shape:
        raise ValueError(f"Expected two matrices of one shape, got {a.shape} and {b.shape}")
    norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    dots = np.einsum("ij,ij->i", a, b)
    with np.errstate(divide="ignore", invalid="ignore"):
        # A zero or non-finite row has no cosine; S7 reports it, and the other oracles leave it out
        return np.where((norms > 0) & np.isfinite(norms), dots / norms, np.nan)


def sanity(vectors: np.ndarray, ids: Sequence[str], width: int) -> OracleResult:
    matrix = _matrix(vectors, ids)
    nonfinite = ~np.isfinite(matrix).all(axis=1)
    zero = np.zeros(len(ids), dtype=bool) if matrix.shape[1] == 0 else (np.abs(matrix).max(axis=1) == 0) & ~nonfinite
    wrong_width = matrix.shape[1] != width
    bad = nonfinite | zero | wrong_width
    detail = {
        "nonfinite": [ids[i] for i in np.flatnonzero(nonfinite)],
        "zero": [ids[i] for i in np.flatnonzero(zero)],
        "width": int(matrix.shape[1]),
        "expected_width": width,
    }
    return OracleResult("S7", tuple(ids[i] for i in np.flatnonzero(bad)), bad.astype(np.float64), detail, tuple(ids))


def agree(name: str, a: np.ndarray, b: np.ndarray, ids: Sequence[str], tau: float = TAU) -> OracleResult:
    values = row_cosines(_matrix(a, ids), _matrix(b, ids))
    excluded = np.isnan(values)
    failing = ~excluded & (values < tau)
    detail = {
        "excluded": [ids[i] for i in np.flatnonzero(excluded)],
        "min": float(np.nanmin(values, initial=1.0)),
        "tau": tau,
    }
    return OracleResult(name, tuple(ids[i] for i in np.flatnonzero(failing)), values, detail, tuple(ids))


def rounding_tau(served: np.ndarray, ref: np.ndarray) -> float:
    # A 16-bit server rounds every vector, so a row fails only far beyond what its path does to most rows. The
    # limit keeps a path that is wrong everywhere from excusing itself by its own median
    losses = 1 - row_cosines(served, ref)
    usual = max(float(np.nanmedian(losses)), 0.0) if np.isfinite(losses).any() else 0.0
    return min(TAU, 1 - min(NOISE_MARGIN * usual, ROUNDING_LIMIT))


def reference(
    served: np.ndarray,
    ref: np.ndarray,
    floor: np.ndarray,
    ids: Sequence[str],
    tau: float = TAU,
    model_check: bool = True,
) -> OracleResult:
    own = row_cosines(_matrix(ref, ids), _matrix(floor, ids))
    unstable = own < tau
    d_ref = int(np.count_nonzero(unstable))
    values = row_cosines(_matrix(served, ids), _matrix(ref, ids))
    detail: dict[str, Any] = {
        "d_ref": d_ref,
        "n": len(ids),
        "tau": tau,
        "unstable": [ids[i] for i in np.flatnonzero(unstable)],
    }
    if model_check and floor_exceeded(d_ref, len(ids)):
        detail["skipped"] = f"{d_ref} of {len(ids)} inputs fall below tau against the reference itself"
        return OracleResult("R", (), values, detail, tuple(ids))
    failing = ~unstable & ~np.isnan(values) & (values < tau)
    detail["min"] = float(np.nanmin(np.where(unstable, np.nan, values), initial=1.0))
    return OracleResult("R", tuple(ids[i] for i in np.flatnonzero(failing)), values, detail, tuple(ids))


def undispute(oracles: Mapping[str, OracleResult], disputed: Collection[str]) -> dict[str, OracleResult]:
    # Where the reference tokenizer and the model's own file disagree, the engine is not charged (FINDINGS N10)
    out = dict(oracles)
    for name, result in oracles.items():
        taken = [pid for pid in result.failing if pid in disputed]
        if name.split("/")[0] in ("R", "T", "U", "D") and taken:
            kept = tuple(pid for pid in result.failing if pid not in disputed)
            out[name] = replace(result, failing=kept, detail={**result.detail, "disputed": taken})
    return out


def norms(served: np.ndarray, ref: np.ndarray, ids: Sequence[str], tol: float = NORM_TOL) -> OracleResult:
    engine = np.linalg.norm(_matrix(served, ids), axis=1)
    expected = np.linalg.norm(_matrix(ref, ids), axis=1)
    usable = np.isfinite(engine) & (engine > 0)
    unit = usable & (np.abs(engine - 1.0) <= tol)
    with np.errstate(divide="ignore", invalid="ignore"):
        same = usable & (np.abs(engine - expected) <= tol * expected)
    # The policy is whichever the most vectors follow; a row that follows neither, or the other one, fails
    policy = "unit" if np.count_nonzero(unit) >= np.count_nonzero(same) else "reference"
    follows = unit if policy == "unit" else same
    failing = usable & ~follows
    detail = {
        "policy": policy,
        "unit": int(np.count_nonzero(unit)),
        "reference": int(np.count_nonzero(same)),
        "neither": int(np.count_nonzero(usable & ~unit & ~same)),
    }
    return OracleResult("N", tuple(ids[i] for i in np.flatnonzero(failing)), engine, detail, tuple(ids))


def tokens(engine: Sequence[Sequence[int]], ref: Sequence[Sequence[int]], ids: Sequence[str]) -> OracleResult:
    if not len(engine) == len(ref) == len(ids):
        raise ValueError(f"Got {len(engine)} engine and {len(ref)} reference id lists for {len(ids)} inputs")
    first = []
    for served, expected in zip(engine, ref, strict=True):
        served, expected = list(served), list(expected)
        if served == expected:
            first.append(-1)
            continue
        same = next((i for i, (x, y) in enumerate(zip(served, expected, strict=False)) if x != y), None)
        first.append(min(len(served), len(expected)) if same is None else same)
    values = np.asarray(first, dtype=np.int64)
    return OracleResult("T", tuple(ids[i] for i in np.flatnonzero(values >= 0)), values, {}, tuple(ids))


def counts(engine: Sequence[int], ref: Sequence[int], ids: Sequence[str]) -> OracleResult:
    served, expected = np.asarray(engine, dtype=np.int64), np.asarray(ref, dtype=np.int64)
    if not served.shape == expected.shape == (len(ids),):
        raise ValueError(f"Got {served.shape} engine and {expected.shape} reference counts for {len(ids)} inputs")
    values = served - expected
    if not len(ids):
        return OracleResult("U", (), values.astype(np.float64), {"policy_offset": None})
    # An offset most inputs share is the engine's counting policy; an input off it fails
    offsets, tally = np.unique(values, return_counts=True)
    policy = int(offsets[np.argmax(tally)])
    detail = {"policy_offset": policy, "inputs_on_policy": int(tally.max())}
    failing = tuple(ids[i] for i in np.flatnonzero(values != policy))
    return OracleResult("U", failing, values.astype(np.float64), detail, tuple(ids))


def dimensions(served: np.ndarray, ref: np.ndarray, floor: np.ndarray, ids: Sequence[str], asked: int) -> OracleResult:
    matrix = _matrix(served, ids)
    if matrix.shape[1] != asked:
        values = np.full(len(ids), np.nan)
        return OracleResult("D", tuple(ids), values, {"width": int(matrix.shape[1]), "asked": asked}, tuple(ids))
    # Cosine ignores the norm, so cutting with or without renormalising is a policy, not a failure
    cut = reference(matrix, ref[:, :asked], floor[:, :asked], ids)
    return replace(cut, name="D", detail={**cut.detail, "width": asked, "asked": asked})


def encoding(
    first: np.ndarray, coded: np.ndarray, again: np.ndarray, ids: Sequence[str], tau: float = TAU
) -> OracleResult:
    bits = [np.ascontiguousarray(_matrix(m, ids), dtype="<f4").view("<u4") for m in (first, coded, again)]
    steady = (bits[0] == bits[2]).all(axis=1)
    differing = (bits[1] != bits[0]).sum(axis=1)
    cosines = np.minimum(row_cosines(_matrix(coded, ids), _matrix(first, ids)), row_cosines(coded, again))
    single = [np.asarray(m, np.float32) for m in (first, coded, again)]
    # Two float replies show the engine's own noise. A row is charged to the encoding only beyond it, so an
    # engine that repeats itself exactly is held to exact equality and TEI's last-digit jitter is not a bug
    noise = float(np.abs(single[2] - single[0]).max(initial=0))
    moved = np.abs(single[1] - single[0]).max(axis=1, initial=0)
    failing = (moved > NOISE_MARGIN * noise) | (cosines < tau)
    detail = {
        "nondeterministic": [ids[i] for i in np.flatnonzero(~steady)],
        "noise": noise,
        "max_abs_difference": float(
            np.abs(np.asarray(coded, np.float32) - np.asarray(first, np.float32)).max(initial=0)
        ),
    }
    return OracleResult(
        "E", tuple(ids[i] for i in np.flatnonzero(failing)), differing.astype(np.float64), detail, tuple(ids)
    )

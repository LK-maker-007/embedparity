from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer, pre_tokenizers

EMULATED_VERSIONS = ("0.3.0", "0.4.0", "0.6.0")
_METASPACE = "▁"


@dataclass(frozen=True)
class ProbeResult:
    name: str
    label: str
    values: np.ndarray
    detail: dict[str, Any] = field(default_factory=dict)


def cosines(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.ndim != 2 or a.shape != b.shape:
        raise ValueError(f"Expected two matrices of one shape, got {a.shape} and {b.shape}")
    norms_a = np.linalg.norm(a, axis=1)
    norms_b = np.linalg.norm(b, axis=1)
    zero = np.flatnonzero((norms_a == 0) | (norms_b == 0))
    if zero.size:
        raise ValueError(f"Zero vectors at rows {zero[:10].tolist()}")
    return np.einsum("ij,ij->i", a / norms_a[:, None], b / norms_b[:, None])


def visibility(a: np.ndarray, b: np.ndarray, tau: float) -> list[int]:
    return np.flatnonzero(cosines(a, b) < tau).tolist()


def p_dense(served: np.ndarray, full_ref: np.ndarray, dense_free_ref: np.ndarray, tau: float) -> ProbeResult:
    to_full = cosines(served, full_ref)
    to_free = float(np.median(cosines(served, dense_free_ref)))
    median_full = float(np.median(to_full))
    if median_full >= tau and to_free < tau:
        label = "dense-applied"
    elif to_free >= tau and median_full < tau:
        label = "dense-missing"
    else:
        label = "unpredicted"
    return ProbeResult("p_dense", label, to_full, {"median_to_full": median_full, "median_to_dense_free": to_free})


def p_tok(served_ids: Sequence[Sequence[int]], ref_ids: Sequence[Sequence[int]], limit: int) -> ProbeResult:
    if len(served_ids) != len(ref_ids):
        raise ValueError(f"Got {len(served_ids)} served and {len(ref_ids)} reference id lists")
    inside, past = [], []
    for index, (served, ref) in enumerate(zip(served_ids, ref_ids, strict=True)):
        if list(served) == list(ref):
            continue
        # Only the first `limit` ids reach the model once both sides truncate, special tokens included
        (inside if list(served[:limit]) != list(ref[:limit]) else past).append(index)
    label = "tok-bad" if inside else "tok-ok"
    return ProbeResult("p_tok", label, np.array(inside, dtype=np.int64), {"inside_limit": inside, "past_limit": past})


def emulate_pretokenizer(tokenizer_json: Path, version: str) -> Tokenizer:
    if version not in EMULATED_VERSIONS:
        raise ValueError(f"No pre-tokenizer emulation for TEI {version}, only {EMULATED_VERSIONS}")
    spec = json.loads(Path(tokenizer_json).read_text(encoding="utf-8"))["pre_tokenizer"]
    steps = spec.get("pretokenizers", []) if spec.get("type") == "Sequence" else []
    metaspace = steps[1] if len(steps) == 2 else {}
    always = metaspace.get("prepend_scheme", "always" if metaspace.get("add_prefix_space") else None) == "always"
    if [s.get("type") for s in steps] != ["WhitespaceSplit", "Metaspace"] or not always:
        raise ValueError(f"Expected WhitespaceSplit then Metaspace prepending always, got {spec}")
    if metaspace.get("replacement", _METASPACE) != _METASPACE or not metaspace.get("split", True):
        raise ValueError(f"Expected Metaspace to replace with {_METASPACE!r} and split, got {metaspace}")

    tokenizer = Tokenizer.from_file(str(tokenizer_json))
    # TEI 0.4.0 set Metaspace to `First`; 0.6.0 also dropped WhitespaceSplit (router lib.rs at each tag)
    if version == "0.4.0":
        tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.WhitespaceSplit(),
                pre_tokenizers.Metaspace(replacement=_METASPACE, prepend_scheme="first"),
            ]
        )
    elif version == "0.6.0":
        tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
            [pre_tokenizers.Metaspace(replacement=_METASPACE, prepend_scheme="first")]
        )
    return tokenizer


def p_mask(
    alone: np.ndarray, alone_ref: np.ndarray, grouped: np.ndarray, grouped_alone: np.ndarray, tau: float
) -> ProbeResult:
    median_alone = float(np.median(cosines(alone, alone_ref)))
    grouped_cos = cosines(grouped, grouped_alone)
    below = int(np.count_nonzero(grouped_cos < tau))
    label = "mask-bad" if median_alone < tau or below else "mask-ok"
    return ProbeResult("p_mask", label, grouped_cos, {"median_alone_to_ref": median_alone, "grouped_below_tau": below})


def p_pad(short_batched: np.ndarray, short_alone: np.ndarray, tau: float) -> ProbeResult:
    values = cosines(short_batched, short_alone)
    label = "pad-bad" if np.any(values < tau) else "pad-ok"
    return ProbeResult("p_pad", label, values, {"below_tau": int(np.count_nonzero(values < tau))})


def p_det(
    alone_first: np.ndarray,
    alone_second: np.ndarray,
    batched_first: np.ndarray,
    batched_second: np.ndarray,
    tau: float,
) -> ProbeResult:
    alone = cosines(alone_first, alone_second)
    # Identical requests are regrouped from call to call, so either batched pass may be the one that disagrees
    batch = np.minimum(cosines(alone_first, batched_first), cosines(alone_first, batched_second))
    request = cosines(batched_first, batched_second)
    alone_below, batch_below = int(np.count_nonzero(alone < tau)), int(np.count_nonzero(batch < tau))
    if alone_below:
        label = "nondeterministic"
    elif batch_below:
        label = "batch-dependent"
    else:
        label = "deterministic"
    detail = {
        "alone_repeat_min": float(alone.min()),
        "alone_repeat_below": alone_below,
        "batch_min": float(batch.min()),
        "batch_below": batch_below,
        "request_repeat_min": float(request.min()),
        "request_repeat_below": int(np.count_nonzero(request < tau)),
    }
    return ProbeResult("p_det", label, np.minimum(alone, batch), detail)

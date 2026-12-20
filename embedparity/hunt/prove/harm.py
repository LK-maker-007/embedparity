from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import mteb
import numpy as np
from mteb.types import PromptType
from sentence_transformers import SimilarityFunction
from transformers import AutoTokenizer

from embedparity.core.encoders import _batch_texts, _prompt_type_value, _VectorEncoder
from embedparity.core.engines import API, EXTRA_BODY, Served, client_cut, embed, llamacpp_count
from embedparity.core.gate import TAU
from embedparity.core.scoring import TaskScore, bootstrap_interval, compare, score, sign_flip_p
from embedparity.hunt.judge.oracles import NORM_TOL, row_cosines
from embedparity.hunt.prove.imitate import TYPES, Twin

SEED = 0
CONFIRMATORY = "SciFact"
# An engine whose vectors are this close to unit length means them to be unit length
NEAR_UNIT = 0.05
Encode = Callable[[Sequence[str]], np.ndarray]
# Engines' names for a pooling mode, as sentence-transformers names it
POOLING_NAMES = {
    "cls": "cls",
    "mean": "mean",
    "max": "max",
    "last": "lasttoken",
    "last-token": "lasttoken",
    "last_token": "lasttoken",
    "lasttoken": "lasttoken",
}


def prompts(name: str, snapshot: Path) -> dict[str, str]:
    path = snapshot / "config_sentence_transformers.json"
    found = dict(json.loads(path.read_text(encoding="utf-8")).get("prompts") or {}) if path.exists() else {}
    if "passage" in found:
        found.setdefault("document", found["passage"])
    try:
        meta = mteb.get_model_meta(name)
    except KeyError:
        # A model MTEB does not list, such as an ungated mirror, keeps the prompts its own card declares
        meta = None
    # MTEB's own prompts win, because its published scores were made with them
    found.update((meta.loader_kwargs.get("model_prompts") if meta else None) or {})
    return {kind: found.get(kind) or "" for kind in ("query", "document")}


class LiveEncoder(_VectorEncoder):
    def __init__(self, encode: Encode, prefix: Mapping[str, str], name: str, similarity: str = "cosine") -> None:
        super().__init__(name)
        self._similarity = SimilarityFunction.to_similarity_fn(similarity)
        self._encode, self._prefix = encode, prefix
        self.vectors: dict[str, np.ndarray] = {}

    def encode(
        self,
        inputs: Any,
        *,
        task_metadata: Any,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        self.calls += 1
        prefix = self._prefix.get(_prompt_type_value(prompt_type) or "", "")
        texts = [prefix + text for text in _batch_texts(inputs)]
        new = [text for text in dict.fromkeys(texts) if text not in self.vectors]
        if new:
            self.vectors.update(zip(new, self._encode(new), strict=True))
        return np.stack([self.vectors[text] for text in texts])


def engine_encode(engine: str, served: Served, snapshot: Path, request: Mapping[str, Any] | None = None) -> Encode:
    # A finding made by a request setting, such as normalize off, is measured with that setting in every request
    body = {**EXTRA_BODY.get(engine, {}), **(request or {})}

    def encode(texts: Sequence[str]) -> np.ndarray:
        sent = list(texts)
        if served.limit is not None:
            # llama.cpp refuses inputs over its context, so they are cut as a user's client would cut them
            tokenizer = AutoTokenizer.from_pretrained(str(snapshot))
            sent = client_cut(sent, tokenizer, llamacpp_count(served.base_url), served.limit)
        return embed(served.base_url, API[engine], served.served_model, sent, extra_body=body or None)

    return encode


def measure(
    task: str,
    reference: Encode,
    engine: Encode,
    prefix: Mapping[str, str],
    out: Path,
    cache: Path,
    tau: float = TAU,
    hf_subsets: Sequence[str] | None = None,
) -> dict[str, Any]:
    truth = LiveEncoder(reference, prefix, "embedparity/reference")
    if cache.exists():
        saved = np.load(cache, allow_pickle=False)
        truth.vectors = dict(zip(saved["texts"].tolist(), saved["vectors"], strict=True))
    expected = score(truth, task, out / f"reference-{task}", hf_subsets)
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, texts=np.asarray(list(truth.vectors)), vectors=np.stack(list(truth.vectors.values())))
    live = LiveEncoder(engine, prefix, "embedparity/served")
    got = score(live, task, out / f"served-{task}", hf_subsets)
    difference = compare(expected, got)
    texts = list(live.vectors)
    left = np.stack([live.vectors[t] for t in texts]).astype(np.float64)
    right = np.stack([truth.vectors[t] for t in texts]).astype(np.float64)
    wrong = int(np.count_nonzero(row_cosines(left, right) < tau)) if left.shape == right.shape else len(texts)
    return {
        **dot_product(task, live, prefix, expected, got, out, hf_subsets),
        "task": task,
        "subsets": list(hf_subsets) if hf_subsets is not None else None,
        "reference": expected.main_score,
        "served": got.main_score,
        "mean_change": difference.mean_delta,
        "interval": bootstrap_interval(difference.delta, SEED),
        "p": sign_flip_p(difference.delta, SEED),
        "queries": len(difference.query_ids),
        "texts": len(texts),
        "wrong_texts": wrong,
        "confirmatory": task == CONFIRMATORY,
    }


def dot_product(
    task: str,
    live: LiveEncoder,
    prefix: Mapping[str, str],
    expected: TaskScore,
    cosine: TaskScore,
    out: Path,
    hf_subsets: Sequence[str] | None = None,
) -> dict[str, Any]:
    norms = np.linalg.norm(np.stack(list(live.vectors.values())).astype(np.float64), axis=1)
    error = np.abs(norms - 1)
    if np.median(error) > NEAR_UNIT or error.max() <= NORM_TOL:
        return {}
    # Cosine hides a wrong length. On unit vectors the two scores are one, so the reference's score stands for both
    dotted = LiveEncoder(live._encode, prefix, "embedparity/served-dot", "dot")
    dotted.vectors = live.vectors
    got = score(dotted, task, out / f"served-dot-{task}", hf_subsets)
    difference = compare(expected, got)
    # Against the reference the change holds the engine's rounding too; against its own cosine, only the lengths
    alone = compare(cosine, got)
    return {
        "dot_product": {
            "lengths": [float(norms.min()), float(norms.max())],
            "served": got.main_score,
            "mean_change": difference.mean_delta,
            "interval": bootstrap_interval(difference.delta, SEED),
            "p": sign_flip_p(difference.delta, SEED),
            "lengths_alone": {
                "mean_change": alone.mean_delta,
                "interval": bootstrap_interval(alone.delta, SEED),
                "p": sign_flip_p(alone.delta, SEED),
                "queries_changed": int(np.count_nonzero(alone.delta)),
            },
        }
    }


def setting_reference(twin: Twin, kind: str, value: str | None) -> tuple[Encode | None, str]:
    plain = dict(twin.plain)
    if kind == "pooling":
        mode = POOLING_NAMES.get(str(value).lower())
        if mode is None:
            return None, f"sentence-transformers has no pooling mode for {value}"
        settings = {**plain, "pooling_mode": mode}
    elif kind == "normalisation":
        settings = twin.unnormalised(plain)
    elif kind == "context":
        if not str(value).isdigit():
            return None, f"a context of {value} is not a token count"
        settings = {**plain, "max_length": int(str(value))}
    elif kind == "dtype":
        name = {"half": "float16"}.get(str(value).lower(), str(value).lower())
        if name not in TYPES:
            return None, f"torch has no floating type {value}"
        settings = {**plain, "dtype": name}
    else:
        return None, f"no reference for a {kind} setting"
    return (lambda texts: twin.encode_texts(settings, list(texts))), f"{kind}={value}"

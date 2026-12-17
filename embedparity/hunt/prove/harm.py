from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import mteb
import numpy as np
from mteb.types import PromptType
from transformers import AutoTokenizer

from embedparity.core.encoders import _batch_texts, _prompt_type_value, _VectorEncoder
from embedparity.core.engines import API, EXTRA_BODY, Served, client_cut, embed, llamacpp_count
from embedparity.core.gate import TAU
from embedparity.core.scoring import bootstrap_interval, compare, score, sign_flip_p
from embedparity.hunt.judge.oracles import row_cosines

SEED = 0
CONFIRMATORY = "SciFact"
Encode = Callable[[Sequence[str]], np.ndarray]


def prompts(name: str, snapshot: Path) -> dict[str, str]:
    path = snapshot / "config_sentence_transformers.json"
    found = dict(json.loads(path.read_text(encoding="utf-8")).get("prompts") or {}) if path.exists() else {}
    if "passage" in found:
        found.setdefault("document", found["passage"])
    # MTEB's own prompts win, because its published scores were made with them
    found.update(mteb.get_model_meta(name).loader_kwargs.get("model_prompts") or {})
    return {kind: found.get(kind) or "" for kind in ("query", "document")}


class LiveEncoder(_VectorEncoder):
    def __init__(self, encode: Encode, prefix: Mapping[str, str], name: str) -> None:
        super().__init__(name)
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


def engine_encode(engine: str, served: Served, snapshot: Path) -> Encode:
    def encode(texts: Sequence[str]) -> np.ndarray:
        sent = list(texts)
        if served.limit is not None:
            # llama.cpp refuses inputs over its context, so they are cut as a user's client would cut them
            tokenizer = AutoTokenizer.from_pretrained(str(snapshot))
            sent = client_cut(sent, tokenizer, llamacpp_count(served.base_url), served.limit)
        return embed(served.base_url, API[engine], served.served_model, sent, extra_body=EXTRA_BODY.get(engine))

    return encode


def measure(
    task: str, reference: Encode, engine: Encode, prefix: Mapping[str, str], out: Path, cache: Path
) -> dict[str, Any]:
    truth = LiveEncoder(reference, prefix, "embedparity/reference")
    if cache.exists():
        saved = np.load(cache, allow_pickle=False)
        truth.vectors = dict(zip(saved["texts"].tolist(), saved["vectors"], strict=True))
    expected = score(truth, task, out / f"reference-{task}")
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, texts=np.asarray(list(truth.vectors)), vectors=np.stack(list(truth.vectors.values())))
    live = LiveEncoder(engine, prefix, "embedparity/served")
    got = score(live, task, out / f"served-{task}")
    difference = compare(expected, got)
    texts = list(live.vectors)
    left = np.stack([live.vectors[t] for t in texts]).astype(np.float64)
    right = np.stack([truth.vectors[t] for t in texts]).astype(np.float64)
    wrong = int(np.count_nonzero(row_cosines(left, right) < TAU)) if left.shape == right.shape else len(texts)
    return {
        "task": task,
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

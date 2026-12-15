from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import sentence_transformers
import torch
from mteb.models import EncoderProtocol, ModelMeta
from mteb.types import PromptType
from sentence_transformers import SentenceTransformer, SimilarityFunction

SENTENCE_TRANSFORMERS_VERSION = "6.3.0"

Key = tuple[str | None, str]


@dataclass(frozen=True)
class RecordedCall:
    task: str
    prompt_type: str | None
    prompt: str | None
    texts: tuple[str, ...]
    vectors: np.ndarray


def _prompt_type_value(prompt_type: PromptType | None) -> str | None:
    return None if prompt_type is None else PromptType(prompt_type).value


def _batch_texts(inputs: Any) -> list[str]:
    return [text for batch in inputs for text in batch["text"]]


@contextmanager
def record_encode(
    wrapper: EncoderProtocol, prompt_override: Callable[[str | None, str | None], str | None] | None = None
) -> Iterator[list[RecordedCall]]:
    if sentence_transformers.__version__ != SENTENCE_TRANSFORMERS_VERSION:
        raise RuntimeError(
            f"record_encode reads the private SentenceTransformer._inference of sentence-transformers "
            f"{SENTENCE_TRANSFORMERS_VERSION}, found {sentence_transformers.__version__}"
        )
    model = getattr(wrapper, "model", None)
    if not isinstance(model, SentenceTransformer):
        raise TypeError(f"Expected an MTEB wrapper around a SentenceTransformer, got {type(model).__name__}")

    calls: list[RecordedCall] = []
    current: dict[str, Any] = {}
    original_encode = wrapper.encode
    original_inference = model._inference

    def encode(inputs: Any, *, task_metadata: Any, prompt_type: PromptType | None = None, **kwargs: Any) -> Any:
        current.update(task=task_metadata.name, prompt_type=_prompt_type_value(prompt_type), inferences=0)
        try:
            output = original_encode(inputs, task_metadata=task_metadata, prompt_type=prompt_type, **kwargs)
            if current["inferences"] != 1:
                raise RuntimeError(
                    f"One MTEB encode call for {current['task']} reached _inference {current['inferences']} times"
                )
            return output
        finally:
            current.clear()

    def inference(inputs: list[Any], *, prompt: str | None, **kwargs: Any) -> Any:
        if not current:
            raise RuntimeError("SentenceTransformer._inference was reached outside an MTEB encode call")
        if not all(isinstance(text, str) for text in inputs):
            raise TypeError("Only text inputs can be recorded")
        # Both MTEB wrappers hand their prompt to _inference, so a replacement here reaches every model alike
        if prompt_override is not None:
            prompt = prompt_override(current["prompt_type"], prompt)
        vectors = original_inference(inputs, prompt=prompt, **kwargs)
        if not isinstance(vectors, torch.Tensor):
            raise TypeError(f"Expected stacked sentence embeddings, got {type(vectors).__name__}")
        current["inferences"] += 1
        calls.append(
            RecordedCall(
                task=current["task"],
                prompt_type=current["prompt_type"],
                prompt=prompt,
                texts=tuple(inputs),
                vectors=vectors.detach().to("cpu", torch.float32).numpy().copy(),
            )
        )
        return vectors

    wrapper.encode = encode
    model._inference = inference
    try:
        yield calls
    finally:
        del wrapper.encode
        del model._inference


class _VectorEncoder:
    def __init__(self, name: str) -> None:
        self._meta = ModelMeta.create_empty(overwrites={"name": name})
        self._similarity = SimilarityFunction.to_similarity_fn("cosine")
        self._similarity_pairwise = SimilarityFunction.to_similarity_pairwise_fn("cosine")
        self.calls = 0

    @property
    def mteb_model_meta(self) -> ModelMeta:
        return self._meta

    def similarity(self, embeddings1: Any, embeddings2: Any) -> torch.Tensor:
        return self._similarity(embeddings1, embeddings2)

    def similarity_pairwise(self, embeddings1: Any, embeddings2: Any) -> torch.Tensor:
        return self._similarity_pairwise(embeddings1, embeddings2)


class CachedEncoder(_VectorEncoder):
    def __init__(self, vectors: Mapping[Key, np.ndarray], name: str) -> None:
        super().__init__(name)
        self._vectors = vectors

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
        prompt_type_value = _prompt_type_value(prompt_type)
        rows = []
        for text in _batch_texts(inputs):
            key = (prompt_type_value, text)
            if key not in self._vectors:
                raise KeyError(f"No cached vector for {key!r}")
            rows.append(self._vectors[key])
        return np.stack(rows)


class ReplayEncoder(_VectorEncoder):
    def __init__(self, calls: Sequence[RecordedCall], name: str) -> None:
        super().__init__(name)
        self._calls = list(calls)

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
        if self.calls >= len(self._calls):
            raise ValueError(f"Replay exhausted after {len(self._calls)} calls")
        expected = self._calls[self.calls]
        texts = tuple(_batch_texts(inputs))
        if texts != expected.texts:
            raise ValueError(f"Replay call {self.calls} received texts that differ from the recording")
        self.calls += 1
        return expected.vectors

    def assert_consumed(self) -> None:
        if self.calls != len(self._calls):
            raise ValueError(f"Replayed {self.calls} of {len(self._calls)} recorded calls")

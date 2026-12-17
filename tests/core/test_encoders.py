from __future__ import annotations

from pathlib import Path

import mteb
import numpy as np
import pytest
import sentence_transformers
import torch
from mteb.models import EncoderProtocol
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper
from sentence_transformers.util import cos_sim, pairwise_cos_sim

from embedparity.core.encoders import CachedEncoder, RecordedCall, ReplayEncoder, record_encode
from embedparity.core.scoring import score
from tests.conftest import unit_rows

PROMPTS = {"query": "query: ", "document": "passage: "}


def wrapped(model) -> SentenceTransformerEncoderWrapper:
    return SentenceTransformerEncoderWrapper(model, model_prompts=PROMPTS)


def evaluate_main_score(model, task, out_dir: Path) -> float:
    result = mteb.evaluate(
        model, task, cache=None, prediction_folder=out_dir, encode_kwargs={"batch_size": 2}, co2_tracker=False
    )
    return result.task_results[0].scores["test"][0]["main_score"]


def test_both_encoders_satisfy_the_protocol() -> None:
    assert isinstance(CachedEncoder({}, "embedparity/a"), EncoderProtocol)
    assert isinstance(ReplayEncoder([], "embedparity/b"), EncoderProtocol)


def test_similarity_is_sentence_transformers_cosine_bit_for_bit() -> None:
    rng = np.random.default_rng(0)
    a, b = unit_rows(rng, 5), unit_rows(rng, 7)
    encoder = CachedEncoder({}, "embedparity/a")

    assert torch.equal(encoder.similarity(a, b), cos_sim(a, b))
    assert torch.equal(encoder.similarity_pairwise(a, b[:5]), pairwise_cos_sim(a, b[:5]))


def test_replay_rejects_changed_texts_and_exhaustion() -> None:
    call = RecordedCall("STS12", None, None, ("alpha", "beta"), unit_rows(np.random.default_rng(0), 2))
    replay = ReplayEncoder([call], "embedparity/r")

    with pytest.raises(ValueError, match="differ"):
        replay.encode([{"text": ["alpha", "gamma"]}], task_metadata=None, hf_split="test", hf_subset="default")
    assert replay.encode([{"text": ["alpha", "beta"]}], task_metadata=None, hf_split="test", hf_subset="default") is (
        call.vectors
    )
    with pytest.raises(ValueError, match="exhausted"):
        replay.encode([{"text": ["alpha", "beta"]}], task_metadata=None, hf_split="test", hf_subset="default")


def test_assert_consumed_reports_leftovers() -> None:
    call = RecordedCall("STS12", None, None, ("alpha",), unit_rows(np.random.default_rng(0), 1))

    with pytest.raises(ValueError, match="0 of 1"):
        ReplayEncoder([call], "embedparity/r").assert_consumed()


def test_recording_leaves_the_score_unchanged(tiny_model, tiny_scifact, tmp_path: Path) -> None:
    plain = evaluate_main_score(wrapped(tiny_model), tiny_scifact, tmp_path / "plain")
    wrapper = wrapped(tiny_model)

    with record_encode(wrapper) as calls:
        recorded = evaluate_main_score(wrapper, tiny_scifact, tmp_path / "recorded")

    assert recorded == plain
    assert [(c.prompt_type, c.prompt) for c in calls] == [("query", "query: "), ("document", "passage: ")]
    assert calls[0].texts == ("alpha y", "beta", "gamma")
    assert calls[1].texts == ("alpha", "claim beta", "gamma x", "delta")
    assert "encode" not in vars(wrapper) and "_inference" not in vars(tiny_model)


def test_recorded_vectors_reproduce_the_run(tiny_model, tiny_scifact, tmp_path: Path) -> None:
    wrapper = wrapped(tiny_model)
    with record_encode(wrapper) as calls:
        expected = evaluate_main_score(wrapper, tiny_scifact, tmp_path / "run")
    vectors = {(c.prompt_type, t): v for c in calls for t, v in zip(c.texts, c.vectors, strict=True)}

    cached = score(CachedEncoder(vectors, "embedparity/cache"), "SciFact", tmp_path / "cache")

    assert cached.main_score == expected


def test_recorded_strings_are_what_the_tokenizer_received(
    tiny_model, tiny_scifact, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    received: list[list[str]] = []
    tokenizer_type = type(tiny_model[0].tokenizer)
    original_call = tokenizer_type.__call__

    def spy(self, *args, **kwargs):
        texts = kwargs["text"] if "text" in kwargs else args[0]
        received.append([texts] if isinstance(texts, str) else list(texts))
        return original_call(self, *args, **kwargs)

    monkeypatch.setattr(tokenizer_type, "__call__", spy)
    wrapper = wrapped(tiny_model)
    with record_encode(wrapper) as calls:
        evaluate_main_score(wrapper, tiny_scifact, tmp_path / "run")

    prompts = {c.prompt for c in calls}
    length_lookups = [batch for batch in received if len(batch) == 1 and batch[0] in prompts]
    embedded = [text for batch in received if batch not in length_lookups for text in batch]

    assert sorted(batch[0] for batch in length_lookups) == sorted(prompts), "each prompt is measured once"
    assert sorted(embedded) == sorted(c.prompt + t for c in calls for t in c.texts)


def test_inference_outside_an_mteb_call_is_refused(tiny_model) -> None:
    with record_encode(wrapped(tiny_model)), pytest.raises(RuntimeError, match="outside an MTEB encode"):
        tiny_model.encode(["alpha"])


def test_an_encode_that_infers_twice_is_refused(tiny_model, tiny_scifact) -> None:
    class Twice:
        model = tiny_model

        def encode(self, inputs, *, task_metadata, hf_split, hf_subset, prompt_type=None, **kwargs):
            self.model.encode(["alpha"])
            return self.model.encode(["beta"])

    twice = Twice()

    with record_encode(twice), pytest.raises(RuntimeError, match="2 times"):
        twice.encode([], task_metadata=tiny_scifact.metadata, hf_split="test", hf_subset="default")


def test_other_sentence_transformers_versions_are_refused(tiny_model, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sentence_transformers, "__version__", "6.2.0")

    with pytest.raises(RuntimeError, match="6.2.0"), record_encode(wrapped(tiny_model)):
        pass

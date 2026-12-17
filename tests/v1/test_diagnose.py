from __future__ import annotations

from pathlib import Path

import mteb
import numpy as np
import pytest
import torch
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper
from sentence_transformers import SentenceTransformer

from embedparity.core.encoders import record_encode
from embedparity.v1 import calibrate, diagnose
from embedparity.v1.diagnose import ManualHypothesis, model_prompts, no_prompt, prepare_variant, variant_model_kwargs

PROMPTS = {"query": "query: ", "document": "passage: "}


def wrapped(model: SentenceTransformer, prompts: dict[str, str] = PROMPTS) -> SentenceTransformerEncoderWrapper:
    return SentenceTransformerEncoderWrapper(model, model_prompts=prompts)


def main_score(wrapper, task, out_dir: Path) -> float:
    result = mteb.evaluate(
        wrapper, task, cache=None, prediction_folder=out_dir, encode_kwargs={"batch_size": 2}, co2_tracker=False
    )
    return result.task_results[0].scores["test"][0]["main_score"]


@pytest.fixture
def tiny_loader(tiny_model_dir: Path, monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    loads: list[dict] = []

    def get_model(name, revision=None, device="cpu", model_kwargs=None):
        loads.append({"name": name, "revision": revision, "model_kwargs": model_kwargs})
        return wrapped(SentenceTransformer(str(tiny_model_dir), device="cpu", model_kwargs=model_kwargs))

    monkeypatch.setattr(mteb, "get_model", get_model)
    return loads


def test_the_verdict_names_one_closing_variant_several_or_none() -> None:
    assert diagnose.verdict([]) == "unexplained"
    assert diagnose.verdict(["fp16"]) == "explained"
    assert diagnose.verdict(["bf16", "fp16"]) == "several"


@pytest.mark.parametrize(
    ("variant", "dtype", "attention"),
    [("reference", torch.float32, None), ("fp16", torch.float16, None), ("bf16", torch.bfloat16, None)]
    + [("eager-attention", torch.float32, "eager")],
)
def test_each_variant_loads_the_dtype_and_attention_it_names(tiny_model_dir: Path, variant, dtype, attention) -> None:
    model = SentenceTransformer(str(tiny_model_dir), device="cpu", model_kwargs=variant_model_kwargs(variant))

    assert {p.dtype for p in model.parameters() if p.is_floating_point()} == {dtype}
    if attention is not None:
        assert model[0].auto_model.config._attn_implementation == attention


def test_the_prompt_variants_drop_every_prompt_or_use_the_models_own() -> None:
    own = model_prompts({"query": "q: ", "document": ""})

    assert no_prompt("query", "Instruct: x\nQuery:") == ""
    assert (own("query", "mteb"), own("document", "mteb"), own(None, "mteb")) == ("q: ", "", "")


def test_padding_flips_and_the_limit_drops_to_512(tiny_model: SentenceTransformer) -> None:
    wrapper = wrapped(tiny_model)
    tokenizer = tiny_model[0].tokenizer
    assert tokenizer.padding_side == "right"

    assert prepare_variant(wrapper, "padding-flipped") is None
    assert tokenizer.padding_side == "left"
    prepare_variant(wrapper, "padding-flipped")
    assert tokenizer.padding_side == "right"
    prepare_variant(wrapper, "max-512")
    assert tiny_model.max_seq_length == 512
    tiny_model.prompts = {"query": "q: "}
    assert prepare_variant(wrapper, "model-prompts")("query", "mteb") == "q: "


def test_the_override_reaches_the_model_and_is_what_gets_recorded(tiny_model, tiny_scifact, tmp_path: Path) -> None:
    wrapper = wrapped(tiny_model)
    with record_encode(wrapper, prompt_override=lambda prompt_type, prompt: "z ") as overridden:
        main_score(wrapper, tiny_scifact, tmp_path / "overridden")
    native = wrapped(tiny_model, {"query": "z ", "document": "z "})
    with record_encode(native) as expected:
        main_score(native, tiny_scifact, tmp_path / "native")

    assert {c.prompt for c in overridden} == {"z "}
    assert [c.texts for c in overridden] == [c.texts for c in expected]
    for got, want in zip(overridden, expected, strict=True):
        np.testing.assert_array_equal(got.vectors, want.vectors)


def test_the_diagnosis_runs_every_variant_against_the_published_score(
    tiny_loader, tiny_scifact, tmp_path: Path
) -> None:
    record = diagnose.diagnose("tiny", "rev", "SciFact", 0.5, tmp_path, "cpu", 0.002)

    assert list(record["variants"]) == list(diagnose.VARIANTS)
    for name, result in record["variants"].items():
        assert "error" not in result, (name, result)
        assert result["gap"] == pytest.approx(abs(result["score"] - 0.5))
    assert record["variants"]["no-prompt"]["prompts"] == [""]
    assert record["variants"]["fp16"]["prompts"] == ["passage: ", "query: "]
    assert record["closing"] == sorted(n for n, r in record["variants"].items() if r["gap"] <= 0.002)
    assert record["verdict"] == diagnose.verdict(record["closing"])
    assert [load["model_kwargs"] for load in tiny_loader] == [variant_model_kwargs(v) for v in diagnose.VARIANTS]


def test_a_manual_hypothesis_runs_labelled_and_reports_when_its_text_never_occurs(
    tiny_loader, tiny_scifact, tmp_path: Path
) -> None:
    manual = [ManualHypothesis("SciFact", "query:", "x:", "test"), ManualHypothesis("SciFact", "absent", "y", "test")]

    record = diagnose.diagnose("tiny", "rev", "SciFact", 0.5, tmp_path, "cpu", 0.002, manual)

    applied, absent = record["manual"]
    assert (applied["source"], "error" in applied, "x: " in applied["prompts"]) == ("test", False, True)
    assert absent["error"] == "'absent' never occurred in a prompt"


def test_a_variant_that_cannot_run_is_reported_not_raised(
    tiny_loader, tiny_scifact, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def out_of_memory(*args, **kwargs):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(mteb, "evaluate", out_of_memory)

    result = diagnose.run_variant(
        "tiny", "rev", "SciFact", 0.5, tmp_path, "cpu", variant_model_kwargs("fp16"), lambda wrapper: None
    )

    assert result == {"error": "OutOfMemoryError: CUDA out of memory"}


SPEC = calibrate.ModelSpec("org/model", "rev", False, 512, {"SciFact": 0.5, "STS12": 0.8})


@pytest.fixture
def diagnoses(monkeypatch: pytest.MonkeyPatch) -> dict:
    verdicts: dict = {"calls": []}

    def fake(name, revision, task, published, out_dir, device, tolerance, manual=()):
        verdicts["calls"].append(task)
        return {"verdict": verdicts[task]}

    monkeypatch.setattr(calibrate, "diagnose", fake)
    return verdicts


def test_an_unexplained_confirmatory_gap_stops_the_model(diagnoses, tmp_path: Path) -> None:
    diagnoses["SciFact"] = "unexplained"
    report: dict = {}

    with pytest.raises(SystemExit, match="no generic factor closes the gap"):
        calibrate.check_published(SPEC, {"SciFact": 0.51, "STS12": 0.8}, tmp_path, report)

    assert (tmp_path / "reproduce.json").exists()
    assert diagnoses["calls"] == ["SciFact"]


def test_an_explained_confirmatory_gap_lets_the_model_proceed(diagnoses, tmp_path: Path) -> None:
    diagnoses["SciFact"] = "explained"
    report: dict = {}

    calibrate.check_published(SPEC, {"SciFact": 0.51, "STS12": 0.8}, tmp_path, report)

    assert report["diagnosis"] == {"SciFact": {"verdict": "explained"}}
    assert report["published"]["SciFact"]["gap"] == pytest.approx(0.01)


def test_a_gap_on_another_task_is_diagnosed_but_never_stops_the_model(diagnoses, tmp_path: Path) -> None:
    diagnoses["STS12"] = "unexplained"
    report: dict = {}

    calibrate.check_published(SPEC, {"SciFact": 0.5014, "STS12": 0.804}, tmp_path, report)

    assert report["diagnosis"] == {"STS12": {"verdict": "unexplained"}}
    assert diagnoses["calls"] == ["STS12"]
    assert not (tmp_path / "reproduce.json").exists()

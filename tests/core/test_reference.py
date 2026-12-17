from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import mteb
import numpy as np
import pytest
import torch
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Dense, Normalize, Pooling, Transformer
from transformers.activations import GELUActivation, GELUTanh

import embedparity.core.reference as reference
from embedparity.core.encoders import RecordedCall
from embedparity.core.reference import (
    distinct_vectors,
    embedded_strings,
    encode_reference,
    encode_reference_ids,
    fetch_snapshot,
    load_reference_model,
    max_copy_deviation,
    run_mteb_reference,
)
from tests.conftest import build_tiny_bert

REVISION = "0123456789abcdef0123456789abcdef01234567"
TEXTS = ["alpha beta", "gamma", "delta x y z", "claim"]


def save_sentence_model(directory: Path, base: Path, dense: bool) -> Path:
    transformer = Transformer(str(base))
    dim = transformer.get_embedding_dimension()
    modules = [transformer, Pooling(dim, "cls")]
    if dense:
        modules.append(Dense(dim, dim, activation_function=torch.nn.Tanh()))
    modules.append(Normalize())
    SentenceTransformer(modules=modules, device="cpu").save(str(directory))
    return directory


@pytest.fixture
def snapshot(tmp_path: Path) -> Path:
    torch.manual_seed(1)
    base = build_tiny_bert(tmp_path / "base")
    return save_sentence_model(tmp_path / REVISION, base, dense=True)


def activation_types(model: SentenceTransformer) -> set[type]:
    return {type(m) for m in model.modules() if type(m).__module__ == "transformers.activations"}


def test_a_bf16_checkpoint_loads_as_float32(tmp_path: Path) -> None:
    base = build_tiny_bert(tmp_path / "base")
    model = SentenceTransformer(modules=[Transformer(str(base)), Pooling(16, "mean")], device="cpu")
    model.to(torch.bfloat16).save(str(tmp_path / "bf16"))

    loaded = load_reference_model(tmp_path / "bf16")

    assert {p.dtype for p in loaded.parameters()} == {torch.float32}


def test_a_float16_model_is_refused() -> None:
    model = SentenceTransformer(modules=[torch.nn.Linear(2, 2).to(torch.float16)], device="cpu")

    with pytest.raises(ValueError, match="float32"):
        reference._check_float32(model)


def test_hidden_act_swaps_every_activation(snapshot: Path) -> None:
    erf = load_reference_model(snapshot)
    tanh = load_reference_model(snapshot, hidden_act="gelu_pytorch_tanh")

    assert activation_types(erf) == {GELUActivation}
    assert activation_types(tanh) == {GELUTanh}
    erf_vectors, tanh_vectors = encode_reference(erf, TEXTS, 4), encode_reference(tanh, TEXTS, 4)
    assert not np.array_equal(erf_vectors, tanh_vectors), "the swap must change the output"
    np.testing.assert_allclose(erf_vectors, tanh_vectors, atol=1e-3)


def test_drop_dense_removes_dense_and_refuses_a_model_without_one(snapshot: Path, tmp_path: Path) -> None:
    full = load_reference_model(snapshot)
    reduced = load_reference_model(snapshot, drop_dense=True)
    plain = save_sentence_model(tmp_path / "plain", tmp_path / "base", dense=False)

    assert any(isinstance(m, Dense) for m in full)
    assert not any(isinstance(m, Dense) for m in reduced)
    with pytest.raises(ValueError, match="no Dense"):
        load_reference_model(plain, drop_dense=True)


def test_encode_reference_keeps_order_and_shape(snapshot: Path) -> None:
    model = load_reference_model(snapshot)

    forward = encode_reference(model, TEXTS, 2)
    backward = encode_reference(model, TEXTS[::-1], 3)

    assert forward.dtype == np.float32 and forward.shape == (4, 16)
    np.testing.assert_allclose(forward, backward[::-1], atol=1e-6)


def test_encode_reference_rejects_non_finite_rows(snapshot: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = load_reference_model(snapshot)
    poisoned = np.ones((4, 16), dtype=np.float32)
    poisoned[2, 5] = np.nan
    monkeypatch.setattr(model, "encode", lambda *args, **kwargs: poisoned)

    with pytest.raises(ValueError, match=r"rows \[2\]"):
        encode_reference(model, TEXTS, 4)


def test_ids_reproduce_the_text_path(snapshot: Path) -> None:
    model = load_reference_model(snapshot)
    ids = [model[0].tokenizer(text, add_special_tokens=True)["input_ids"] for text in TEXTS]

    from_ids = encode_reference_ids(model, ids, 1)
    from_text = encode_reference(model, TEXTS, 1)

    assert np.array_equal(from_ids, from_text)
    np.testing.assert_allclose(encode_reference_ids(model, ids, 4), from_text, atol=1e-6)


class _OnDevice:
    def __init__(self, rows: int) -> None:
        self.rows = rows

    def to(self, dtype: torch.dtype) -> _OnDevice:
        return self

    def cpu(self) -> torch.Tensor:
        return torch.ones((self.rows, 2))

    def numpy(self) -> None:
        raise TypeError("can't convert a GPU tensor to numpy; copy it to the CPU first")


class _DeviceModel:
    # Stands in for a model on a GPU: a CPU-only machine can still place tensors on the meta device
    device = torch.device("meta")

    def __getitem__(self, index: int) -> SimpleNamespace:
        return SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0))

    def __call__(self, features: dict) -> dict:
        assert features["input_ids"].device == self.device
        assert features["attention_mask"].device == self.device
        return {"sentence_embedding": _OnDevice(features["input_ids"].shape[0])}


def test_ids_reach_the_model_s_device_and_come_back_to_the_cpu() -> None:
    vectors = encode_reference_ids(_DeviceModel(), [[5, 6, 2], [5, 2]], 2)

    assert vectors.shape == (2, 2)
    assert vectors.dtype == np.float32


def test_copies_and_prompts_are_checked() -> None:
    rows = np.eye(3, dtype=np.float32)
    nudged = np.array([1.0, 0.01, 0.0], dtype=np.float32)
    calls = [
        RecordedCall("STS12", None, None, ("a", "b"), rows[:2]),
        RecordedCall("STS12", None, None, ("a", "c"), np.stack([nudged, rows[2]])),
    ]

    assert list(distinct_vectors(calls, "STS12")) == [(None, "a"), (None, "b"), (None, "c")]
    assert embedded_strings(calls, "STS12")[(None, "c")] == "c"
    assert max_copy_deviation(calls, "STS12") == pytest.approx(1 - 1 / np.sqrt(1 + 0.01**2), rel=1e-3)
    conflicting = [*calls, RecordedCall("STS12", None, "x: ", ("a",), rows[:1])]
    with pytest.raises(ValueError, match="embedded as both"):
        embedded_strings(conflicting, "STS12")


def test_fetch_snapshot_takes_one_weights_file_per_module(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    files = [
        "config.json",
        "model.safetensors",
        "pytorch_model.bin",
        "2_Dense/config.json",
        "2_Dense/pytorch_model.bin",
    ]
    requested = {}
    monkeypatch.setattr(reference.HfApi, "list_repo_files", lambda self, repo, revision: files)

    def fake_download(repo, revision, allow_patterns):
        requested["patterns"] = allow_patterns
        return str(tmp_path / revision)

    monkeypatch.setattr(reference, "snapshot_download", fake_download)

    assert fetch_snapshot("org/model", REVISION) == tmp_path / REVISION
    assert "model.safetensors" in requested["patterns"] and "pytorch_model.bin" not in requested["patterns"]
    assert "2_Dense/pytorch_model.bin" in requested["patterns"]
    monkeypatch.setattr(reference, "snapshot_download", lambda repo, revision, allow_patterns: str(tmp_path / "main"))
    with pytest.raises(ValueError, match="not the pinned revision"):
        fetch_snapshot("org/model", REVISION)


def test_run_mteb_reference_records_and_scores(
    snapshot: Path, tiny_scifact, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = load_reference_model(snapshot)
    wrapper = SentenceTransformerEncoderWrapper(model, model_prompts={"query": "query: ", "document": "passage: "})
    monkeypatch.setattr(reference, "hf_hub_download", lambda repo, name, revision: str(snapshot / name))
    monkeypatch.setattr(mteb, "get_model", lambda name, revision, device, model_kwargs: wrapper)
    monkeypatch.setattr(reference, "EXPECTED_TEXTS", {"SciFact": {"query": 3, "document": 4}})

    run = run_mteb_reference("org/model", REVISION, ["SciFact"], tmp_path / "ref")

    assert set(run.scores) == {"SciFact"}
    assert [c.prompt for c in run.calls] == ["query: ", "passage: "]
    assert (tmp_path / "ref" / "calls.npz").exists() and (tmp_path / "ref" / "reference.json").exists()
    with pytest.raises(FileExistsError):
        run_mteb_reference("org/model", REVISION, ["SciFact"], tmp_path / "ref")
    monkeypatch.setattr(reference, "EXPECTED_TEXTS", {"SciFact": {"query": 300, "document": 5183}})
    with pytest.raises(ValueError, match="expected"):
        run_mteb_reference("org/model", REVISION, ["SciFact"], tmp_path / "ref2")


def test_the_device_reaches_sentence_transformers_and_mteb(
    snapshot: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    devices: list[str] = []

    def spy(*args, device, **kwargs):
        devices.append(device)
        return SentenceTransformer(*args, device="cpu", **kwargs)

    monkeypatch.setattr(reference, "SentenceTransformer", spy)
    load_reference_model(snapshot, drop_dense=True, device="cuda")
    assert devices == ["cuda", "cuda"]

    seen: dict[str, str] = {}

    def get_model(name, revision, device, model_kwargs):
        seen["device"] = device
        raise RuntimeError("stopped after get_model")

    monkeypatch.setattr(reference, "hf_hub_download", lambda repo, name, revision: str(snapshot / name))
    monkeypatch.setattr(mteb, "get_model", get_model)
    with pytest.raises(RuntimeError, match="stopped after get_model"):
        run_mteb_reference("org/model", REVISION, ["SciFact"], tmp_path / "ref", device="cuda")
    assert seen == {"device": "cuda"}


def test_fetch_snapshot_takes_every_dense_layer_the_model_uses(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    used = ["2_Dense", "3_Dense"]
    files = ["config.json", "modules.json", "model.safetensors"]
    files += [f"{folder}/{name}" for folder in [*used, "2_Dense_256"] for name in ("config.json", "model.safetensors")]
    modules = [{"path": folder, "type": "sentence_transformers.models.Dense"} for folder in used]
    (tmp_path / "modules.json").write_text(json.dumps([{"path": "", "type": "x.Transformer"}, *modules]))
    asked: list[list[str]] = []

    def fake_download(repo, revision, allow_patterns):
        asked.append(allow_patterns)
        return str(tmp_path / REVISION)

    monkeypatch.setattr(reference.HfApi, "list_repo_files", lambda self, repo, revision: files)
    monkeypatch.setattr(reference, "hf_hub_download", lambda repo, name, revision: str(tmp_path / name))
    monkeypatch.setattr(reference, "snapshot_download", fake_download)
    fetch_snapshot("org/model", REVISION)
    dense = [pattern for pattern in asked[0] if "Dense" in pattern]
    assert dense == [f"{folder}/{name}" for folder in used for name in ("config.json", "model.safetensors")]

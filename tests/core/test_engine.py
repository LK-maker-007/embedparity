from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Normalize, Pooling, Transformer

from embedparity.core.gate import TAU
from embedparity.core.machine import free_port
from embedparity.core.reference import encode_reference, load_reference_model
from embedparity.core.tei import DOCKER_CONTEXT, embed, tei_server, tokenize
from embedparity.v1.probes import cosines
from tests.conftest import build_tiny_bert

IMAGE = "ghcr.io/huggingface/text-embeddings-inference:cpu-1.0.0"
REVISION = "0123456789abcdef0123456789abcdef01234567"
TEXTS = ["alpha beta gamma", "delta", "query : claim x y", "z alpha", "beta beta beta delta", "gamma claim"]


def local_digest() -> str | None:
    process = subprocess.run(
        ["docker", "--context", DOCKER_CONTEXT, "image", "inspect", "--format", "{{json .RepoDigests}}", IMAGE],
        capture_output=True,
        text=True,
    )
    return json.loads(process.stdout)[0].split("@", 1)[1] if process.returncode == 0 else None


DIGEST = local_digest()
pytestmark = pytest.mark.skipif(DIGEST is None, reason=f"{IMAGE} is not in the Docker context {DOCKER_CONTEXT}")


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory: pytest.TempPathFactory) -> Path:
    torch.manual_seed(3)
    root = tmp_path_factory.mktemp("hub")
    # Weights this large put GeLU inputs near |x| = 3, where tanh and erf GeLU differ by up to 4.7e-4
    base = build_tiny_bert(root / "base", initializer_range=1.0)
    transformer = Transformer(str(base))
    model = SentenceTransformer(
        modules=[transformer, Pooling(transformer.get_embedding_dimension(), "mean"), Normalize()], device="cpu"
    )
    path = root / "models--embedparity--tiny" / "snapshots" / REVISION
    model.save(str(path))
    # The pinned models carry the pre-6.0 config layout, which every TEI version reads
    legacy = {
        "1_Pooling/config.json": {
            "word_embedding_dimension": transformer.get_embedding_dimension(),
            "pooling_mode_cls_token": False,
            "pooling_mode_mean_tokens": True,
            "pooling_mode_max_tokens": False,
            "pooling_mode_mean_sqrt_len_tokens": False,
        },
        "sentence_bert_config.json": {"max_seq_length": 32, "do_lower_case": False},
        "modules.json": [
            {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
            {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
            {"idx": 2, "name": "2", "path": "2_Normalize", "type": "sentence_transformers.models.Normalize"},
        ],
    }
    for name, content in legacy.items():
        (path / name).write_text(json.dumps(content), encoding="utf-8")
    # The current huggingface_hub links large files through the repository's blobs/ into the cache-wide blobs/
    store = root / "blobs" / "ab" / "weights"
    store.parent.mkdir(parents=True)
    (path / "model.safetensors").rename(store)
    (root / "models--embedparity--tiny" / "blobs").mkdir()
    (root / "models--embedparity--tiny" / "blobs" / "weights").symlink_to("../../blobs/ab/weights")
    (path / "model.safetensors").symlink_to("../../blobs/weights")
    return path


@pytest.fixture(scope="module")
def served(snapshot: Path, tmp_path_factory: pytest.TempPathFactory):
    log = tmp_path_factory.mktemp("tei") / "tei.log"
    with tei_server(IMAGE, DIGEST, "embedparity/tiny", REVISION, free_port(), log, mount=snapshot) as server:
        yield server, embed(server, TEXTS, len(TEXTS)), tokenize(server, TEXTS)


def test_the_real_log_and_info_identify_candle_in_float32(served) -> None:
    server, _, _ = served

    assert server.backend == "candle"
    assert server.info["model_dtype"] == "float32"
    assert server.version == "1.0.0"


def test_tei_token_ids_equal_the_reference_tokenizer(served, snapshot: Path) -> None:
    _, _, ids = served
    tokenizer = load_reference_model(snapshot)[0].tokenizer

    assert ids == [tokenizer(text, add_special_tokens=True)["input_ids"] for text in TEXTS]


def test_tei_computes_tanh_gelu(served, snapshot: Path) -> None:
    _, vectors, _ = served
    erf = encode_reference(load_reference_model(snapshot), TEXTS, len(TEXTS))
    tanh = encode_reference(load_reference_model(snapshot, hidden_act="gelu_pytorch_tanh"), TEXTS, len(TEXTS))

    gap_to_erf = 1.0 - cosines(vectors, erf)
    gap_to_tanh = 1.0 - cosines(vectors, tanh)

    assert np.all(gap_to_tanh < gap_to_erf), f"tanh {gap_to_tanh}, erf {gap_to_erf}"
    assert np.all(cosines(vectors, tanh) >= TAU)


def test_an_input_alone_equals_the_same_input_in_a_batch(served) -> None:
    server, vectors, _ = served

    alone = embed(server, TEXTS, 1)

    assert np.all(cosines(alone, vectors) >= TAU)

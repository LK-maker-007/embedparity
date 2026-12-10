from __future__ import annotations

from pathlib import Path

import mteb
import numpy as np
import pytest
from datasets import Dataset, DatasetDict
from sentence_transformers import SentenceTransformer
from sentence_transformers.base.modules import Normalize, Transformer
from sentence_transformers.sentence_transformer.modules import Pooling
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

WORDS = ["alpha", "beta", "gamma", "delta", "query", "passage", ":", "claim", "doc", "x", "y", "z"]


def build_tiny_bert(directory: Path, hidden_act: str = "gelu", initializer_range: float = 0.02) -> Path:
    vocab = {token: i for i, token in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", *WORDS])}
    tokenizer = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.BertNormalizer(lowercase=True)
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])]
    )
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        model_max_length=32,
    )
    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=24,
        max_position_embeddings=32,
        hidden_act=hidden_act,
        initializer_range=initializer_range,
    )
    model = BertModel(config, add_pooling_layer=False)
    model.save_pretrained(directory)
    fast.save_pretrained(directory)
    return directory


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    import torch

    torch.manual_seed(0)
    return build_tiny_bert(tmp_path_factory.mktemp("tiny-bert"))


@pytest.fixture
def tiny_model(tiny_model_dir: Path) -> SentenceTransformer:
    transformer = Transformer(str(tiny_model_dir))
    return SentenceTransformer(
        modules=[transformer, Pooling(transformer.get_embedding_dimension(), "mean"), Normalize()], device="cpu"
    )


@pytest.fixture
def tiny_scifact(monkeypatch: pytest.MonkeyPatch):
    task = mteb.get_task("SciFact")
    corpus = Dataset.from_dict(
        {"id": ["d1", "d2", "d3", "d4"], "title": ["", "claim", "", ""], "text": ["alpha", "beta", "gamma x", "delta"]}
    )
    queries = Dataset.from_dict({"id": ["q1", "q2", "q3"], "text": ["alpha y", "beta", "gamma"]})
    relevant_docs = {"q1": {"d1": 1}, "q2": {"d2": 1}, "q3": {"d3": 1, "d4": 1}}
    task.dataset = {
        "default": {"test": {"corpus": corpus, "queries": queries, "relevant_docs": relevant_docs, "top_ranked": None}}
    }
    task.data_loaded = True
    monkeypatch.setattr(mteb, "get_task", lambda name: task if name == "SciFact" else pytest.fail(name))
    return task


@pytest.fixture
def tiny_sts12(monkeypatch: pytest.MonkeyPatch):
    task = mteb.get_task("STS12")
    split = Dataset.from_dict(
        {
            "sentence1": ["alpha beta", "gamma", "delta x", "alpha beta", "y z"],
            "sentence2": ["alpha", "gamma delta", "x", "claim", "y z"],
            "score": [4.0, 2.5, 1.0, 0.5, 5.0],
        }
    )
    task.dataset = DatasetDict({"test": split})
    task.data_loaded = True
    monkeypatch.setattr(mteb, "get_task", lambda name: task if name == "STS12" else pytest.fail(name))
    return task


def unit_rows(rng: np.random.Generator, n: int, dim: int = 8) -> np.ndarray:
    rows = rng.standard_normal((n, dim)).astype(np.float32)
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)

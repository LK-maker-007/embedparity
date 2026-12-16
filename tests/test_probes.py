from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from embedparity.probes import (
    cosines,
    emulate_pretokenizer,
    p_dense,
    p_det,
    p_mask,
    p_pad,
    p_tok,
    visibility,
)
from tests.conftest import unit_rows

TAU = 0.9999


def e5_like_tokenizer(path: Path, legacy: bool) -> Path:
    vocab = [("<unk>", 0.0), ("▁Car", -1.0), ("Car", -2.0), ("▁", -3.0), ("▁a", -1.0), ("▁b", -1.0)]
    tokenizer = Tokenizer(models.Unigram(vocab, unk_id=0))
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always")]
    )
    tokenizer.save(str(path))
    if legacy:
        spec = json.loads(path.read_text(encoding="utf-8"))
        spec["pre_tokenizer"]["pretokenizers"][1] = {"type": "Metaspace", "replacement": "▁", "add_prefix_space": True}
        path.write_text(json.dumps(spec), encoding="utf-8")
    return path


def pieces(tokenizer: Tokenizer, text: str) -> list[str]:
    return [piece for piece, _ in tokenizer.pre_tokenizer.pre_tokenize_str(text)]


def batch_dependent(texts: np.ndarray, in_batch: bool) -> np.ndarray:
    return texts + (0.05 if in_batch else 0.0)


def test_cosines_checks_shapes_and_zero_rows() -> None:
    a = np.array([[1.0, 0.0], [0.0, 2.0]])

    np.testing.assert_allclose(cosines(a, np.array([[2.0, 0.0], [1.0, 1.0]])), [1.0, np.sqrt(0.5)])
    with pytest.raises(ValueError, match="one shape"):
        cosines(a, a[:1])
    with pytest.raises(ValueError, match=r"rows \[1\]"):
        cosines(a, np.array([[1.0, 0.0], [0.0, 0.0]]))


def test_visibility_finds_exactly_the_replaced_rows() -> None:
    rng = np.random.default_rng(0)
    reference = unit_rows(rng, 50)
    served = reference.copy()
    served[[3, 17, 41]] = unit_rows(rng, 3)

    assert visibility(served, reference, TAU) == [3, 17, 41]


def test_dense_probe_labels_all_three_outcomes() -> None:
    rng = np.random.default_rng(1)
    full, dense_free = unit_rows(rng, 20), unit_rows(rng, 20)

    assert p_dense(full, full, dense_free, TAU).label == "dense-applied"
    assert p_dense(dense_free, full, dense_free, TAU).label == "dense-missing"
    assert p_dense(unit_rows(rng, 20), full, dense_free, TAU).label == "unpredicted"


def test_tokenizer_probe_splits_mismatches_at_the_limit() -> None:
    ref = [list(range(600)), [1, 2, 3], [5, 6]]
    served = [list(range(599)) + [9], [1, 9, 3], [5, 6]]

    result = p_tok(served, ref, limit=512)

    assert result.label == "tok-bad"
    assert result.detail == {"inside_limit": [1], "past_limit": [0]}
    assert p_tok([list(range(599)) + [9]], [list(range(600))], limit=512).label == "tok-ok"


@pytest.mark.parametrize("legacy", [False, True])
def test_emulation_reproduces_each_tei_pre_tokenizer(tmp_path: Path, legacy: bool) -> None:
    path = e5_like_tokenizer(tmp_path / "tokenizer.json", legacy)

    assert pieces(emulate_pretokenizer(path, "0.3.0"), "Car Car Car") == ["▁Car", "▁Car", "▁Car"]
    assert pieces(emulate_pretokenizer(path, "0.4.0"), "Car Car Car") == ["▁Car", "Car", "Car"]
    assert pieces(emulate_pretokenizer(path, "0.6.0"), "Car Car Car") == ["▁Car", "▁Car", "▁Car"]
    assert pieces(emulate_pretokenizer(path, "0.6.0"), "a  b") == ["▁a", "▁", "▁b"]
    assert pieces(emulate_pretokenizer(path, "0.3.0"), "a  b") == ["▁a", "▁b"]


def test_emulation_refuses_other_versions_and_structures(tmp_path: Path) -> None:
    path = e5_like_tokenizer(tmp_path / "tokenizer.json", legacy=False)
    other = tmp_path / "bert.json"
    bert = Tokenizer(models.WordPiece({"[UNK]": 0}, unk_token="[UNK]"))
    bert.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    bert.save(str(other))

    with pytest.raises(ValueError, match="1.0.0"):
        emulate_pretokenizer(path, "1.0.0")
    with pytest.raises(ValueError, match="WhitespaceSplit then Metaspace"):
        emulate_pretokenizer(other, "0.4.0")


def test_mask_probe_catches_both_mechanisms() -> None:
    rng = np.random.default_rng(2)
    reference = unit_rows(rng, 10)
    alone = reference.copy()

    healthy = p_mask(alone, reference, batch_dependent(alone, False), alone, TAU)
    equal_length_bug = p_mask(alone, reference, batch_dependent(alone, True), alone, TAU)
    no_causal_mask = p_mask(unit_rows(rng, 10), reference, alone, alone, TAU)

    assert healthy.label == "mask-ok"
    assert equal_length_bug.label == "mask-bad" and equal_length_bug.detail["grouped_below_tau"] == 10
    assert no_causal_mask.label == "mask-bad"


def test_padding_and_determinism_probes() -> None:
    rows = unit_rows(np.random.default_rng(3), 7)

    assert p_pad(rows, rows, TAU).label == "pad-ok"
    assert p_pad(batch_dependent(rows, True), rows, TAU).label == "pad-bad"


def test_determinism_tells_randomness_from_batch_dependence() -> None:
    rows = unit_rows(np.random.default_rng(3), 7)
    moved = batch_dependent(rows, True)

    steady = p_det(rows, rows, rows, TAU, "batched")
    batch = p_det(rows, rows, moved, TAU, "batched")
    random = p_det(rows, moved, rows, TAU, "batched")
    unclear = p_det(rows, moved, rows, TAU, "concurrent-single")

    assert steady.label == "deterministic"
    assert batch.label == "batch-dependent"
    assert batch.detail["repeat_below"] == 0 and batch.detail["shuffle_below"] == 7
    assert random.label == "nondeterministic"
    assert random.detail["repeat_below"] == 7 and random.detail["shuffle_below"] == 0
    assert unclear.label == "undetermined" and unclear.detail["mode"] == "concurrent-single"


E5_TOKENIZER = Path(
    "~/.cache/huggingface/hub/models--intfloat--multilingual-e5-large/snapshots/"
    "3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3/tokenizer.json"
).expanduser()


@pytest.mark.skipif(not E5_TOKENIZER.exists(), reason=f"{E5_TOKENIZER} is not cached")
def test_emulation_on_the_real_e5_tokenizer() -> None:
    double = (
        "query: Input from  mental and physical health care professionals is effective at decreasing homelessness."
    )
    single = double.replace("from  mental", "from mental")
    reference = Tokenizer.from_file(str(E5_TOKENIZER))

    v040 = emulate_pretokenizer(E5_TOKENIZER, "0.4.0")
    v060 = emulate_pretokenizer(E5_TOKENIZER, "0.6.0")

    assert pieces(v040, "Car Car Car") == ["▁Car", "Car", "Car"]
    assert v040.encode(single).ids != reference.encode(single).ids
    assert v060.encode(single).ids == reference.encode(single).ids
    assert len(v060.encode(double).ids) == len(reference.encode(double).ids) + 1
    assert emulate_pretokenizer(E5_TOKENIZER, "0.3.0").encode(double).ids == reference.encode(double).ids

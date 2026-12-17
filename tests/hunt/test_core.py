from __future__ import annotations

import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from transformers import AutoTokenizer

from embedparity.hunt.attack.client import Reply
from embedparity.hunt.attack.inputs import (
    BLOCKS,
    PER_FAMILY,
    PREFIX_GROUPS,
    PREFIX_SIZE,
    Probe,
    cut_to,
    generate,
    special_count,
)
from embedparity.hunt.attack.passes import NOT_SENT, concurrent, statuses
from embedparity.hunt.commands.prepare import within_vocabulary
from embedparity.hunt.judge.oracles import agree, counts, norms, reference, sanity, tokens
from embedparity.hunt.prove.shrink import ddmin
from tests.conftest import WORDS, unit_rows

LIMIT = 32


@pytest.fixture(scope="module")
def tokenizer(tiny_model_dir: Path):
    return AutoTokenizer.from_pretrained(str(tiny_model_dir))


@pytest.fixture(scope="module")
def natural() -> list[str]:
    return [" ".join(WORDS[(i + j) % len(WORDS)] for j in range(3 + i % 5)) for i in range(500)]


@pytest.fixture(scope="module")
def probes(tokenizer, natural):
    return generate(tokenizer, LIMIT, natural)


def test_generate_is_deterministic(tokenizer, natural, probes):
    again = generate(tokenizer, LIMIT, natural)
    assert [(p.id, p.text, p.meta) for p in again] == [(p.id, p.text, p.meta) for p in probes]


def test_family_counts(tokenizer, probes):
    families = Counter(p.family for p in probes)
    assert families["natural"] == 500
    assert families["length"] == 8 * PER_FAMILY
    assert families["unicode"] == (len(BLOCKS) - 2) * PER_FAMILY + 2 * 2 * PER_FAMILY
    assert families["edge"] == 7 + 31
    assert families["special"] == 2 * len(tokenizer.all_special_tokens)
    assert families["prefix"] == PREFIX_GROUPS * PREFIX_SIZE
    assert len({p.id for p in probes}) == len(probes)


def test_length_probes_have_their_measured_count(tokenizer, probes):
    specials = special_count(tokenizer)
    targets = sorted({p.meta["target"] for p in probes if p.family == "length"})
    assert targets == sorted(
        [1, 2, 8, LIMIT - specials - 1, LIMIT - specials, LIMIT - specials + 1, 2 * LIMIT, 8 * LIMIT]
    )
    for probe in (p for p in probes if p.family == "length"):
        measured = len(tokenizer(probe.text, add_special_tokens=False)["input_ids"])
        assert measured == probe.meta["content_tokens"] == probe.meta["target"]


def test_nfc_and_nfd_forms(probes):
    unicode = {p.id: p for p in probes if p.family == "unicode"}
    for pid, probe in unicode.items():
        if pid.endswith("-NFD"):
            assert probe.text == unicodedata.normalize("NFD", probe.text)
            assert unicode[pid[: -len("-NFD")] + "-NFC"].text == unicodedata.normalize("NFC", probe.text)


def test_prefix_groups_share_their_prefix(probes):
    groups: dict[int, list[str]] = {}
    for probe in (p for p in probes if p.family == "prefix"):
        groups.setdefault(probe.meta["group"], []).append(probe.text)
    for texts in groups.values():
        shared = min(len(t) for t in texts)
        common = next((i for i in range(shared) if len({t[i] for t in texts}) > 1), shared)
        assert common > 0


def test_cut_to_refuses_a_short_text(tokenizer):
    with pytest.raises(ValueError, match="fewer"):
        cut_to(tokenizer, "alpha beta", 5)


def test_sanity_flags_nan_zero_and_width():
    rows = unit_rows(np.random.default_rng(0), 3)
    rows[1] = np.nan
    rows[2] = 0.0
    result = sanity(rows, ["a", "b", "c"], 8)
    assert result.failing == ("b", "c")
    assert sanity(rows[:1], ["a"], 9).failing == ("a",)


def test_agree_fires_only_below_tau_and_skips_zero_rows():
    rng = np.random.default_rng(1)
    a = unit_rows(rng, 3)
    b = a.copy()
    b[0] = unit_rows(rng, 1)[0]
    b[2] = 0.0
    result = agree("S1", a, b, ["x", "y", "z"])
    assert result.failing == ("x",)
    assert result.detail["excluded"] == ["z"]


def test_reference_leaves_out_inputs_unstable_in_the_reference():
    rng = np.random.default_rng(2)
    ref = unit_rows(rng, 2000)
    floor = ref.copy()
    floor[0] = unit_rows(rng, 1)[0]
    served = ref.copy()
    served[0] = unit_rows(rng, 1)[0]
    served[1] = unit_rows(rng, 1)[0]
    ids = [f"i{k}" for k in range(2000)]
    result = reference(served, ref, floor, ids)
    assert result.failing == ("i1",)
    assert result.detail["d_ref"] == 1


def test_reference_is_skipped_when_the_floor_is_exceeded():
    rng = np.random.default_rng(3)
    ref = unit_rows(rng, 10)
    result = reference(ref, ref, unit_rows(rng, 10), [str(k) for k in range(10)])
    assert result.failing == ()
    assert "skipped" in result.detail


def test_norms_reads_the_policy_and_fails_the_odd_row():
    rng = np.random.default_rng(4)
    ref = unit_rows(rng, 4) * 3.0
    served = ref / 3.0
    served[3] *= 2.0
    result = norms(served, ref, ["a", "b", "c", "d"])
    assert result.detail["policy"] == "unit"
    assert result.failing == ("d",)
    assert norms(ref, ref, ["a", "b", "c", "d"]).failing == ()


def test_tokens_and_counts():
    result = tokens([[1, 2, 3], [1, 2], [1, 9, 3]], [[1, 2, 3], [1, 2, 3], [1, 2, 3]], ["a", "b", "c"])
    assert result.failing == ("b", "c")
    assert result.values.tolist() == [-1, 2, 1]
    assert counts([3, 4, 5], [3, 4, 7], ["a", "b", "c"]).failing == ("c",)
    shifted = counts([5, 6, 9], [3, 4, 7], ["a", "b", "c"])
    assert shifted.failing == () and shifted.detail["policy_offset"] == 2


def test_ddmin_finds_a_one_minimal_failing_subset():
    items = list(range(40))
    shrunk, report = ddmin(items, lambda xs: 7 in xs and 23 in xs)
    assert sorted(shrunk) == [7, 23]
    assert report["minimal"]


def test_ddmin_reports_a_spent_budget():
    shrunk, report = ddmin(list(range(64)), lambda xs: 5 in xs, budget=3)
    assert not report["minimal"]
    assert 5 in shrunk


def test_ddmin_refuses_an_input_that_passes():
    with pytest.raises(ValueError, match="does not fail"):
        ddmin([1, 2, 3], lambda xs: False)


def test_a_dropped_connection_is_recorded_apart_from_an_unsent_input(probes):
    def send(texts):
        if texts[0] == probes[1].text:
            return Reply(0, None, None, "ConnectionResetError", 0.0)
        return Reply(200, np.ones((len(texts), 4)), None, None, 0.0)

    result = concurrent("concurrent-2", send, probes, [0, 1, 2], 2, 0)
    assert result.status[:3].tolist() == [200, 0, 200]
    assert (result.status[3:] == NOT_SENT).all()
    assert statuses({"concurrent-2": result})["concurrent-2"] == {"not sent": len(probes) - 3, "0": 1, "200": 2}


def test_a_text_the_model_has_no_row_for_is_left_out_by_name(tokenizer) -> None:
    items = [Probe("a", "special", "alpha beta"), Probe("b", "special", "z"), Probe("c", "edge", "")]
    size = tokenizer("z", add_special_tokens=False)["input_ids"][0]
    kept, left_out = within_vocabulary(tokenizer, items, size)
    assert [probe.id for probe in kept] == ["a", "c"] and left_out == ["b"]
    assert within_vocabulary(tokenizer, items, None) == (items, [])

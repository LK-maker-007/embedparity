from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

import embedparity.calibrate as calibrate
from embedparity.calibrate import (
    CASES,
    MODELS,
    STAGES,
    combine_labels,
    encode_counts,
    equal_length_groups,
    held_out_texts,
    long_inputs,
    main,
    mechanism_part,
    truncate_ids,
)


def words(text: str) -> int:
    return len(text.split())


def test_the_case_table_matches_section_four() -> None:
    assert len(CASES) == 13
    assert {c.case for c in CASES.values() if c.request_batch == 1} == {"lb-194", "lb-1101"}
    assert {c.model for c in CASES.values()} == set(MODELS) == {m for models in STAGES.values() for m in models}
    assert [c.case for c in CASES.values() if c.backend == "ort"] == [
        "e5-1101",
        "q3-ort-174",
        "lb-ort-1101",
        "ctl-1101",
    ]
    for case in CASES.values():
        candle_bert = case.backend == "candle" and MODELS[case.model].bert_family
        assert case.reference == ("tanh" if candle_bert else "own" if case.case == "lb-ort-1101" else "erf"), case
        assert len(case.revision) == 40


def test_held_out_keeps_each_new_non_test_text_once_in_file_order(tmp_path: Path, monkeypatch) -> None:
    queries = [
        {"_id": "1", "text": "test claim"},
        {"_id": "2", "text": "train claim"},
        {"_id": "3", "text": "test claim"},
        {"_id": "4", "text": "other claim"},
        {"_id": "5", "text": "train claim"},
    ]
    (tmp_path / "queries.jsonl").write_text("\n".join(json.dumps(q) for q in queries) + "\n", encoding="utf-8")
    (tmp_path / "qrels.jsonl").write_text(
        json.dumps({"query-id": "1", "corpus-id": "9", "score": 1}), encoding="utf-8"
    )
    monkeypatch.setattr(calibrate, "HELD_OUT_SIZE", 2)

    assert held_out_texts(tmp_path / "queries.jsonl", tmp_path / "qrels.jsonl") == ["train claim", "other claim"]
    monkeypatch.setattr(calibrate, "HELD_OUT_SIZE", 805)
    with pytest.raises(ValueError, match="805"):
        held_out_texts(tmp_path / "queries.jsonl", tmp_path / "qrels.jsonl")


SCIFACT = Path(
    "~/.cache/huggingface/hub/datasets--mteb--scifact/snapshots/d56462d0e63a25450459c4f213e49ffdb866f7f9"
).expanduser()


@pytest.mark.skipif(not (SCIFACT / "queries.jsonl").exists(), reason=f"{SCIFACT} is not cached")
def test_held_out_on_the_pinned_scifact_files() -> None:
    texts = held_out_texts(SCIFACT / "queries.jsonl", SCIFACT / "qrels" / "test.jsonl")

    assert len(texts) == len(set(texts)) == 805
    assert texts.count("Adult tissue-resident macrophages are seeded before birth.") == 1
    assert texts.count("Adult tissue-resident macrophages stem from the embryonal yolk sac and fetal liver.") == 1
    assert "Obesity decreases life quality." not in texts
    assert "There is no association between HNF4A mutations and diabetes risks." not in texts


def test_equal_length_groups_take_texts_in_file_order() -> None:
    texts = ["a b", "c", "d e", "f", "g h", "i", "j k"]

    assert equal_length_groups(texts, words, size=2, groups=2) == [["a b", "d e"], ["c", "f"]]
    with pytest.raises(ValueError, match="Only 1 groups"):
        equal_length_groups(texts[:3], words, size=2, groups=2)


def test_long_inputs_restart_after_an_overshoot() -> None:
    texts = ["a b", "c d e f g h", "i j", "k l", "m n"]

    assert long_inputs(texts, words, n=1, low=4, high=5) == ["i j k l"]
    with pytest.raises(ValueError, match="Only 0 long inputs"):
        long_inputs(texts[:2], words, n=1, low=4, high=5)


def test_truncation_keeps_the_trailing_special_token() -> None:
    assert truncate_ids([0, 5, 6, 7, 2], 4) == [0, 5, 6, 2]
    assert truncate_ids([0, 5, 2], 4) == [0, 5, 2]


def test_labels_combine_by_precedence() -> None:
    ok = mechanism_part(False, [])
    visible = mechanism_part(True, [3, 1])
    invisible = mechanism_part(True, [])
    gross = mechanism_part(True, [], gross=True)
    excluded = {"label": "excluded", "reason": "nondeterministic output"}

    assert combine_labels([ok]) == {"label": "ok", "gross": False, "visible": [], "reasons": []}
    assert combine_labels([ok, invisible])["label"] == "bad-invisible"
    assert combine_labels([invisible, visible]) == {
        "label": "bad-visible",
        "gross": False,
        "visible": [1, 3],
        "reasons": [],
    }
    assert combine_labels([gross])["gross"] is True
    assert combine_labels([gross, visible])["gross"] is False
    assert combine_labels([visible, excluded])["reasons"] == ["nondeterministic output"]


def test_encode_counts_match_section_eleven() -> None:
    n, r, probes = 10429, 11699, 1800
    # Section 11, pass by pass: R, the batch-1 floor, step A for BERT-family models, LaBSE's Dense-free and
    # 836121a0 references, e5-040's two id passes, then per case the main pass, the probes and any alone pass
    expected = {
        "labse": r + n + n + 3 * n + 4 * (n + probes),
        "minilm": r + n + n + 1 * (n + probes),
        "qwen3": r + n + 3 * (n + probes) + 3 * n,
        "e5": r + n + n + 2 * n + 5 * (n + probes),
    }

    assert {model: sum(encode_counts(model)) for model in MODELS} == expected


def test_the_command_line_takes_exactly_one_command() -> None:
    with pytest.raises(SystemExit):
        main([])
    with pytest.raises(SystemExit):
        main(["--case", "lb-173", "--gate"])
    with pytest.raises(SystemExit):
        main(["--case", "no-such-case"])


def test_limit_cpus_pins_the_process_and_torch() -> None:
    script = "import os, torch; from embedparity.calibrate import limit_cpus; limit_cpus(4); "
    script += "print(sorted(os.sched_getaffinity(0)), torch.get_num_threads())"
    output = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True).stdout

    assert output.strip() == "[0, 1, 2, 3] 4"

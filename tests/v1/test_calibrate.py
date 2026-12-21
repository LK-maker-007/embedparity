from __future__ import annotations

import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import embedparity.v1.calibrate as calibrate
from embedparity.core import held_out
from embedparity.core.held_out import held_out_texts
from embedparity.core.machine import Machine, machine_from_env, parse_cpus
from embedparity.core.tei import ContainerOutOfMemory
from embedparity.v1.calibrate import (
    CASES,
    MODELS,
    STAGES,
    combine_labels,
    configure_cuda,
    determinism_exclusion,
    encode_counts,
    equal_length_groups,
    gate_gpu,
    long_inputs,
    main,
    mechanism_part,
    run_stage,
    tok_probe_ids,
    truncate_ids,
)
from embedparity.v1.probes import p_tok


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
    monkeypatch.setattr(held_out, "HELD_OUT_SIZE", 2)

    assert held_out_texts(tmp_path / "queries.jsonl", tmp_path / "qrels.jsonl") == ["train claim", "other claim"]
    monkeypatch.setattr(held_out, "HELD_OUT_SIZE", 805)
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


def test_tei_0_3_0_is_probed_on_the_ids_its_model_receives() -> None:
    long, short = [0, 5, 6, 7, 2], [0, 5, 2]

    served, ref = tok_probe_ids("0.3.0", [long, short], [long, short], 4)

    assert (served, ref) == ([[0, 5, 6, 7], short], [[0, 5, 6, 2], short])
    assert p_tok(served, ref, 4).detail["inside_limit"] == [0]
    assert tok_probe_ids("0.4.0", [long], [long], 4) == ([long], [long])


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
    # Two CPUs the machine has, so a two-core CI runner can pin them too
    cpus = sorted(os.sched_getaffinity(0))[:2]
    script = f"import os, torch; from embedparity.v1.calibrate import limit_cpus; limit_cpus({tuple(cpus)}); "
    script += "print(sorted(os.sched_getaffinity(0)), torch.get_num_threads())"
    output = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True).stdout

    assert output.strip() == f"{cpus} {len(cpus)}"


def test_machine_settings_default_to_the_laptop_and_parse_cpu_lists() -> None:
    assert machine_from_env({}) == Machine("cpu", (0, 1, 2, 3), "8g", "math")
    box = machine_from_env(
        {
            "EMBEDPARITY_DEVICE": "cuda",
            "EMBEDPARITY_CPUS": "8-15",
            "EMBEDPARITY_MEMORY": "24g",
            "EMBEDPARITY_ATTENTION": "efficient",
        }
    )

    assert box == Machine("cuda", tuple(range(8, 16)), "24g", "efficient")
    assert box.cpu_set == "8,9,10,11,12,13,14,15"
    assert parse_cpus("0,2,4-6") == (0, 2, 4, 5, 6)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("EMBEDPARITY_CPUS", "a"),
        ("EMBEDPARITY_CPUS", ""),
        ("EMBEDPARITY_CPUS", "3-1"),
        ("EMBEDPARITY_CPUS", "0,0-1"),
        ("EMBEDPARITY_DEVICE", "gpu"),
        ("EMBEDPARITY_MEMORY", "8 g"),
        ("EMBEDPARITY_MEMORY", "0g"),
        ("EMBEDPARITY_ATTENTION", "flash"),
    ],
)
def test_bad_machine_settings_are_refused(name: str, value: str) -> None:
    with pytest.raises(ValueError, match=name):
        machine_from_env({name: value})


def test_configure_cuda_refuses_without_the_cublas_setting(monkeypatch) -> None:
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)

    with pytest.raises(RuntimeError, match="CUBLAS_WORKSPACE_CONFIG"):
        configure_cuda("math")


def test_configure_cuda_refuses_without_exactly_one_gpu(monkeypatch) -> None:
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    with pytest.raises(RuntimeError, match="exactly one visible CUDA device, found 0"):
        configure_cuda("math")


def unit_rows(count: int, seed: int) -> np.ndarray:
    rows = np.random.default_rng(seed).standard_normal((count, 8)).astype(np.float32)
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def prepare_gate(tmp_path: Path, monkeypatch, served: list[np.ndarray], recorded_sha: str | None = None) -> np.ndarray:
    texts = ["first text", "second text", "third text"]
    cpu = unit_rows(3, seed=1)
    sha = recorded_sha if recorded_sha is not None else calibrate._texts_sha256(texts)
    np.savez(tmp_path / "e5-cpu.npz", vectors=cpu, texts=np.array(texts), texts_sha256=np.array(sha))
    monkeypatch.setattr(calibrate, "GATE_DIR", tmp_path)
    monkeypatch.setattr(calibrate, "fetch_snapshot", lambda name, revision: tmp_path)
    monkeypatch.setattr(calibrate, "load_reference_model", lambda snapshot, device: object())
    answers = iter(served)
    monkeypatch.setattr(calibrate, "encode_reference", lambda model, texts, batch: next(answers))
    return cpu


def test_the_gate_passes_a_device_that_reproduces_the_cpu_sample(tmp_path: Path, monkeypatch) -> None:
    cpu = unit_rows(3, seed=1)
    prepare_gate(tmp_path, monkeypatch, [cpu.copy(), cpu.copy()])

    assert gate_gpu("e5") is True
    record = json.loads((tmp_path / "e5-math.json").read_text(encoding="utf-8"))
    assert record["passed"] and record["below_tau"] == 0 and record["identical_twice"]


def test_the_gate_fails_a_row_below_tau(tmp_path: Path, monkeypatch) -> None:
    cpu = unit_rows(3, seed=1)
    moved = cpu.copy()
    moved[1] = unit_rows(1, seed=7)[0]
    prepare_gate(tmp_path, monkeypatch, [moved, moved.copy()])

    assert gate_gpu("e5") is False
    record = json.loads((tmp_path / "e5-math.json").read_text(encoding="utf-8"))
    assert record["below_tau"] == 1 and record["below_tau_rows"] == [1]


def test_the_gate_fails_a_device_that_differs_from_itself(tmp_path: Path, monkeypatch) -> None:
    cpu = unit_rows(3, seed=1)
    nudged = cpu.copy()
    nudged[2, 0] = np.nextafter(nudged[2, 0], np.float32(1))
    prepare_gate(tmp_path, monkeypatch, [cpu.copy(), nudged])

    assert gate_gpu("e5") is False
    record = json.loads((tmp_path / "e5-math.json").read_text(encoding="utf-8"))
    assert record["below_tau"] == 0 and not record["identical_twice"]


def test_the_gate_refuses_a_sample_whose_texts_do_not_match_their_hash(tmp_path: Path, monkeypatch) -> None:
    cpu = unit_rows(3, seed=1)
    prepare_gate(tmp_path, monkeypatch, [cpu, cpu], recorded_sha="0" * 64)

    with pytest.raises(ValueError, match="do not match"):
        gate_gpu("e5")


def prepare_labse_gate(tmp_path: Path, monkeypatch, gpu_scores: dict[str, float], floor: np.ndarray) -> np.ndarray:
    unique = [f"string {i}" for i in range(4)]
    erf, cpu_floor = unit_rows(4, seed=2), unit_rows(4, seed=3)
    ref = tmp_path / "reference"
    ref.mkdir()
    np.savez(ref / "arrays.npz", erf=erf, floor=cpu_floor)
    (ref / "strings.json").write_text(json.dumps({"unique": unique}), encoding="utf-8")
    (ref / "reproduce.json").write_text(json.dumps({"R": MODELS["labse"].published}), encoding="utf-8")
    monkeypatch.setattr(calibrate, "GATE_DIR", tmp_path / "gate")
    monkeypatch.setattr(calibrate, "_reference_dir", lambda model: ref)
    monkeypatch.setattr(calibrate, "fetch_snapshot", lambda name, revision: tmp_path)
    monkeypatch.setattr(calibrate, "load_reference_model", lambda snapshot, device: object())
    run = SimpleNamespace(calls=[], scores=gpu_scores)
    monkeypatch.setattr(calibrate, "run_mteb_reference", lambda name, revision, tasks, out, device: run)
    monkeypatch.setattr(calibrate, "_task_strings", lambda calls: ({}, unique))
    monkeypatch.setattr(calibrate, "_first_vectors", lambda calls, keyed, texts: erf.copy())
    monkeypatch.setattr(
        calibrate, "encode_reference", lambda model, texts, batch: floor.copy() if batch == 1 else erf[: len(texts)]
    )
    return cpu_floor


def test_the_labse_gate_passes_when_every_check_holds(tmp_path: Path, monkeypatch) -> None:
    prepare_labse_gate(tmp_path, monkeypatch, dict(MODELS["labse"].published), unit_rows(4, seed=3))

    assert gate_gpu("labse") is True
    record = json.loads((tmp_path / "gate" / "labse-math.json").read_text(encoding="utf-8"))
    assert record["gpu_minus_cpu"] == {"SciFact": 0.0, "STS12": 0.0} and record["below_tau_floor_rows"] == []


def test_the_labse_gate_fails_a_floor_row_below_tau(tmp_path: Path, monkeypatch) -> None:
    moved = unit_rows(4, seed=3)
    moved[2] = unit_rows(1, seed=9)[0]
    prepare_labse_gate(tmp_path, monkeypatch, dict(MODELS["labse"].published), moved)

    assert gate_gpu("labse") is False
    record = json.loads((tmp_path / "gate" / "labse-math.json").read_text(encoding="utf-8"))
    assert record["below_tau"] == 0 and record["below_tau_floor_rows"] == [2]


def test_the_labse_gate_fails_a_score_away_from_the_published_one(tmp_path: Path, monkeypatch) -> None:
    scores = dict(MODELS["labse"].published)
    scores["STS12"] += 0.0021
    prepare_labse_gate(tmp_path, monkeypatch, scores, unit_rows(4, seed=3))

    assert gate_gpu("labse") is False
    record = json.loads((tmp_path / "gate" / "labse-math.json").read_text(encoding="utf-8"))
    assert record["below_tau_floor"] == 0 and record["published_gap"]["STS12"] > calibrate.REPRODUCTION_TOLERANCE


def test_the_memory_probe_records_running_out_of_memory(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(calibrate, "MACHINE", Machine("cuda", (0,), "24g", "math"))
    monkeypatch.setattr(calibrate, "GATE_DIR", tmp_path)
    monkeypatch.setattr(calibrate, "fetch_snapshot", lambda name, revision: tmp_path)
    tokenizer = SimpleNamespace(tokenizer=lambda text: {"input_ids": text.split()})
    monkeypatch.setattr(calibrate, "load_reference_model", lambda snapshot, device: [tokenizer])
    corpus = {"title": ["", "b"], "text": ["one two three", "four"]}
    task = SimpleNamespace(load_data=lambda: None, dataset={"default": {"test": {"corpus": corpus}}})
    monkeypatch.setattr(calibrate.mteb, "get_task", lambda name: task)

    def out_of_memory(model, texts, batch):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(calibrate, "encode_reference", out_of_memory)
    for name in ("reset_peak_memory_stats", "synchronize"):
        monkeypatch.setattr(torch.cuda, name, lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 23 * 2**30)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 23.5 * 2**30)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (0.5 * 2**30, 24 * 2**30))
    monkeypatch.setattr(calibrate, "machine_record", lambda: {"device": "cuda"})

    calibrate.memory_probe("qwen3")

    record = json.loads((tmp_path / "qwen3-memory-math.json").read_text(encoding="utf-8"))
    assert record["oom"] is True and record["tokens_max"] == 3 and record["peak_reserved_gib"] == 23.5
    assert record["device_used_gib"] == 23.5
    with pytest.raises(FileExistsError):
        calibrate.memory_probe("qwen3")


def write_gate(directory: Path, name: str, passed: bool) -> None:
    (directory / f"{name}.json").write_text(json.dumps({"passed": passed}), encoding="utf-8")


def test_a_cuda_stage_runs_only_behind_passed_gates(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(calibrate, "GATE_DIR", tmp_path)
    monkeypatch.setattr(calibrate, "RESULTS", tmp_path)
    monkeypatch.setattr(calibrate, "MACHINE", Machine("cuda", (0,), "24g", "math"))

    def started(model: str) -> None:
        raise AssertionError(f"stage b started {model} past its gate")

    for name in ("reproduce", "run_case", "budget_check"):
        monkeypatch.setattr(calibrate, name, started)

    with pytest.raises(SystemExit, match="No gate file at .*labse-math.json"):
        run_stage("b")
    write_gate(tmp_path, "labse-math", passed=False)
    with pytest.raises(SystemExit, match="did not pass .*labse-math.json"):
        run_stage("b")
    write_gate(tmp_path, "labse-math", passed=True)
    write_gate(tmp_path, "qwen3-efficient", passed=True)
    with pytest.raises(SystemExit, match="No gate file at .*qwen3-math.json"):
        run_stage("b")
    write_gate(tmp_path, "qwen3-math", passed=False)
    with pytest.raises(SystemExit, match="did not pass .*qwen3-math.json"):
        run_stage("b")


def test_an_efficient_stage_runs_behind_the_math_labse_gate_and_its_own(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(calibrate, "GATE_DIR", tmp_path)
    monkeypatch.setattr(calibrate, "RESULTS", tmp_path)
    monkeypatch.setattr(calibrate, "MACHINE", Machine("cuda", (0,), "24g", "efficient"))
    monkeypatch.setattr(calibrate, "_reference_dir", lambda model: tmp_path / "reference" / model)

    def started(model: str) -> None:
        raise RuntimeError(f"stage b started {model}")

    for name in ("reproduce", "budget_check"):
        monkeypatch.setattr(calibrate, name, started)
    write_gate(tmp_path, "labse-math", passed=True)
    write_gate(tmp_path, "qwen3-efficient", passed=True)

    with pytest.raises(RuntimeError, match="stage b started qwen3"):
        run_stage("b")


def test_the_gate_file_names_its_attention_backend(tmp_path: Path, monkeypatch) -> None:
    cpu = unit_rows(3, seed=1)
    prepare_gate(tmp_path, monkeypatch, [cpu.copy(), cpu.copy()])
    monkeypatch.setattr(calibrate, "MACHINE", Machine("cpu", (0,), "8g", "efficient"))

    assert gate_gpu("e5") is True
    assert sorted(path.name for path in tmp_path.glob("e5-*.json")) == ["e5-efficient.json"]


def prepare_budget(tmp_path: Path, monkeypatch, killed: set[tuple[str, int]], broken: str = "") -> list:
    monkeypatch.setattr(calibrate, "RESULTS", tmp_path)
    monkeypatch.setattr(calibrate, "_image_digests", lambda: {"1.9.4": "d", "1.10.1": "d", "1.7.4": "d"})
    monkeypatch.setattr(calibrate, "machine_record", lambda: {"device": "cpu"})
    monkeypatch.setattr(calibrate, "embed", lambda server, texts, batch: None)
    started = []

    @contextmanager
    def server(image, digest, model_id, revision, port, log, *, mount, cpus, memory, max_batch_tokens):
        tag = image.rsplit("cpu-", 1)[1]
        started.append((tag, max_batch_tokens))
        if (tag, max_batch_tokens) in killed:
            raise ContainerOutOfMemory("Container x was killed for memory before it was healthy:\nlogs")
        if tag == broken:
            raise RuntimeError("Container x stopped before it was healthy:\nlogs")
        yield object()

    monkeypatch.setattr(calibrate, "tei_server", server)
    return started


def read_budget(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "calibration" / "qwen3-budget.json").read_text(encoding="utf-8"))


def test_the_budget_check_keeps_8192_when_every_image_starts(tmp_path: Path, monkeypatch) -> None:
    started = prepare_budget(tmp_path, monkeypatch, killed=set())

    calibrate.budget_check("qwen3")

    assert started == [("1.9.4", 8192), ("1.10.1", 8192), ("1.7.4", 8192)]
    assert read_budget(tmp_path)["chosen"] == 8192


def test_one_image_failing_at_8192_moves_every_image_to_4096(tmp_path: Path, monkeypatch) -> None:
    started = prepare_budget(tmp_path, monkeypatch, killed={("1.10.1", 8192)})

    calibrate.budget_check("qwen3")

    assert started == [("1.9.4", 8192), ("1.10.1", 8192), ("1.9.4", 4096), ("1.10.1", 4096), ("1.7.4", 4096)]
    record = read_budget(tmp_path)
    assert record["chosen"] == 4096
    assert {
        "case": "q3-1101",
        "budget": 8192,
        "started": False,
        "error": "Container x was killed for memory before it was healthy:",
    } in record["attempts"]
    with pytest.raises(FileExistsError):
        calibrate.budget_check("qwen3")


def test_no_budget_that_starts_every_image_stops_the_cases(tmp_path: Path, monkeypatch) -> None:
    prepare_budget(tmp_path, monkeypatch, killed={("1.9.4", 8192), ("1.9.4", 4096)})

    with pytest.raises(SystemExit, match="no candidate budget"):
        calibrate.budget_check("qwen3")
    assert read_budget(tmp_path)["chosen"] is None
    with pytest.raises(SystemExit, match="no candidate budget started every image"):
        calibrate._case_budget(CASES["q3-194"])


def test_a_failure_other_than_memory_is_not_taken_for_a_budget_miss(tmp_path: Path, monkeypatch) -> None:
    prepare_budget(tmp_path, monkeypatch, killed=set(), broken="1.10.1")

    with pytest.raises(RuntimeError, match="stopped before it was healthy"):
        calibrate.budget_check("qwen3")
    assert not (tmp_path / "calibration" / "qwen3-budget.json").exists()


def test_only_budgeted_cases_need_a_budget(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(calibrate, "RESULTS", tmp_path)

    assert calibrate._case_budget(CASES["e5-1101"]) is None
    with pytest.raises(SystemExit, match="q3-1101 needs a token budget"):
        calibrate.run_case("q3-1101")
    assert not (tmp_path / "calibration" / "q3-1101").exists()


def test_run_case_starts_tei_at_the_chosen_budget(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(calibrate, "RESULTS", tmp_path)
    (tmp_path / "calibration").mkdir()
    (tmp_path / "calibration" / "qwen3-budget.json").write_text(json.dumps({"chosen": 4096}), encoding="utf-8")
    ref = tmp_path / "reference" / "qwen3"
    ref.mkdir(parents=True)
    np.savez(ref / "arrays.npz", erf=unit_rows(2, seed=1), probe_erf=unit_rows(1, seed=2))
    (ref / "strings.json").write_text(json.dumps({"keyed": [], "unique": ["a", "b"]}), encoding="utf-8")
    (ref / "held_out.json").write_text(json.dumps({"prompt": "", "texts": ["q"]}), encoding="utf-8")
    (ref / "reproduce.json").write_text(json.dumps({"floor": {"d_ref": 0}}), encoding="utf-8")
    monkeypatch.setattr(calibrate, "_image_digests", lambda: {"1.10.1": "d"})
    monkeypatch.setattr(calibrate, "fetch_snapshot", lambda name, revision: tmp_path)
    model = [SimpleNamespace(tokenizer=None)]
    monkeypatch.setattr(calibrate, "load_reference_model", lambda snapshot, hidden_act, device: model)
    seen = {}

    def server(*args, **kwargs):
        seen.update(kwargs)
        raise RuntimeError("stopped once tei_server was called")

    monkeypatch.setattr(calibrate, "tei_server", server)

    with pytest.raises(RuntimeError, match="stopped once tei_server was called"):
        calibrate.run_case("q3-1101")
    assert seen["max_batch_tokens"] == 4096


@pytest.mark.parametrize(
    ("label", "mechanism", "reason"),
    [
        ("deterministic", "tok", None),
        ("nondeterministic", "pad", "nondeterministic output"),
        ("batch-dependent", "tok", "batch-dependent output nobody predicted"),
        ("batch-dependent", "dense", "batch-dependent output nobody predicted"),
        ("batch-dependent", "pad", None),
        ("batch-dependent", "mask-883", None),
    ],
)
def test_only_predicted_batch_dependence_keeps_a_case(label: str, mechanism: str, reason: str | None) -> None:
    found = determinism_exclusion(label, mechanism)

    assert found is None if reason is None else found.startswith(reason)


def test_the_determinism_passes_are_saved_before_anything_later_can_fail(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(calibrate, "RESULTS", tmp_path)
    ref = tmp_path / "reference" / "e5"
    ref.mkdir(parents=True)
    np.savez(ref / "arrays.npz", erf=unit_rows(2, seed=1), probe_erf=unit_rows(1, seed=2))
    (ref / "strings.json").write_text(json.dumps({"keyed": [], "unique": ["a", "b"]}), encoding="utf-8")
    texts = [f"text {i}" for i in range(calibrate.DET_PROBE)]
    (ref / "held_out.json").write_text(json.dumps({"prompt": "", "texts": texts}), encoding="utf-8")
    (ref / "reproduce.json").write_text(json.dumps({"floor": {"d_ref": 0}}), encoding="utf-8")
    monkeypatch.setattr(calibrate, "_image_digests", lambda: {"1.10.1": "d"})
    monkeypatch.setattr(calibrate, "fetch_snapshot", lambda name, revision: tmp_path)
    model = [SimpleNamespace(tokenizer=None)]
    monkeypatch.setattr(calibrate, "load_reference_model", lambda snapshot, hidden_act, device: model)

    @contextmanager
    def server(*args, **kwargs):
        yield SimpleNamespace(help_text="", openapi={}, info={}, backend="ort", version="1.10.1")

    batches = []

    def embed(server, texts, batch):
        batches.append(batch)
        return np.stack([unit_rows(1, seed=int(t.split()[-1]) if t.startswith("text") else 0)[0] for t in texts])

    def stop(*args):
        raise RuntimeError("stopped after the determinism probe")

    monkeypatch.setattr(calibrate, "tei_server", server)
    monkeypatch.setattr(calibrate, "embed", embed)
    monkeypatch.setattr(calibrate, "tokenize", stop)

    with pytest.raises(RuntimeError, match="stopped after the determinism probe"):
        calibrate.run_case("e5-1101")
    saved = np.load(tmp_path / "calibration" / "e5-1101" / "determinism.npz")
    assert sorted(saved.files) == ["alone_first", "alone_second", "batched_first", "batched_second"]
    assert saved["alone_first"].shape[0] == calibrate.DET_PROBE
    assert batches[-4:] == [1, 1, CASES["e5-1101"].request_batch, CASES["e5-1101"].request_batch]


def test_a_stage_runs_the_budget_check_before_its_first_budgeted_model(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(calibrate, "RESULTS", tmp_path)
    calls = []
    monkeypatch.setattr(calibrate, "budget_check", lambda model: calls.append(("check", model)))

    def reproduce(model: str) -> None:
        calls.append(("reproduce", model))
        raise RuntimeError("stopped at the reference")

    monkeypatch.setattr(calibrate, "reproduce", reproduce)
    for stage in ("b", "c"):
        with pytest.raises(RuntimeError, match="stopped at the reference"):
            run_stage(stage)

    assert calls == [("check", "qwen3"), ("reproduce", "qwen3"), ("reproduce", "e5")]

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from embedparity.v1.study import c3_verdict, claim_q, collect_runs, family_report, load_pins, results_table, rule_q

DIGEST = "@sha256:" + "a" * 64


def pins(cells: list[list[str]], m: int | None = None) -> dict:
    return {
        "results_commit": "f55b8c08",
        "models": [
            {"key": "a", "name": "org/a", "revision": "1" * 40, "rank": 1},
            {"key": "b", "name": "org/b", "revision": "2" * 40, "rank": 2},
        ],
        "engines": {"tei": {"images": {"serve": "tei:1" + DIGEST}}, "vllm": {"images": {"serve": "vllm:1" + DIGEST}}},
        "unserved": {"b/vllm": "no model file"},
        "cells": cells,
        "m": len(cells) if m is None else m,
    }


def ok_run(key: str, engine: str, p: float, q: bool) -> dict:
    return {
        "model": key,
        "engine": engine,
        "status": "ok",
        "path": f"phase3/{key}/{engine}/run.json",
        "n": 10,
        "d_case": 3,
        "d_ref": 0,
        "l1": True,
        "l2_p": p,
        "l2_mean_delta": -0.01,
        "l2_interval": [-0.02, -0.001],
        "s_drop": 0.0,
        "s": False,
        "p_det": {"label": "deterministic"},
        "q": {"flag": q},
        "reproduction": {"published": {"SciFact": {"published": 0.7, "gap": 0.0004}}, "diagnosis": None},
    }


def test_load_pins_refuses_a_broken_file(tmp_path: Path) -> None:
    path = tmp_path / "pins.json"
    good = pins([["a", "tei"], ["a", "vllm"]])
    path.write_text(json.dumps(good))
    assert load_pins(path)["m"] == 2
    for broken, reason in (
        ({**good, "m": 3}, "m 3 for 2 cells"),
        ({**good, "cells": [["a", "tei"], ["a", "tei"]]}, "duplicate"),
        ({**good, "cells": [["a", "grpc"], ["a", "tei"]]}, "cell"),
        ({**good, "engines": {"tei": {"images": {"serve": "tei:1"}}}}, "tei serve"),
    ):
        path.write_text(json.dumps(broken))
        with pytest.raises(ValueError, match=reason):
            load_pins(path)


def test_family_keeps_m_and_counts_missing_cells_at_p_one() -> None:
    planned = pins([["a", "tei"], ["a", "vllm"], ["b", "tei"], ["b", "vllm"]])
    runs = {
        ("a", "tei"): ok_run("a", "tei", 0.001, True),
        ("a", "vllm"): ok_run("a", "vllm", 0.03, False),
        ("b", "tei"): {"model": "b", "engine": "tei", "status": "failed", "error": "InputsRejected", "path": "x"},
    }
    report = family_report(planned, runs)
    cells = report["cells"]
    assert report["m"] == 4
    assert cells["a/tei"]["l2_p_adjusted"] == pytest.approx(0.004)
    assert cells["a/vllm"]["l2_p_adjusted"] == pytest.approx(0.09)
    assert cells["b/tei"]["l2_p_adjusted"] == 1.0 and cells["b/tei"]["status"] == "failed"
    assert cells["b/vllm"]["status"] == "not run" and cells["b/vllm"]["l2_p_adjusted"] == 1.0
    assert [c for c, v in cells.items() if v["l2"]] == ["a/tei"]
    with pytest.raises(ValueError, match="outside the planned family"):
        family_report(planned, {**runs, ("c", "tei"): ok_run("c", "tei", 0.5, False)})


def test_c3_needs_three_models() -> None:
    def flags(models: int) -> dict:
        return {(f"m{i}", engine): engine == "tei" for i in range(models) for engine in ("tei", "vllm")}

    assert c3_verdict(flags(2))["holds"] is False
    assert c3_verdict(flags(3)) == {"models": ["m0", "m1", "m2"], "count": 3, "needed": 3, "holds": True}
    assert c3_verdict(flags(4))["count"] == 4


def test_claim_q_is_dropped_by_one_miss() -> None:
    l2 = {"a/tei": True, "b/tei": True, "c/tei": False}
    assert claim_q(l2, {"a/tei": True, "b/tei": True, "c/tei": True}) == {
        "misses": [],
        "q_only": ["c/tei"],
        "holds": True,
    }
    assert claim_q(l2, {"a/tei": True, "b/tei": False, "c/tei": None}) == {
        "misses": ["b/tei"],
        "q_only": [],
        "holds": False,
    }


def test_rule_q_flags_only_above_the_floor() -> None:
    assert rule_q(3, 2) is True
    assert rule_q(2, 2) is False
    assert rule_q(1, 2) is False


def test_collect_runs_refuses_a_cell_twice(tmp_path: Path) -> None:
    for box in ("box1", "box2"):
        folder = tmp_path / box / "a" / "tei"
        folder.mkdir(parents=True)
        (folder / "run.json").write_text(json.dumps(ok_run("a", "tei", 0.5, False)))
    assert set(collect_runs([tmp_path / "box1"])) == {("a", "tei")}
    with pytest.raises(ValueError, match="appears twice"):
        collect_runs([tmp_path / "box1", tmp_path / "box2"])


GOLDEN = "\n".join(
    [
        "# Phase 3: SciFact nDCG@10, served against MTEB's reference",
        "",
        "Pins `results/pins/phase3.json` sha256 `abc`; m = 3; MTEB results commit `f55b8c08`.",
        "C3: 1 models with an L2-flagged cell, 3 needed, killed. Claim Q: holds, misses [].",
        "",
        (
            "Images: tei `tei:1@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
            "`; vllm `vllm:1@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa`"
        ),
        "",
        "| rank | model | revision | tei | vllm |",
        "|---|---|---|---|---|",
        (
            "| 1 | org/a | `11111111` | Δ -0.0100 [-0.0200, -0.0010], p_adj 0.003, D 3/10, L2=yes S=no "
            "Q=yes, repro gap 0.0004, [run](phase3/a/tei/run.json) | Δ -0.0100 [-0.0200, -0.0010], p_ad"
            "j 1, D 3/10, L2=no S=no Q=no, repro gap 0.0004, [run](phase3/a/vllm/run.json) |"
        ),
        "| 2 | org/b | `22222222` | failed: EngineStartError | no model file |",
        "",
    ]
)


def test_results_table_matches_the_golden_file() -> None:
    planned = pins([["a", "tei"], ["a", "vllm"], ["b", "tei"]])
    runs = {
        ("a", "tei"): ok_run("a", "tei", 0.001, True),
        ("a", "vllm"): ok_run("a", "vllm", 0.6, False),
        ("b", "tei"): {"model": "b", "engine": "tei", "status": "failed", "error": "EngineStartError", "path": "x"},
    }
    assert results_table(planned, family_report(planned, runs), "abc") == GOLDEN


@pytest.mark.parametrize(("width", "passed"), [(768, True), (384, False)])
def test_gate_e_expects_the_gate_model_width(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, width: int, passed: bool
) -> None:
    import contextlib

    import numpy as np

    import embedparity.v1.study as study

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_text(json.dumps({"hidden_size": 768}))
    planned = {
        **pins([["b", "tei"]]),
        "models": [
            {"key": "b", "name": "org/b", "revision": "2" * 40, "rank": 1, "token_limit": 512, "published": {}}
        ],
    }

    @contextlib.contextmanager
    def fake_serve(*args, **kwargs):
        yield SimpleNamespace(base_url="u", served_model="m", settings={})

    monkeypatch.setattr(study, "PHASE3", tmp_path / "phase3")
    monkeypatch.setattr(study, "load_pins", lambda: planned)
    monkeypatch.setattr(study, "fetch_snapshot", lambda name, revision: snapshot)
    monkeypatch.setattr(study, "download_held_out", lambda: ["text"] * 40)
    monkeypatch.setattr(study, "serve", fake_serve)
    monkeypatch.setattr(study, "embed", lambda *args, **kwargs: np.ones((32, width), dtype=np.float32))
    if passed:
        study.gate_e("tei", "b")
    else:
        with pytest.raises(SystemExit, match="expected"):
            study.gate_e("tei", "b")
    report = json.loads((tmp_path / "phase3" / "gate-e" / "tei" / "gate.json").read_text())
    assert report["passed"] is passed and report["width"] == 768 and report["model"] == "org/b"

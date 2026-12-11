from __future__ import annotations

import hashlib
import importlib.util
import io
import os
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("session_run", Path(__file__).parents[1] / "session" / "run.py")
run = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run)


@pytest.mark.parametrize(
    ("gates", "expected"),
    [
        ((False, True, True), {"qwen3": "cpu", "e5": "cpu"}),
        ((True, True, True), {"qwen3": "cuda", "e5": "cuda"}),
        ((True, False, True), {"qwen3": "cpu", "e5": "cuda"}),
        ((True, True, False), {"qwen3": "cuda", "e5": "cpu"}),
    ],
)
def test_the_plan_uses_cuda_only_behind_a_passed_labse_gate_and_its_own(gates, expected) -> None:
    assert run.plan(*gates) == expected


def test_the_probe_sends_qwen3_to_the_efficient_backend_above_22_gib_or_on_oom() -> None:
    assert run.attention_for({"oom": False, "peak_reserved_gib": 22.0}) == "math"
    assert run.attention_for({"oom": False, "peak_reserved_gib": 22.01}) == "efficient"
    assert run.attention_for({"oom": True, "peak_reserved_gib": 3.0}) == "efficient"


def test_the_projection_scales_the_stage_by_its_cases_at_the_given_rate() -> None:
    assert run.project(3600, 1800, 1, 3, 0.39) == pytest.approx((3600 + 5400) / 3600 * 0.39)
    assert run.project(3600, 1800, 1, 3, 0.78) == pytest.approx(2 * run.project(3600, 1800, 1, 3, 0.39))
    assert run.project(3600, 3600, 1, 12, 0.39) == pytest.approx(13 * 0.39)


def test_the_lock_parser_reads_every_pin_of_the_gpu_lock() -> None:
    pins = run.lock_pins((Path(__file__).parents[1] / "requirements-gpu.txt").read_text(encoding="utf-8"))

    assert len(pins) == 82
    assert pins["torch"] == "2.14.1+cu130" and pins["mteb"] == "2.28.2" and pins["numpy"] == "2.4.6"


def test_the_box_memory_limit_must_fit_three_quarters_of_its_ram() -> None:
    assert run.ram_fits("36g", 52 * 2**30)
    assert not run.ram_fits("36g", 40 * 2**30)


def test_copy_stream_sends_every_byte_to_every_target() -> None:
    read, write = os.pipe()
    os.write(write, b"step 1\r12/40, 3.0/s\r40/40, 3.1/s\nstep 2\n")
    os.close(write)
    first, second = io.BytesIO(), io.BytesIO()

    run.copy_stream(read, [first, second])

    assert first.getvalue() == second.getvalue() == b"step 1\r12/40, 3.0/s\r40/40, 3.1/s\nstep 2\n"


def test_the_manifest_lists_results_relative_to_their_folder_and_skips_itself(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(run, "RESULTS", tmp_path)
    (tmp_path / "session").mkdir()
    (tmp_path / "session" / "s0.json").write_text("{}", encoding="utf-8")
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")

    run.manifest(tmp_path / "SHA256SUMS")

    lines = (tmp_path / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    assert [line.split("  ")[1] for line in lines] == ["a.txt", "session/s0.json"]
    assert lines[0].split("  ")[0] == hashlib.sha256(b"a").hexdigest()

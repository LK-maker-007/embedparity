from __future__ import annotations

import importlib.util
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


def test_the_projection_scales_the_stage_by_its_cases() -> None:
    assert run.project(3600, 1800, 1, 3) == pytest.approx((3600 + 5400) / 3600 * 0.39)
    assert run.project(3600, 1800, 1, 3) < run.CAP
    assert run.project(3600, 3600, 1, 12) > run.CAP


def test_the_lock_parser_reads_every_pin_of_the_gpu_lock() -> None:
    pins = run.lock_pins((Path(__file__).parents[1] / "requirements-gpu.txt").read_text(encoding="utf-8"))

    assert len(pins) == 82
    assert pins["torch"] == "2.14.1+cu130" and pins["mteb"] == "2.28.2" and pins["numpy"] == "2.4.6"


def test_the_box_memory_limit_must_fit_three_quarters_of_its_ram() -> None:
    assert run.ram_fits("36g", 52 * 2**30)
    assert not run.ram_fits("36g", 40 * 2**30)

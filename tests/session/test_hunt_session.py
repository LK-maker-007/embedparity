from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import session.hunt as hunt
from session.run import Session

ROOT = Path(__file__).parents[2]


def job(command: str, key: str, engine: str, where: str, minutes: float = 10) -> hunt.Job:
    return hunt.Job(command, key, engine, where, minutes)


def test_jobs_run_in_their_root_and_lane_stop_at_the_cap_and_report_failures(monkeypatch, tmp_path: Path) -> None:
    session, ran, codes = Session(0.0, 1.0, 3.0), [], iter([0, 1])
    spent = iter([0.0, 0.0, 1.0, 1.0, 1.0, 2.5, 2.5, 2.5])
    monkeypatch.setattr(session, "spent", lambda: next(spent))

    def step(session_, name, args, env, module, cwd, cleanup):
        ran.append((name, args, env["EMBEDPARITY_LANE"], env[hunt.ON_BOX], cwd, cleanup, module))
        return next(codes)

    monkeypatch.setattr(hunt, "run_step", step)
    jobs = [job("measure", "m", "llamacpp", "box"), job("harm", "n", "tei", "laptop"), job("auto", "o", "tei", "box")]
    outcomes = {}
    hunt.run_lane(session, "cpu", jobs, tmp_path, outcomes)
    assert ran[0] == (
        "gpu-measure-m-llamacpp-box",
        ["measure", "m", "llamacpp", "box", "--device", "cuda"],
        "cpu",
        "1",
        tmp_path / ".",
        "embedparity-cpu-",
        "embedparity.hunt",
    )
    assert ran[1][1][-1] == "cpu" and ran[1][4] == tmp_path / "results/roots/laptop" and len(ran) == 2
    assert outcomes["gpu-measure-m-llamacpp-box"] == "done" and outcomes["cpu-harm-n-tei-laptop"] == "exit 1"
    assert outcomes["gpu-auto-o-tei-box"].startswith("not started")


def test_boxes_share_the_plan_with_no_model_in_both_lanes_of_a_box_and_stage_one_first() -> None:
    jobs = hunt.load_plan(ROOT / "session" / "plan.json")
    for boxes in (1, 2, 3, 4, 6, 8):
        split = hunt.assign(jobs, boxes)
        placed = [j for box in split for lane in box.values() for j in lane]
        assert sorted(map(repr, placed)) == sorted(map(repr, jobs))
        for box in split:
            for lane, mine in box.items():
                assert all(j.lane == lane for j in mine)
                commands = [j.command for j in mine]
                assert commands == sorted(commands, key=lambda command: command != "measure")
            if boxes >= 3:
                # Below three boxes a model's CPU jobs fill every box; the lanes' per-model files keep them apart
                assert not {j.key for j in box["gpu"]} & {j.key for j in box["cpu"]}
            units = {}
            for lane in box.values():
                for j in lane:
                    units.setdefault((j.where, j.key, j.engine), []).append(j.command)
            assert all(commands.index("measure") < commands.index("auto") for commands in units.values()
                       if {"measure", "auto"} <= set(commands))  # fmt: skip
    assert hunt.assign(jobs, 8) == hunt.assign(jobs, 8)


def test_a_box_pulls_each_place_s_images_and_the_plan_names_only_pins() -> None:
    pins = hunt.hunt_pins()
    mine = {"gpu": [job("measure", "m", "vllm", "box"), job("auto", "m", "vllm", "box")], "cpu": []}
    mine["cpu"] = [job("auto", "n", "llamacpp", "box-cpu"), job("harm", "o", "tei", "laptop")]
    assert hunt.images(mine) == ["box:vllm", "box-cpu:llamacpp", "laptop:tei"]
    hunt.check_plan(hunt.load_plan(ROOT / "session" / "plan.json"), pins)
    for bad in (job("auto", "nobody", "tei", "box"), job("serve", "minilm-l6", "tei", "box")):
        with pytest.raises(SystemExit, match="not pinned"):
            hunt.check_plan([bad], pins)


def test_each_root_gets_the_session_pins_and_field_counts_and_the_laptop_root_must_be_there(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "results/pins").mkdir(parents=True)
    (tmp_path / "results/pins/hunt.json").write_text('{"models": []}')
    mine = {"gpu": [job("auto", "m", "tei", "box")], "cpu": [job("auto", "n", "tei", "box-cpu")]}
    with pytest.raises(SystemExit, match="no fields file"):
        hunt.prepare_roots(mine, tmp_path)
    (tmp_path / "results/hunt/cover").mkdir(parents=True)
    (tmp_path / "results/hunt/cover/fields-2026-12-20.json").write_text('{"fields": {"hidden_act": [["gelu", 3]]}}')
    hunt.prepare_roots(mine, tmp_path)
    cpu = tmp_path / "results/roots/cpu"
    assert (cpu / "results/pins/hunt.json").read_text() == '{"models": []}'
    assert (cpu / "results/hunt/cover/fields-2026-12-20.json").exists()
    mine["cpu"].append(job("harm", "o", "tei", "laptop"))
    with pytest.raises(SystemExit, match="roots archive"):
        hunt.prepare_roots(mine, tmp_path)
    (tmp_path / "results/roots/laptop/results/hunt").mkdir(parents=True)
    (tmp_path / "results/roots/laptop/results/hunt/ledger.jsonl").write_text("")
    hunt.prepare_roots(mine, tmp_path)
    assert (tmp_path / "results/roots/laptop/results/pins/hunt.json").exists()


@pytest.mark.parametrize("layout", ["engines", "where"])
def test_images_of_several_engines_are_read_from_either_pin_file(layout: str, tmp_path: Path) -> None:
    images = {name: {"images": {"serve": f"{name}@sha256:1"}} for name in ("sglang", "vllm", "tei")}
    pins = {"engines": images} if layout == "engines" else {"where": {"box": images}}
    (tmp_path / "pins.json").write_text(json.dumps(pins))
    docker = tmp_path / "docker"
    docker.write_text(
        '#!/bin/bash\necho "$@" >> "$(dirname "$0")/calls"\n[ "$1" = pull ] || echo "[\\"${@: -1}\\"]"\n'
    )
    docker.chmod(0o755)
    command = ["bash", str(ROOT / "session" / "engine_images.sh"), str(tmp_path / "pins.json"), "sglang,vllm"]
    done = subprocess.run(command, capture_output=True, text=True, env={"PATH": f"{tmp_path}:/usr/bin:/bin"})
    assert done.returncode == 0, done.stdout + done.stderr
    pulled = [line for line in (tmp_path / "calls").read_text().splitlines() if line.startswith("pull")]
    assert pulled == ["pull sglang@sha256:1", "pull vllm@sha256:1"]


def walk(monkeypatch, tmp_path: Path, codes: dict[str, int]) -> tuple[list[tuple[str, str, float]], list[str]]:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "results/pins").mkdir(parents=True)
    (tmp_path / "results/pins/hunt.json").write_text((ROOT / "results/pins/hunt.json").read_text())
    (tmp_path / "results/hunt/cover").mkdir(parents=True)
    (tmp_path / "results/hunt/cover/fields-2026-12-20.json").write_text('{"fields": {"hidden_act": [["gelu", 3]]}}')
    (tmp_path / "results/gpu-gate").mkdir(parents=True)
    (tmp_path / "results/gpu-gate/labse-math.json").write_text('{"passed": true}')
    plan = {
        "jobs": [
            {"command": "measure", "key": "minilm-l6", "engine": "tei", "where": "box", "minutes": 8},
            {"command": "auto", "key": "minilm-l6", "engine": "tei", "where": "box", "minutes": 50},
            {"command": "auto", "key": "granite-r2", "engine": "tei", "where": "box-cpu", "minutes": 150},
        ]
    }
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    events, order, lock = [], [], threading.Lock()

    def step(session, name, args, env, module="", cwd=None, cleanup=""):
        with lock:
            events.append((name, "start", time.time()))
        time.sleep(0.3)
        with lock:
            events.append((name, "end", time.time()))
        return codes.get(name, 0)

    def s0(engine, pins):
        order.append(f"s0 {engine}")
        (tmp_path / "results/session").mkdir(parents=True, exist_ok=True)
        (tmp_path / "results/session/s0.json").write_text(json.dumps({"engine": engine}))

    monkeypatch.setattr(hunt, "run_step", step)
    monkeypatch.setattr(hunt, "s0", s0)
    monkeypatch.setattr(hunt, "manifest", lambda out: order.append(f"manifest {out.name}"))
    monkeypatch.setattr(hunt, "heartbeat", lambda session: None)
    args = ["hunt.py", "--plan", "plan.json", "--boxes", "1", "--box", "0", "--started", "0", "--rate", "0.65"]
    monkeypatch.setattr(sys, "argv", [*args, "--cap", "1000000"])
    hunt.main()
    return events, order


def test_a_box_runs_both_lanes_at_once_and_writes_the_final_manifest_after_both(monkeypatch, tmp_path: Path) -> None:
    events, order = walk(monkeypatch, tmp_path, {})
    starts = {name: t for name, what, t in events if what == "start"}
    ends = {name: t for name, what, t in events if what == "end"}
    assert starts["cpu-auto-granite-r2-tei-box-cpu"] < ends["gpu-measure-minilm-l6-tei-box"]
    assert order[-1] == "manifest SHA256SUMS" and order.count("manifest SHA256SUMS") == 1
    assert (tmp_path / "results/roots/cpu/results/pins/hunt.json").exists()
    outcomes = json.loads((tmp_path / "results/session/outcomes.json").read_text())
    assert set(outcomes.values()) == {"done"} and len(outcomes) == 3


def test_a_failed_job_holds_the_box_with_no_final_manifest(monkeypatch, tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="jobs not finished"):
        walk(monkeypatch, tmp_path, {"gpu-auto-minilm-l6-tei-box": 1})
    assert (tmp_path / "results/session/FAILED").exists()

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from embedparity.core.machine import machine_from_env

ROOT = Path(__file__).parents[2]
SPEC = importlib.util.spec_from_file_location("session_run", ROOT / "session" / "run.py")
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


# A stage that finishes e5-040 a second after it starts and e5-060 one and a half seconds later
FAKE_STAGE = """
import pathlib, time
for case, wait in (("e5-040", 1.0), ("e5-060", 1.5)):
    time.sleep(wait)
    out = pathlib.Path("results/calibration") / case
    out.mkdir(parents=True)
    (out / "run.json").write_text("{}")
"""


def _run_fake_stage(monkeypatch, tmp_path: Path, cap: float, cases: tuple[str, ...]) -> tuple[int, list[str]]:
    monkeypatch.chdir(tmp_path)
    Path("logs").mkdir()
    real_popen, real_sleep = subprocess.Popen, time.sleep
    fake = lambda command, **kwargs: real_popen([sys.executable, "-c", FAKE_STAGE], **kwargs)  # noqa: E731
    monkeypatch.setattr(run, "subprocess", SimpleNamespace(Popen=fake, PIPE=subprocess.PIPE, STDOUT=subprocess.STDOUT))
    monkeypatch.setattr(run, "time", SimpleNamespace(time=time.time, sleep=lambda seconds: real_sleep(0.05)))
    removed: list[str] = []
    monkeypatch.setattr(run, "_remove_containers", lambda prefix: removed.append(prefix))
    # At $1,800 an hour a second costs $0.50, so finishing a case in a second projects $1 for two
    return run.run_step(run.Session(time.time(), 1800.0, cap), "stage-c", [], {}, cases), removed


def test_a_case_still_running_does_not_count_against_the_cap(monkeypatch, tmp_path: Path) -> None:
    code, removed = _run_fake_stage(monkeypatch, tmp_path, 2.0, ("e5-040", "e5-060"))

    assert code == 0
    assert removed == []


def test_a_projection_inside_the_margin_stops_the_stage(monkeypatch, tmp_path: Path, capsys) -> None:
    code, removed = _run_fake_stage(monkeypatch, tmp_path, 1.25, ("e5-040", "e5-060"))

    assert code == -15
    assert removed == ["embedparity"]
    assert "stage-c: projected past $1.00 after 1 of 2 cases, stopping" in capsys.readouterr().out
    assert not (tmp_path / "results/calibration/e5-060/run.json").exists()


def test_a_case_finished_by_an_earlier_launch_does_not_count(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "results/calibration/e5-030").mkdir(parents=True)
    (tmp_path / "results/calibration/e5-030/run.json").write_text("{}")

    code, _ = _run_fake_stage(monkeypatch, tmp_path, 1.25, ("e5-030", "e5-040", "e5-060"))

    assert code == -15
    assert not (tmp_path / "results/calibration/e5-060/run.json").exists()


def test_the_lock_parser_reads_every_pin_of_the_gpu_lock() -> None:
    pins = run.lock_pins((Path(__file__).parents[2] / "requirements-gpu.txt").read_text(encoding="utf-8"))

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


def test_run_py_imports_its_package_when_the_venv_does_not_install_it(tmp_path: Path) -> None:
    script = ROOT / "session" / "run.py"
    # As on the box: the package is not installed, and `python session/run.py` puts session/ first on sys.path
    code = (
        "import runpy, sys\n"
        "sys.meta_path = [f for f in sys.meta_path if not getattr(f, '__module__', '').startswith('__editable__')]\n"
        f"sys.path = [{str(script.parent)!r}] + [p for p in sys.path[1:] if p and p != {str(ROOT)!r}]\n"
        f"sys.argv = [{str(script)!r}, '--help']\n"
        f"runpy.run_path({str(script)!r}, run_name='__main__')\n"
    )
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}

    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True)

    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("usage: run.py")


def test_children_get_the_box_settings_and_cuda_unless_a_step_overrides_them() -> None:
    env = run.child_env({})

    assert (env["EMBEDPARITY_DEVICE"], env["EMBEDPARITY_CPUS"], env["EMBEDPARITY_MEMORY"]) == ("cuda", "0-15", "36g")
    assert machine_from_env(env).device == "cuda"
    assert run.child_env({"EMBEDPARITY_DEVICE": "cpu"})["EMBEDPARITY_DEVICE"] == "cpu"


def test_s0_starts_the_gpu_check_child_with_cuda(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(run, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(run, "LOGS", tmp_path / "logs")
    (tmp_path / "logs").mkdir()
    digests = run._image_digests()
    monkeypatch.setattr(run, "_docker", lambda *args: json.dumps([f"image@{digest}" for digest in digests.values()]))
    calls = []

    def fake_run(args, **kwargs):
        calls.append((args, kwargs))
        if "--gpu-checks" in args:
            checks = {"torch_cuda": "13.0", "name": "NVIDIA GeForce RTX 4090", "capability": [8, 9], "used_gib": 0.4}
            Path(args[args.index("--gpu-checks") + 1]).write_text(json.dumps(checks), encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, stdout="nvidia-smi -q\n", stderr="")

    monkeypatch.setattr(run.subprocess, "run", fake_run)
    # The laptop is not the box, so S0 fails on its other checks after the child has run
    with pytest.raises(SystemExit):
        run.s0("36g")

    [child] = [kwargs for args, kwargs in calls if "--gpu-checks" in args]
    assert child["env"]["EMBEDPARITY_DEVICE"] == "cuda"


B_THEN_C = ("q3-194", "q3-1101", "q3-ort-174", "e5-030", "e5-040", "e5-060", "e5-100", "e5-1101")


def _fake_step(exits: dict[str, int], ran: list, spend_hours: float = 0.0):
    def step(session, name, args, env, cases=()):
        ran.append((name, env))
        session.started -= spend_hours * 3600
        return exits[name]

    return step


def test_a_failed_stage_does_not_stop_the_next(monkeypatch) -> None:
    ran = []
    monkeypatch.setattr(run, "run_step", _fake_step({"stage-b": 1, "stage-c": 0}, ran))

    exits = run.run_stages(run.Session(time.time(), 0.39, 8.0), {"qwen3": "cuda", "e5": "cpu"}, "efficient", B_THEN_C)

    assert exits == {"b": 1, "c": 0}
    assert ran == [
        ("stage-b", {"EMBEDPARITY_DEVICE": "cuda", "EMBEDPARITY_ATTENTION": "efficient"}),
        ("stage-c", {"EMBEDPARITY_DEVICE": "cpu", "EMBEDPARITY_ATTENTION": "math"}),
    ]


def test_the_cap_skips_the_stages_left_and_both_run_when_both_pass(monkeypatch) -> None:
    ran = []
    monkeypatch.setattr(run, "run_step", _fake_step({"stage-b": 0, "stage-c": 0}, ran, spend_hours=20))
    assert run.run_stages(run.Session(time.time(), 0.39, 8.0), {"qwen3": "cuda", "e5": "cuda"}, "math", B_THEN_C) == {
        "b": 0,
        "c": None,
    }
    assert [name for name, _ in ran] == ["stage-b"]

    ran.clear()
    monkeypatch.setattr(run, "run_step", _fake_step({"stage-b": 0, "stage-c": 0}, ran))
    assert run.run_stages(run.Session(time.time(), 0.39, 8.0), {"qwen3": "cuda", "e5": "cuda"}, "math") == {
        "b": 0,
        "c": 0,
    }


STUB_DOCKER = r"""#!/usr/bin/env bash
state="$STUB_STATE"
case "$1" in
    pull)
        digest="${2#*@}"
        n=$(( $(cat "$state/$digest.count" 2>/dev/null || echo 0) + 1 ))
        echo "$n" > "$state/$digest.count"
        sleep "${STUB_PULL_SECONDS:-0}"
        fails="$(cat "$state/$digest.fails" 2>/dev/null || echo 0)"
        if [ "$fails" = always ] || [ "$n" -le "$fails" ]; then
            echo "failed to copy: read: connection reset by peer" >&2
            exit 1
        fi
        echo "Status: Downloaded newer image for $2" ;;
    image)
        if [ "$4" = '{{.Id}}' ]; then
            echo "id-${5#*@}"
        else
            digest="$(cat "$state/tag-${5##*:cpu-}")"
            if [ -e "$state/$digest.missing" ]; then echo '["other@sha256:0"]'; else echo "[\"x@$digest\"]"; fi
        fi ;;
    tag)
        echo "${2#id-}" > "$state/tag-${3##*:cpu-}" ;;
esac
"""
TAGS = [f"t{i}" for i in range(1, 8)]


def _images(tmp_path: Path, fails: dict[str, str] = {}, missing: tuple[str, ...] = (), seconds: str = "0", extra=()):  # noqa: B006
    bin_dir, state, logs = tmp_path / "bin", tmp_path / "state", tmp_path / "logs"
    bin_dir.mkdir()
    state.mkdir()
    (bin_dir / "docker").write_text(STUB_DOCKER, encoding="utf-8")
    (bin_dir / "docker").chmod(0o755)
    pins = {tag: f"sha256:{tag}{'0' * 8}" for tag in TAGS}
    (tmp_path / "images.json").write_text(json.dumps(pins), encoding="utf-8")
    for tag, count in fails.items():
        (state / f"{pins[tag]}.fails").write_text(count, encoding="utf-8")
    for tag in missing:
        (state / f"{pins[tag]}.missing").touch()
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "STUB_STATE": str(state),
        "STUB_PULL_SECONDS": seconds,
        "IMAGES_RETRY_DELAY": "0",
    }
    started = time.monotonic()
    result = subprocess.run(
        ["bash", str(ROOT / "session" / "images.sh"), str(tmp_path / "images.json"), str(logs), *TAGS, *extra],
        env=env,
        capture_output=True,
        text=True,
    )
    return result, time.monotonic() - started, pins, state, logs


def test_images_pulls_every_tag_and_reports_each_at_its_pin(tmp_path: Path) -> None:
    result, _, pins, _, _ = _images(tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    verified = [line for line in result.stdout.splitlines() if line.startswith("image cpu-")]
    assert verified == [f"image cpu-{tag} at {pins[tag]}" for tag in TAGS]


def test_images_retries_a_pull_that_failed(tmp_path: Path) -> None:
    result, _, pins, state, logs = _images(tmp_path, fails={"t3": "2"})

    assert result.returncode == 0, result.stdout + result.stderr
    assert (state / f"{pins['t3']}.count").read_text(encoding="utf-8").strip() == "3"
    assert (logs / "pull-images-t3.log").read_text(encoding="utf-8").count("failed") >= 2


def test_images_refuses_after_five_failed_attempts_and_still_verifies_the_rest(tmp_path: Path) -> None:
    result, _, pins, state, _ = _images(tmp_path, fails={"t5": "always"})

    assert result.returncode == 1
    assert "refusing: an image did not pull at its pin: t5" in result.stdout
    assert (state / f"{pins['t5']}.count").read_text(encoding="utf-8").strip() == "5"
    assert sum(line.startswith("image cpu-") for line in result.stdout.splitlines()) == 6


def test_images_refuses_an_image_that_is_not_at_its_pin(tmp_path: Path) -> None:
    result, _, _, _, _ = _images(tmp_path, missing=("t2",))

    assert result.returncode == 1
    assert "refusing: an image did not pull at its pin: t2" in result.stdout


def test_images_pulls_in_parallel(tmp_path: Path) -> None:
    result, elapsed, _, _, _ = _images(tmp_path, seconds="1")

    assert result.returncode == 0, result.stdout + result.stderr
    assert elapsed < 3, elapsed


def test_images_refuses_a_tag_that_has_no_pin(tmp_path: Path) -> None:
    result, _, _, _, _ = _images(tmp_path, extra=("9.9.9",))

    assert result.returncode == 1
    assert "refusing: an image did not pull at its pin: 9.9.9" in result.stdout


FAKE_CELLS = """
import pathlib, time
for cell, wait in (("a/tei", 1.0), ("b/tei", 1.5)):
    time.sleep(wait)
    out = pathlib.Path("results/phase3") / cell
    out.mkdir(parents=True)
    (out / "run.json").write_text("{}")
"""


def test_run_step_runs_the_named_module_and_watches_its_folder(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    Path("logs").mkdir()
    real_popen, real_sleep = subprocess.Popen, time.sleep
    commands: list[list[str]] = []

    def fake(command, **kwargs):
        commands.append(command)
        return real_popen([sys.executable, "-c", FAKE_CELLS], **kwargs)

    monkeypatch.setattr(run, "subprocess", SimpleNamespace(Popen=fake, PIPE=subprocess.PIPE, STDOUT=subprocess.STDOUT))
    monkeypatch.setattr(run, "time", SimpleNamespace(time=time.time, sleep=lambda seconds: real_sleep(0.05)))
    monkeypatch.setattr(run, "_remove_containers", lambda prefix: None)
    session = run.Session(time.time(), 1800.0, 1.0)
    # One cell in about a second projects about $1 for two, past the $0.75 left under a $1 cap
    code = run.run_step(
        session,
        "cell",
        ["cell", "a", "tei"],
        {},
        ("a/tei", "b/tei"),
        module="embedparity.v1.study",
        done_root=Path("results/phase3"),
    )
    assert commands[0][1:4] == ["-u", "-m", "embedparity.v1.study"] and commands[0][4:] == ["cell", "a", "tei"]
    assert code != 0 and not Path("results/phase3/b/tei/run.json").exists()

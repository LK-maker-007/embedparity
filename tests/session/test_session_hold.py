from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import tarfile
import threading
import time
from datetime import date
from pathlib import Path

import pytest

from embedparity.v1 import calibrate
from tests.session.test_session import ROOT, STUB_DOCKER, run

SESSION = ROOT / "session"
UUID = "0f3c2a9e-1b2d-4c5e-8f70-a1b2c3d4e5f6"


def session_(started: float | None = None) -> run.Session:
    return run.Session(time.time() if started is None else started, 0.39, 8.0)


@pytest.fixture
def results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "results"
    (folder / "gpu-gate").mkdir(parents=True)
    monkeypatch.setattr(run, "RESULTS", folder)
    monkeypatch.setattr(run, "GATES", folder / "gpu-gate")
    monkeypatch.setattr(calibrate, "RESULTS", folder)
    return folder


def test_the_code_identity_is_the_last_sync_or_else_the_tarball(tmp_path: Path, monkeypatch) -> None:
    assert run.code_identity(tmp_path) == "unrecorded"
    (tmp_path / "provenance.json").write_text(json.dumps({"commit": "aaa"}), encoding="utf-8")
    assert run.code_identity(tmp_path) == "aaa"
    updates = tmp_path / "results" / "session" / "code-updates.jsonl"
    updates.parent.mkdir(parents=True)
    updates.write_text(json.dumps({"commit": "bbb"}) + "\n" + json.dumps({"commit": "ccc"}) + "\n", encoding="utf-8")
    assert run.code_identity(tmp_path) == "ccc"
    monkeypatch.setattr(run, "code_identity", lambda: "ccc")
    assert run.child_env({})["EMBEDPARITY_CODE"] == "ccc"


def test_every_record_names_the_code_it_ran_under(monkeypatch) -> None:
    monkeypatch.setenv("EMBEDPARITY_CODE", "abc123")
    assert calibrate.machine_record()["code"] == "abc123"


def test_a_gate_that_already_ran_is_read_not_rerun(results: Path, monkeypatch) -> None:
    (results / "gpu-gate" / "labse-math.json").write_text(json.dumps({"passed": True}), encoding="utf-8")
    monkeypatch.setattr(run, "run_step", lambda *args, **kwargs: pytest.fail("the gate ran again"))

    assert run.gate_step(session_(), "labse", "math", {}) is True


def test_a_gate_left_half_done_is_set_aside_and_rerun(results: Path, monkeypatch) -> None:
    (results / "gpu-gate" / "labse-math" / "R").mkdir(parents=True)
    ran = []

    def step(session, name, args, env, cases=()):
        ran.append(args)
        (results / "gpu-gate" / "labse-math.json").write_text(json.dumps({"passed": False}), encoding="utf-8")
        return 1

    monkeypatch.setattr(run, "run_step", step)

    assert run.gate_step(session_(), "labse", "math", {}) is False
    assert ran == [["--gate-gpu", "labse"]]
    [moved] = list((results / "incomplete").iterdir())
    assert moved.name.startswith("labse-math-") and (moved / "R").is_dir()


def test_a_failed_stage_leaves_failed_and_an_interim_manifest_but_no_final_one(results: Path) -> None:
    (results / "calibration").mkdir()
    (results / "calibration" / "x.json").write_text("{}", encoding="utf-8")

    with pytest.raises(SystemExit, match="stages not finished"):
        run.finish(session_(), {"b": 1, "c": 0})

    assert json.loads((results / "session" / "FAILED").read_text(encoding="utf-8"))["message"].startswith(
        "stages not finished"
    )
    assert not (results / "SHA256SUMS").exists()
    listed = (results / "session" / "interim-SHA256SUMS").read_text(encoding="utf-8").splitlines()
    assert [line.split("  ")[1] for line in listed] == ["calibration/x.json", "session/FAILED"]


def test_a_finished_run_gets_the_final_manifest_and_moves_an_earlier_failure_aside(results: Path) -> None:
    (results / "session").mkdir()
    (results / "session" / "FAILED").write_text("{}\n", encoding="utf-8")

    run.finish(session_(), {"b": 0, "c": 0})

    assert (results / "SHA256SUMS").exists()
    assert [path.name.startswith("FAILED-") for path in (results / "session").iterdir()] == [True]


def test_a_failure_before_the_stages_is_recorded_and_holds(results: Path, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(run, "LOGS", tmp_path / "logs")
    monkeypatch.setattr(run, "heartbeat", lambda session: None)

    def s0(memory: str) -> None:
        raise SystemExit("S0 failed: ['16 CPUs']")

    monkeypatch.setattr(run, "s0", s0)
    monkeypatch.setattr(sys, "argv", ["run.py", "--started", "0", "--rate", "0.39", "--cap", "8"])

    with pytest.raises(SystemExit, match="S0 failed"):
        run.main()

    assert "S0 failed" in json.loads((results / "session" / "FAILED").read_text(encoding="utf-8"))["message"]
    assert (results / "session" / "interim-SHA256SUMS").exists() and not (results / "SHA256SUMS").exists()


def test_a_box_runs_only_its_cases(monkeypatch) -> None:
    ran = []
    monkeypatch.setattr(
        run, "run_step", lambda session, name, args, env, cases=(): ran.append((name, args, cases)) or 0
    )

    exits = run.run_stages(session_(), {"qwen3": "cuda", "e5": "cuda"}, "math", ("q3-194",))

    assert exits == {"b": 0}
    assert ran == [("stage-b", ["--stage", "b", "--only", "q3-194"], ("q3-194",))]


def test_cases_must_belong_to_stages_b_and_c(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["run.py", "--started", "0", "--rate", "1", "--cap", "8", "--cases", "lb-100"])
    with pytest.raises(SystemExit) as stopped:
        run.main()
    assert stopped.value.code == 2


def test_run_stage_runs_only_the_named_cases_and_sets_aside_what_a_crash_left(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(calibrate, "RESULTS", tmp_path)
    (tmp_path / "calibration").mkdir()
    (tmp_path / "calibration" / "qwen3-budget.json").write_text("{}", encoding="utf-8")
    (tmp_path / "calibration" / "q3-194" / "vectors").mkdir(parents=True)
    (tmp_path / "reference" / "qwen3" / "R").mkdir(parents=True)
    ran = []
    monkeypatch.setattr(calibrate, "budget_check", lambda model: pytest.fail("the budget file exists"))
    monkeypatch.setattr(calibrate, "reproduce", lambda model: ran.append(("reproduce", model)))
    monkeypatch.setattr(calibrate, "run_case", lambda case: ran.append(("case", case)))

    calibrate.run_stage("b", ("q3-194",))

    assert ran == [("reproduce", "qwen3"), ("case", "q3-194")]
    assert sorted(path.name.rsplit("-", 1)[0] for path in (tmp_path / "incomplete").iterdir()) == ["q3-194", "qwen3"]


def test_only_takes_cases_and_only_with_a_stage() -> None:
    with pytest.raises(SystemExit):
        calibrate.main(["--stage", "b", "--only", "nope"])
    with pytest.raises(SystemExit):
        calibrate.main(["--case", "q3-194", "--only", "q3-194"])


STUB_SETUP = """#!/usr/bin/env bash
echo "stub setup $*"
echo called >> "$(dirname "$0")/setup-calls"
if [ "$STUB_SETUP" = fail ]; then exit 1; fi
mkdir -p "$3/embedparity/.venv/bin"
cp "$STUB_PYTHON" "$3/embedparity/.venv/bin/python"
chmod +x "$3/embedparity/.venv/bin/python"
"""
STUB_PYTHON = """#!/usr/bin/env bash
echo "run.py args: $*"
echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH-unset} PYTHONUNBUFFERED=${PYTHONUNBUFFERED-unset}"
if [ "$STUB_RUN" = fail ]; then exit 3; fi
"""


def _launch(base: Path, setup: str = "ok", run_: str = "ok", skip: bool = False, cases: str = "", **extra: str):
    base.mkdir(exist_ok=True)
    (base / "setup.sh").write_text(STUB_SETUP, encoding="utf-8")
    (base / "python").write_text(STUB_PYTHON, encoding="utf-8")
    env = {
        **os.environ,
        "STUB_SETUP": setup,
        "STUB_RUN": run_,
        "STUB_PYTHON": str(base / "python"),
        "LD_LIBRARY_PATH": "/removed",
        **extra,
    }
    if skip:
        env["LAUNCH_SKIP_SETUP"] = "1"
    args = ["bash", str(SESSION / "launch.sh"), str(base), "sha", str(base / "t.tar.gz"), "100", "0.39", "8"]
    return subprocess.run([*args, *([cases] if cases else [])], env=env, capture_output=True, text=True)


def test_a_finished_launch_ends_done_and_leaves_nothing_failed(tmp_path: Path) -> None:
    result = _launch(tmp_path / "box", cases="q3-194")

    assert result.stdout.splitlines()[-1].endswith("launch end: setup exit 0, run exit 0, done"), result.stdout
    assert not (tmp_path / "box" / "FAILED").exists()
    run_log = (tmp_path / "box" / "embedparity" / "embedparity" / "logs" / "run.log").read_text(encoding="utf-8")
    assert "run.py args: -u session/run.py --started 100 --rate 0.39 --cap 8 --cases q3-194" in run_log
    assert "LD_LIBRARY_PATH=unset PYTHONUNBUFFERED=1" in run_log


def test_a_failed_run_holds_and_a_relaunch_skips_setup_and_appends_its_log(tmp_path: Path) -> None:
    failed = _launch(tmp_path / "box", run_="fail")
    assert failed.stdout.splitlines()[-1].endswith("launch end: setup exit 0, run exit 3, HOLD")
    assert (tmp_path / "box" / "FAILED").read_text(encoding="utf-8").strip().endswith("setup exit 0, run exit 3")

    again = _launch(tmp_path / "box", skip=True)

    assert again.stdout.splitlines()[-1].endswith("run exit 0, done")
    assert not (tmp_path / "box" / "FAILED").exists()
    assert (tmp_path / "box" / "setup-calls").read_text(encoding="utf-8").count("called") == 1
    run_log = (tmp_path / "box" / "embedparity" / "embedparity" / "logs" / "run.log").read_text(encoding="utf-8")
    assert run_log.count("run.py args:") == 2


def test_a_hunt_box_unpacks_its_roots_once_checks_their_hash_and_runs_its_share(tmp_path: Path) -> None:
    made = tmp_path / "made" / "results" / "roots" / "laptop" / "results" / "hunt"
    made.mkdir(parents=True)
    (made / "ledger.jsonl").write_text('{"id": "a"}\n', encoding="utf-8")
    archive = tmp_path / "roots.tar.gz"
    with tarfile.open(archive, "w:gz") as handle:
        handle.add(tmp_path / "made" / "results", arcname="results")
    sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    hunt = {"LAUNCH_HUNT": "1", "LAUNCH_ROOTS": str(archive)}
    wrong = _launch(tmp_path / "box", cases="8:3", LAUNCH_ROOTS_SHA="0" * 64, **hunt)
    assert "does not have sha256" in wrong.stdout and wrong.stdout.splitlines()[-1].endswith("run exit roots, HOLD")
    session = tmp_path / "box" / "embedparity" / "embedparity"
    assert not (session / "results" / "roots").exists()

    right = _launch(tmp_path / "box", skip=True, cases="8:3", LAUNCH_ROOTS_SHA=sha, **hunt)
    assert "roots unpacked" in right.stdout and right.stdout.splitlines()[-1].endswith("run exit 0, done")
    ledger = session / "results" / "roots" / "laptop" / "results" / "hunt" / "ledger.jsonl"
    ledger.write_text('{"id": "a"}\n{"id": "b"}\n', encoding="utf-8")
    again = _launch(tmp_path / "box", skip=True, cases="8:3", LAUNCH_ROOTS_SHA=sha, **hunt)
    assert "roots already unpacked" in again.stdout and ledger.read_text(encoding="utf-8").count("id") == 2
    run_log = (session / "logs" / "run.log").read_text(encoding="utf-8")
    assert "session/hunt.py --started 100 --rate 0.39 --cap 8 --plan session/plan.json --boxes 8 --box 3" in run_log


def test_a_failed_setup_holds_and_starts_nothing(tmp_path: Path) -> None:
    result = _launch(tmp_path / "box", setup="fail")

    assert result.stdout.splitlines()[-1].endswith("launch end: setup exit 1, run exit none, HOLD")
    assert not (tmp_path / "box" / "embedparity" / "embedparity").exists()


STUB_RIFT = """#!/usr/bin/env bash
echo "rift $*" >> "$RIFT_RECORD"
case "$1 $2" in
    "instance inspect")
        if grep -q '^rift instance terminate' "$RIFT_RECORD"; then
            echo "Invalid argument: Rented instance not found: $3" >&2
            exit 1
        fi
        echo "{\\"id\\": \\"$3\\", \\"instance_name\\": \\"embedparity-test\\"}" ;;
    "instance list") echo '[]' ;;
esac
"""


def _box(tmp_path: Path, launch_log: str = "launch: started\n", old: bool = True) -> Path:
    base = tmp_path / "base"
    (base / "embedparity" / "embedparity" / "logs").mkdir(parents=True)
    (base / "launch.log").write_text(launch_log, encoding="utf-8")
    (base / "embedparity" / "setup.log").write_text("setup\n", encoding="utf-8")
    if old:
        os.utime(base / "launch.log", (time.time() - 3600,) * 2)
        os.utime(base / "embedparity" / "setup.log", (time.time() - 3600,) * 2)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "rift").write_text(STUB_RIFT, encoding="utf-8")
    (bin_dir / "rift").chmod(0o755)
    (tmp_path / "rift-record.txt").touch()
    return base


def _watch(tmp_path: Path, base: Path, seconds: float, started: float | None = None, during=None, **extra: str):
    env = {
        **os.environ,
        "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}",
        "RIFT_RECORD": str(tmp_path / "rift-record.txt"),
        "WATCH_LOCAL_BASE": str(base),
        "WATCH_INTERVAL": "1",
        "WATCH_SILENCE": "3",
        "WATCH_UNREACHABLE": "3",
        "WATCH_AFTER_END": "3",
        "WATCH_RX_MIN": "1000000000000",
        **extra,
    }
    start = int(time.time() if started is None else started)
    args = ["bash", str(SESSION / "watchdog.sh"), "box", "22", UUID, "embedparity-test", str(start), "0.39", "8"]
    process = subprocess.Popen(
        args, cwd=tmp_path, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    if during is not None:
        threading.Timer(seconds / 2, during).start()
    try:
        output, _ = process.communicate(timeout=seconds)
    except subprocess.TimeoutExpired:
        process.kill()
        output, _ = process.communicate()
    return process.returncode, output, (tmp_path / "rift-record.txt").read_text(encoding="utf-8")


def test_silence_holds_the_box_and_a_new_log_line_resumes_it(tmp_path: Path) -> None:
    base = _box(tmp_path)

    def write() -> None:
        (base / "embedparity" / "setup.log").write_text("setup\nmore\n", encoding="utf-8")

    _, output, rift = _watch(tmp_path, base, 14, during=write)

    assert "HOLD: no log change" in output and "RESUMED after: no log change" in output, output
    assert "terminate" not in rift


def test_a_failed_launch_and_an_unreachable_box_hold_without_terminating(tmp_path: Path) -> None:
    base = _box(tmp_path, "launch end: setup exit 0, run exit 3, HOLD\n", old=False)
    (base / "FAILED").write_text("run exit 3\n", encoding="utf-8")
    _, failed, rift = _watch(tmp_path, base, 5)
    assert "HOLD: the launch failed" in failed and "terminate" not in rift

    (base / "launch.log").unlink()
    _, unreachable, rift = _watch(tmp_path, base, 8)
    assert "HOLD: box unreachable" in unreachable and "terminate" not in rift


def test_a_failed_launch_with_no_relaunch_ends_the_box_after_the_hold_limit(tmp_path: Path) -> None:
    base = _box(tmp_path, "launch end: setup exit 0, run exit 3, HOLD\n", old=False)
    (base / "FAILED").write_text("run exit 3\n", encoding="utf-8")
    code, output, rift = _watch(tmp_path, base, 12, WATCH_HOLD_LIMIT="3")
    assert "HOLD: the launch failed" in output and "KILL: the launch failed" in output, output
    assert f"rift instance terminate {UUID} --yes --wait" in rift and code == 1


def test_a_relaunch_inside_the_hold_limit_keeps_the_box(tmp_path: Path) -> None:
    base = _box(tmp_path, "launch end: setup exit 0, run exit 3, HOLD\n", old=False)
    (base / "FAILED").write_text("run exit 3\n", encoding="utf-8")

    def relaunch() -> None:
        (base / "FAILED").unlink()
        (base / "launch.log").write_text("launch: started again\n", encoding="utf-8")

    _, output, rift = _watch(tmp_path, base, 10, during=relaunch, WATCH_HOLD_LIMIT="7")
    assert "HOLD: the launch failed" in output and "terminate" not in rift, output


def test_a_finished_launch_left_running_holds(tmp_path: Path) -> None:
    base = _box(tmp_path, "launch end: setup exit 0, run exit 0, done\n", old=False)

    _, output, rift = _watch(tmp_path, base, 8)

    assert "HOLD: the launch finished" in output and "terminate" not in rift


def test_only_the_cap_terminates_and_only_this_instance_after_its_name_check(tmp_path: Path) -> None:
    base = _box(tmp_path)

    code, output, rift = _watch(tmp_path, base, 20, started=time.time() - 30 * 3600)

    assert code == 1 and "KILL: $11.70 by the clock" in output, output
    assert rift.splitlines() == [
        f"rift instance inspect {UUID} --json",
        f"rift instance terminate {UUID} --yes --wait",
        "rift instance list --json",
    ]
    assert (tmp_path / "results" / f"box-{date.today().isoformat()}-embedparity-test").is_dir()


def _pull(tmp_path: Path, source: Path, seconds: float):
    env = {
        **os.environ,
        "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}",
        "RIFT_RECORD": str(tmp_path / "rift-record.txt"),
    }
    args = ["bash", str(SESSION / "pull.sh"), str(source), UUID, "embedparity-test", "8"]
    # Its own process group, so the background log stream goes with it when the test stops it
    process = subprocess.Popen(
        args,
        cwd=tmp_path,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        output, _ = process.communicate(timeout=seconds)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        output, _ = process.communicate()
    return process.returncode, output, (tmp_path / "rift-record.txt").read_text(encoding="utf-8")


def _manifest(folder: Path, name: str) -> None:
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.name != Path(name).name)
    lines = subprocess.run(
        ["sha256sum", *[str(p.relative_to(folder)) for p in files]], cwd=folder, capture_output=True, text=True
    ).stdout
    (folder / name).write_text(lines, encoding="utf-8")


def test_pull_verifies_an_interim_manifest_and_holds(tmp_path: Path) -> None:
    _box(tmp_path)
    source = tmp_path / "source"
    (source / "results" / "session").mkdir(parents=True)
    (source / "logs").mkdir()
    (source / "results" / "session" / "FAILED").write_text("{}\n", encoding="utf-8")
    _manifest(source / "results", "session/interim-SHA256SUMS")

    _, output, rift = _pull(tmp_path, source, 6)

    assert "interim manifest verified after a failure: the box holds for a fix, not terminating" in output, output
    assert "terminate" not in rift
    assert (tmp_path / "results" / f"box-{date.today().isoformat()}-embedparity-test" / "results").is_dir()


def test_pull_terminates_after_the_final_manifest_verifies(tmp_path: Path) -> None:
    _box(tmp_path)
    source = tmp_path / "source"
    (source / "results" / "calibration").mkdir(parents=True)
    (source / "logs").mkdir()
    (source / "results" / "calibration" / "run.json").write_text("{}\n", encoding="utf-8")
    _manifest(source / "results", "SHA256SUMS")

    code, output, rift = _pull(tmp_path, source, 20)

    assert code == 0 and "manifest verified" in output, output
    assert f"rift instance terminate {UUID} --yes --wait" in rift


def _git(repo: Path, *args: str) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t"}
    env["GIT_COMMITTER_EMAIL"] = "t@t"
    return subprocess.run(["git", *args], cwd=repo, env=env, capture_output=True, text=True, check=True).stdout


@pytest.fixture
def repo(tmp_path: Path) -> tuple[Path, str, Path]:
    source = tmp_path / "repo"
    for name, text in {
        "embedparity/a.py": "a = 1\n",
        "session/setup.sh": "echo setup\n",
        "session/sync.sh": (SESSION / "sync.sh").read_text(encoding="utf-8"),
        "requirements-gpu.txt": "torch==1\n",
    }.items():
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        (source / name).write_text(text, encoding="utf-8")
    _git(source, "init", "-q")
    _git(source, "add", ".")
    _git(source, "commit", "-q", "-m", "base")
    base = _git(source, "rev-parse", "HEAD").strip()
    box = tmp_path / "box" / "embedparity" / "embedparity"
    box.mkdir(parents=True)
    _git(source, "archive", "HEAD", "-o", str(tmp_path / "base.tar"))
    subprocess.run(["tar", "-xf", str(tmp_path / "base.tar"), "-C", str(box)], check=True)
    return source, base, box


def _sync(source: Path, box: Path, base: str):
    return subprocess.run(["bash", "session/sync.sh", str(box), base], cwd=source, capture_output=True, text=True)


def test_sync_copies_committed_changes_and_records_them(repo) -> None:
    source, base, box = repo
    (source / "embedparity" / "a.py").write_text("a = 2\n", encoding="utf-8")
    (source / "session" / "setup.sh").write_text("echo setup 2\n", encoding="utf-8")
    _git(source, "commit", "-q", "-am", "fix")
    head = _git(source, "rev-parse", "HEAD").strip()

    result = _sync(source, box, base)

    assert result.returncode == 0, result.stdout + result.stderr
    assert (box / "embedparity" / "a.py").read_text(encoding="utf-8") == "a = 2\n"
    assert (box.parent.parent / "setup.sh").read_text(encoding="utf-8") == "echo setup 2\n"
    record = json.loads((box / "results" / "session" / "code-updates.jsonl").read_text(encoding="utf-8"))
    assert record["commit"] == head and sorted(record["files"]) == ["embedparity/a.py", "session/setup.sh"]


def test_sync_refuses_uncommitted_code_and_changed_setup_inputs(repo) -> None:
    source, base, box = repo
    (source / "embedparity" / "a.py").write_text("a = 3\n", encoding="utf-8")
    assert "refusing: commit the fix first" in _sync(source, box, base).stdout

    _git(source, "commit", "-q", "-am", "fix")
    (source / "requirements-gpu.txt").write_text("torch==2\n", encoding="utf-8")
    _git(source, "commit", "-q", "-am", "dependency")
    assert "refusing: these need a new tarball and setup" in _sync(source, box, base).stdout
    assert not (box / "results").exists()


SETUP_STUBS = {
    "systemctl": 'if [ "$1" = is-active ]; then echo inactive; fi\n',
    "dpkg-query": "",
    "apt-mark": "",
    "df": 'printf "Avail\\n268\\n"\n',
}
STUB_UV = """case "$1" in
    --version) echo "uv stub" ;;
    venv) mkdir -p .venv ;;
    *) echo "uv $*" ;;
esac
"""
TAGS_B_C = ["0.3.0", "0.4.0", "0.6.0", "1.0.0", "1.7.4", "1.9.4", "1.10.1"]


def test_a_setup_rerun_keeps_the_unpacked_session_and_any_fix_synced_onto_it(tmp_path: Path) -> None:
    stage = tmp_path / "stage" / "embedparity"
    (stage / "session").mkdir(parents=True)
    (stage / "bin").mkdir()
    (stage / "results" / "pins").mkdir(parents=True)
    for name in ("setup.sh", "images.sh"):
        (stage / "session" / name).write_text((SESSION / name).read_text(encoding="utf-8"), encoding="utf-8")
    (stage / "session" / "run.py").write_text("tarball version\n", encoding="utf-8")
    (stage / "bin" / "uv").write_text("#!/usr/bin/env bash\n" + STUB_UV, encoding="utf-8")
    (stage / "bin" / "uv").chmod(0o755)
    (stage / "requirements-gpu.txt").write_text("", encoding="utf-8")
    pins = {tag: f"sha256:{tag.replace('.', '')}0000" for tag in TAGS_B_C}
    (stage / "results" / "pins" / "images.json").write_text(json.dumps(pins), encoding="utf-8")
    (stage / "provenance.json").write_text(json.dumps({"commit": "base", "files": {}}), encoding="utf-8")
    tarball = tmp_path / "t.tar.gz"
    subprocess.run(["tar", "-czf", str(tarball), "-C", str(tmp_path / "stage"), "embedparity"], check=True)
    sha = subprocess.run(["sha256sum", str(tarball)], capture_output=True, text=True).stdout.split()[0]

    bin_dir, state = tmp_path / "bin", tmp_path / "state"
    bin_dir.mkdir()
    state.mkdir()
    for name, body in {**SETUP_STUBS, "docker": STUB_DOCKER.split("\n", 1)[1]}.items():
        (bin_dir / name).write_text("#!/usr/bin/env bash\n" + body, encoding="utf-8")
        (bin_dir / name).chmod(0o755)
    setup = tmp_path / "setup.sh"
    setup.write_text((SESSION / "setup.sh").read_text(encoding="utf-8"), encoding="utf-8")
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "STUB_STATE": str(state),
        "IMAGES_RETRY_DELAY": "0",
    }
    dest = tmp_path / "box"

    def setup_run() -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", str(setup), sha, str(tarball), str(dest)], env=env, capture_output=True, text=True
        )

    first = setup_run()
    assert first.returncode == 0, first.stdout + first.stderr
    assert "all 7 images at their pins" in first.stdout and "setup done" in first.stdout
    (dest / "embedparity" / "session" / "run.py").write_text("synced fix\n", encoding="utf-8")

    again = setup_run()

    assert again.returncode == 0, again.stdout + again.stderr
    assert "already unpacked" in again.stdout
    assert (dest / "embedparity" / "session" / "run.py").read_text(encoding="utf-8") == "synced fix\n"


def test_the_box_cpus_and_gpu_come_from_the_launch(monkeypatch) -> None:
    monkeypatch.delenv("EMBEDPARITY_BOX_CPUS", raising=False)
    monkeypatch.delenv("EMBEDPARITY_BOX_GPU", raising=False)
    assert (run.box_env()["EMBEDPARITY_CPUS"], run.box_gpu()) == ("0-15", "RTX 4090")
    monkeypatch.setenv("EMBEDPARITY_BOX_CPUS", "0-23")
    monkeypatch.setenv("EMBEDPARITY_BOX_GPU", "L40S")
    assert (run.child_env({})["EMBEDPARITY_CPUS"], run.box_gpu()) == ("0-23", "L40S")


@pytest.mark.parametrize(("expected", "named"), [("L40S", False), ("RTX 4090", True)])
def test_s0_checks_the_gpu_the_box_was_rented_as(expected, named, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("EMBEDPARITY_BOX_GPU", expected)
    monkeypatch.setattr(run, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(run, "LOGS", tmp_path / "logs")
    (tmp_path / "logs").mkdir()
    digests = run._image_digests()
    monkeypatch.setattr(run, "_docker", lambda *args: json.dumps([f"image@{digest}" for digest in digests.values()]))

    def fake_run(args, **kwargs):
        if "--gpu-checks" in args:
            checks = {"torch_cuda": "13.0", "name": "NVIDIA L40S", "capability": [8, 9], "used_gib": 0.4}
            Path(args[args.index("--gpu-checks") + 1]).write_text(json.dumps(checks), encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, stdout="nvidia-smi -q\n", stderr="")

    monkeypatch.setattr(run.subprocess, "run", fake_run)
    with pytest.raises(SystemExit) as stopped:
        run.s0("36g")

    assert ("'gpu name'" in str(stopped.value)) is named
    assert (
        json.loads((tmp_path / "results" / "session" / "s0.json").read_text(encoding="utf-8"))["expected_gpu"]
        == expected
    )


def test_stages_run_in_the_order_their_cases_are_named(monkeypatch) -> None:
    ran = []
    monkeypatch.setattr(run, "run_step", lambda session, name, args, env, cases=(): ran.append(name) or 0)

    run.run_stages(session_(), {"qwen3": "cuda", "e5": "cuda"}, "math", ("e5-030", "q3-194", "e5-040"))
    assert ran == ["stage-c", "stage-b"]
    ran.clear()
    run.run_stages(session_(), {"qwen3": "cuda", "e5": "cuda"}, "math", ("q3-194", "e5-030"))
    assert ran == ["stage-b", "stage-c"]

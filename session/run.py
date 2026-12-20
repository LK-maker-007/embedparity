from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
# `python session/run.py` puts session/ first on sys.path, and the box venv does not install the package
sys.path.insert(0, str(ROOT))

from embedparity.core.machine import parse_cpus  # noqa: E402
from embedparity.core.tei import DOCKER_CONTEXT, memory_bytes  # noqa: E402
from embedparity.v1.calibrate import CASES, STAGES, TEI_IMAGE, _image_digests, configure_cuda, set_aside  # noqa: E402

RESULTS = Path("results")
LOGS = Path("logs")
GATES = RESULTS / "gpu-gate"
# Steps stop this far below the cap, leaving time to write and pull the results before the watchdog ends the box
CAP_MARGIN = 0.25
_PIN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s\\;]+)")


def lock_pins(text: str) -> dict[str, str]:
    return {match.group(1): match.group(2) for match in map(_PIN.match, text.splitlines()) if match}


def dollars(seconds: float, rate: float) -> float:
    return seconds / 3600 * rate


def attention_for(probe: dict[str, Any]) -> str:
    return "efficient" if probe["oom"] or probe["peak_reserved_gib"] > 22 else "math"


def plan(labse: bool, qwen3: bool, e5: bool) -> dict[str, str]:
    if not labse:
        return {"qwen3": "cpu", "e5": "cpu"}
    return {"qwen3": "cuda" if qwen3 else "cpu", "e5": "cuda" if e5 else "cpu"}


def project(before_stage: float, stage: float, done: int, total: int, rate: float) -> float:
    return dollars(before_stage + stage / done * total, rate)


def ram_fits(memory: str, physical: int) -> bool:
    return memory_bytes(memory) <= 0.75 * physical


def code_identity(root: Path = ROOT) -> str:
    updates = root / "results" / "session" / "code-updates.jsonl"
    lines = updates.read_text(encoding="utf-8").splitlines() if updates.exists() else []
    if lines:
        return json.loads(lines[-1])["commit"]
    provenance = root / "provenance.json"
    if provenance.exists():
        return json.loads(provenance.read_text(encoding="utf-8"))["commit"]
    return "unrecorded"


# The box rented decides these; launch.sh passes them, and S0 checks the box against them
def box_env() -> dict[str, str]:
    return {"EMBEDPARITY_CPUS": os.environ.get("EMBEDPARITY_BOX_CPUS", "0-15"), "EMBEDPARITY_MEMORY": "36g"}


def box_gpu() -> str:
    return os.environ.get("EMBEDPARITY_BOX_GPU", "RTX 4090")


def child_env(extra: dict[str, str]) -> dict[str, str]:
    return {**os.environ, **box_env(), "EMBEDPARITY_DEVICE": "cuda", "EMBEDPARITY_CODE": code_identity(), **extra}


class Session:
    def __init__(self, started: float, rate: float, cap: float) -> None:
        self.started, self.rate, self.cap = started, rate, cap
        self.step = "s0"
        self.process: subprocess.Popen | None = None

    def seconds(self) -> float:
        return time.time() - self.started

    def spent(self) -> float:
        return dollars(self.seconds(), self.rate)


def _mem_available() -> int:
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("/proc/meminfo has no MemAvailable line")


def heartbeat(session: Session) -> None:
    while True:
        log = LOGS / f"{session.step}.log"
        age = time.time() - log.stat().st_mtime if log.exists() else -1
        spent = session.spent()
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        line = (
            f"{stamp} step={session.step} elapsed_s={session.seconds():.0f} dollars={spent:.2f} "
            f"mem_available_gib={_mem_available() / 2**30:.1f} log_age_s={age:.0f}"
        )
        with (LOGS / "heartbeat.log").open("a", encoding="utf-8") as out:
            out.write(line + "\n")
        if spent >= session.cap - CAP_MARGIN and session.process is not None and session.process.poll() is None:
            print(f"{stamp}: ${spent:.2f} spent, stopping {session.step}", flush=True)
            session.process.terminate()
        time.sleep(10)


def _docker(*args: str) -> str:
    return subprocess.run(
        ["docker", "--context", DOCKER_CONTEXT, *args], capture_output=True, text=True, check=True
    ).stdout


def _remove_containers(prefix: str = "embedparity") -> None:
    names = _docker("ps", "-aq", "--filter", f"name={prefix}").split()
    if names:
        _docker("rm", "-f", *names)
        print(f"removed {len(names)} leftover containers named {prefix}*", flush=True)


def copy_stream(source: int, targets: list[Any]) -> None:
    while chunk := os.read(source, 65536):
        for target in targets:
            target.write(chunk)
            target.flush()


def run_step(
    session: Session,
    name: str,
    args: list[str],
    env: dict[str, str],
    cases: tuple[str, ...] = (),
    *,
    module: str = "embedparity.v1.calibrate",
    done_root: Path = RESULTS / "calibration",
    cwd: Path | None = None,
    cleanup: str = "embedparity",
) -> int:
    session.step = name
    log = LOGS / f"{name}.log"
    before = session.seconds()
    started = time.time()
    # Only cases this step finishes count, and their time is read at each finish, not while the next one runs
    earlier = sum((done_root / case / "run.json").exists() for case in cases)
    seen, finished = 0, 0.0
    print(f"== {name}: {' '.join(args)}", flush=True)
    with log.open("wb") as out:
        session.process = subprocess.Popen(
            [sys.executable, "-u", "-m", module, *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=child_env(env),
            cwd=cwd,
        )
        # Every byte goes to the step's own log and to run.log as it arrives, progress lines included
        copier = threading.Thread(target=copy_stream, args=(session.process.stdout.fileno(), [out, sys.stdout.buffer]))
        copier.start()
        while session.process.poll() is None:
            done = sum((done_root / case / "run.json").exists() for case in cases) - earlier
            if done > seen:
                seen, finished = done, time.time() - started
            limit = session.cap - CAP_MARGIN
            if seen and project(before, finished, seen, len(cases) - earlier, session.rate) > limit:
                print(
                    f"{name}: projected past ${limit:.2f} after {seen} of {len(cases) - earlier} cases, stopping",
                    flush=True,
                )
                session.process.terminate()
            time.sleep(5)
        copier.join()
    code = session.process.returncode
    (LOGS / f"{name}.exit").write_text(f"{code}\n", encoding="utf-8")
    print(f"{name}: exit {code} after {time.time() - started:.0f} s, ${session.spent():.2f}", flush=True)
    if code != 0:
        _remove_containers(cleanup)
    return code


def gate_passed(model: str, attention: str) -> bool:
    path = GATES / f"{model}-{attention}.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing: the gate crashed")
    passed = json.loads(path.read_text(encoding="utf-8"))["passed"]
    print(f"gate {model} under {attention}: {'passed' if passed else 'missed'}", flush=True)
    return passed


def gate_step(session: Session, model: str, attention: str, env: dict[str, str]) -> bool:
    path = GATES / f"{model}-{attention}.json"
    if path.exists():
        print(f"gate {model} under {attention}: already run, verdict read from {path}", flush=True)
    else:
        set_aside(GATES / f"{model}-{attention}")
        run_step(session, f"gate-{model}", ["--gate-gpu", model], env)
    return gate_passed(model, attention)


def gpu_checks(out: Path) -> None:
    free, total = torch.cuda.mem_get_info()
    record = {
        "torch_cuda": torch.version.cuda,
        "read_back": configure_cuda("math"),
        "name": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "used_gib": (total - free) / 2**30,
    }
    out.write_text(json.dumps(record, indent=1), encoding="utf-8")


def s0(memory: str) -> None:
    pins = lock_pins(Path("requirements-gpu.txt").read_text(encoding="utf-8"))
    mismatched = {}
    for name, pinned in pins.items():
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installed = None
        if installed != pinned:
            mismatched[name] = [pinned, installed]
    physical = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    tags = sorted({spec.tag for spec in CASES.values() if spec.model in STAGES["b"] + STAGES["c"]})
    digests = _image_digests()
    images = {
        tag: any(
            entry.endswith(f"@{digests[tag]}")
            for entry in json.loads(
                _docker("image", "inspect", "--format", "{{json .RepoDigests}}", TEI_IMAGE.format(tag=tag))
            )
        )
        for tag in tags
    }
    report: dict[str, Any] = {
        "pins": len(pins),
        "mismatched": mismatched,
        "torchao_absent": importlib.util.find_spec("torchao") is None,
        "physical_gib": physical / 2**30,
        "memory": memory,
        "memory_fits": ram_fits(memory, physical),
        "images": images,
    }
    failures = [key for key in ("torchao_absent", "memory_fits") if not report[key]]
    failures += ["mismatched"] if mismatched else []
    failures += [f"image {tag}" for tag, ok in images.items() if not ok]
    environment = {
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES") == "0",
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8",
        "LD_LIBRARY_PATH unset": "LD_LIBRARY_PATH" not in os.environ,
        f"CPUs {box_env()['EMBEDPARITY_CPUS']}": set(parse_cpus(box_env()["EMBEDPARITY_CPUS"]))
        <= os.sched_getaffinity(0),
    }
    failures += [key for key, ok in environment.items() if not ok]
    report["environment"] = environment
    (RESULTS / "session").mkdir(parents=True, exist_ok=True)
    # A CUDA context opened here would hold GPU memory for the whole session, so the checks run in a child
    checks = RESULTS / "session" / "gpu-checks.json"
    subprocess.run([sys.executable, "-u", __file__, "--gpu-checks", str(checks)], check=True, env=child_env({}))
    gpu = json.loads(checks.read_text(encoding="utf-8"))
    report["gpu"] = gpu
    failures += [] if gpu["torch_cuda"] == "13.0" else ["torch_cuda"]
    report["expected_gpu"] = box_gpu()
    failures += [] if box_gpu() in gpu["name"] else ["gpu name"]
    failures += [] if gpu["capability"] == [8, 9] else ["capability"]
    failures += [] if gpu["used_gib"] < 1 else ["gpu in use"]
    (LOGS / "nvidia-smi.txt").write_text(
        subprocess.run(["nvidia-smi", "-q"], capture_output=True, text=True, check=True).stdout, encoding="utf-8"
    )
    report["failures"] = failures
    (RESULTS / "session" / "s0.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1), flush=True)
    if failures:
        raise SystemExit(f"S0 failed: {failures}")


def run_stages(
    session: Session, decided: dict[str, str], attention: str, cases: Sequence[str] = tuple(CASES)
) -> dict[str, int | None]:
    exits: dict[str, int | None] = {}
    pairs = (("b", "qwen3"), ("c", "e5"))
    first = {
        model: min((i for i, c in enumerate(cases) if CASES[c].model == model), default=len(cases))
        for _, model in pairs
    }
    # The stages do not depend on each other, so one failing does not stop the other; only the cap does. They run in
    # the order their first case is named, so a short stage named first finishes before a long one meets the cap
    for stage, model in sorted(pairs, key=lambda pair: first[pair[1]]):
        selected = [case for case in cases if CASES[case].model == model]
        if not selected:
            continue
        if session.spent() >= session.cap - CAP_MARGIN:
            print(f"stage {stage}: skipped, ${session.spent():.2f} spent of the ${session.cap:.2f} cap", flush=True)
            exits[stage] = None
            continue
        env = {
            "EMBEDPARITY_DEVICE": decided[model],
            "EMBEDPARITY_ATTENTION": attention if model == "qwen3" else "math",
        }
        args = ["--stage", stage, "--only", ",".join(selected)]
        exits[stage] = run_step(session, f"stage-{stage}", args, env, tuple(selected))
    return exits


def record_failure(message: str) -> None:
    folder = RESULTS / "session"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (folder / "FAILED").write_text(json.dumps({"utc": stamp, "message": message}) + "\n", encoding="utf-8")
    manifest(folder / "interim-SHA256SUMS")
    print(f"{stamp} FAILED: {message}; the box holds for a fix and a relaunch", flush=True)


def finish(session: Session, exits: dict[str, int | None]) -> None:
    unfinished = {stage: code for stage, code in exits.items() if code != 0}
    if unfinished:
        message = f"stages not finished (exit code, None if skipped at the cap): {unfinished}"
        record_failure(message)
        raise SystemExit(message)
    failed = RESULTS / "session" / "FAILED"
    if failed.exists():
        failed.rename(failed.with_name(f"FAILED-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"))
    # Only a run in which every stage finished gets the manifest that lets pull.sh terminate the box
    manifest(RESULTS / "SHA256SUMS")
    print(f"done: ${session.spent():.2f}. pull.sh verifies the manifest, then terminates.", flush=True)


def manifest(out: Path) -> None:
    files = sorted(path for path in RESULTS.rglob("*") if path.is_file() and path != out)
    lines = [f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(RESULTS)}" for path in files]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"manifest: {len(lines)} files in {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--started", type=float)
    command.add_argument("--gpu-checks", type=Path)
    parser.add_argument("--rate", type=float)
    parser.add_argument("--cap", type=float)
    parser.add_argument("--cases", default="")
    args = parser.parse_args()
    cases = tuple(case for case in args.cases.split(",") if case) or tuple(
        case for case, spec in CASES.items() if spec.model in STAGES["b"] + STAGES["c"]
    )
    unknown = [case for case in cases if CASES.get(case) is None or CASES[case].model not in STAGES["b"] + STAGES["c"]]
    if unknown:
        parser.error(f"--cases takes cases of stages b and c, got {unknown}")
    if args.gpu_checks:
        gpu_checks(args.gpu_checks)
        return
    if args.rate is None or args.cap is None:
        parser.error("--started needs --rate (dollars per hour) and --cap (dollars)")
    LOGS.mkdir(exist_ok=True)
    session = Session(args.started, args.rate, args.cap)
    print(f"session: started {args.started:.0f}, ${args.rate:.2f}/h, cap ${args.cap:.2f}", flush=True)
    threading.Thread(target=heartbeat, args=(session,), daemon=True).start()
    try:
        s0(box_env()["EMBEDPARITY_MEMORY"])
        manifest(RESULTS / "session" / "early-SHA256SUMS")
        models = {CASES[case].model for case in cases}
        labse = gate_step(session, "labse", "math", {})
        e5 = qwen3 = False
        attention = "math"
        if labse and "e5" in models:
            e5 = gate_step(session, "e5", "math", {})
        if labse and "qwen3" in models:
            probe_path = GATES / "qwen3-memory-math.json"
            if probe_path.exists():
                print(f"probe-qwen3: already run, read from {probe_path}", flush=True)
            else:
                run_step(session, "probe-qwen3", ["--memory-probe", "qwen3"], {})
            if not probe_path.exists():
                raise SystemExit(f"{probe_path} is missing: the probe crashed")
            attention = attention_for(json.loads(probe_path.read_text(encoding="utf-8")))
            qwen3 = gate_step(session, "qwen3", attention, {"EMBEDPARITY_ATTENTION": attention})
        decided = {**plan(labse, qwen3, e5), "qwen3_attention": attention}
        (RESULTS / "session" / "plan.json").write_text(json.dumps(decided, indent=1), encoding="utf-8")
        print(f"plan: {decided}", flush=True)
        exits = run_stages(session, decided, attention, cases)
    except BaseException as error:
        record_failure(f"{type(error).__name__}: {error}")
        raise
    finish(session, exits)


if __name__ == "__main__":
    main()

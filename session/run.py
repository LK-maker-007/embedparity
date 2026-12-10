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
from pathlib import Path
from typing import Any

import torch

from embedparity.calibrate import CASES, STAGES, TEI_IMAGE, _image_digests, configure_cuda
from embedparity.tei import DOCKER_CONTEXT, memory_bytes

RATE = 0.39
CAP = 5.00
HARD_STOP = 4.75
RESULTS = Path("results")
LOGS = Path("logs")
GATES = RESULTS / "gpu-gate"
BOX_ENV = {"EMBEDPARITY_CPUS": "0-15", "EMBEDPARITY_MEMORY": "36g"}
_PIN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s\\;]+)")


def lock_pins(text: str) -> dict[str, str]:
    return {match.group(1): match.group(2) for match in map(_PIN.match, text.splitlines()) if match}


def dollars(seconds: float) -> float:
    return seconds / 3600 * RATE


def attention_for(probe: dict[str, Any]) -> str:
    return "efficient" if probe["oom"] or probe["peak_reserved_gib"] > 22 else "math"


def plan(labse: bool, qwen3: bool, e5: bool) -> dict[str, str]:
    if not labse:
        return {"qwen3": "cpu", "e5": "cpu"}
    return {"qwen3": "cuda" if qwen3 else "cpu", "e5": "cuda" if e5 else "cpu"}


def project(before_stage: float, stage: float, done: int, total: int) -> float:
    return dollars(before_stage + stage / done * total)


def ram_fits(memory: str, physical: int) -> bool:
    return memory_bytes(memory) <= 0.75 * physical


class Session:
    def __init__(self, started: float) -> None:
        self.started = started
        self.step = "s0"
        self.process: subprocess.Popen | None = None

    def seconds(self) -> float:
        return time.time() - self.started


def _mem_available() -> int:
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("/proc/meminfo has no MemAvailable line")


def heartbeat(session: Session) -> None:
    while True:
        log = LOGS / f"{session.step}.log"
        age = time.time() - log.stat().st_mtime if log.exists() else -1
        spent = dollars(session.seconds())
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        line = (
            f"{stamp} step={session.step} elapsed_s={session.seconds():.0f} dollars={spent:.2f} "
            f"mem_available_gib={_mem_available() / 2**30:.1f} log_age_s={age:.0f}"
        )
        with (LOGS / "heartbeat.log").open("a", encoding="utf-8") as out:
            out.write(line + "\n")
        if spent >= HARD_STOP and session.process is not None and session.process.poll() is None:
            print(f"{stamp}: ${spent:.2f} spent, stopping {session.step}", flush=True)
            session.process.terminate()
        time.sleep(60)


def _docker(*args: str) -> str:
    return subprocess.run(
        ["docker", "--context", DOCKER_CONTEXT, *args], capture_output=True, text=True, check=True
    ).stdout


def _remove_containers() -> None:
    names = _docker("ps", "-aq", "--filter", "name=embedparity").split()
    if names:
        _docker("rm", "-f", *names)
        print(f"removed {len(names)} leftover TEI containers", flush=True)


def run_step(session: Session, name: str, args: list[str], env: dict[str, str], cases: tuple[str, ...] = ()) -> int:
    session.step = name
    log = LOGS / f"{name}.log"
    before = session.seconds()
    started = time.time()
    with log.open("w", encoding="utf-8") as out:
        session.process = subprocess.Popen(
            [sys.executable, "-u", "-m", "embedparity.calibrate", *args],
            stdout=out,
            stderr=subprocess.STDOUT,
            env={**os.environ, **env},
        )
        while session.process.poll() is None:
            done = sum((RESULTS / "calibration" / case / "run.json").exists() for case in cases)
            if done and project(before, time.time() - started, done, len(cases)) > CAP:
                print(f"{name}: projected past ${CAP:.2f} after {done} of {len(cases)} cases, stopping", flush=True)
                session.process.terminate()
            time.sleep(30)
    code = session.process.returncode
    (LOGS / f"{name}.exit").write_text(f"{code}\n", encoding="utf-8")
    print(f"{name}: exit {code} after {time.time() - started:.0f} s, ${dollars(session.seconds()):.2f}", flush=True)
    if code != 0:
        _remove_containers()
    return code


def gate_passed(model: str, attention: str) -> bool:
    path = GATES / f"{model}-{attention}.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing: the gate crashed. Pull the logs and terminate.")
    passed = json.loads(path.read_text(encoding="utf-8"))["passed"]
    print(f"gate {model} under {attention}: {'passed' if passed else 'missed'}", flush=True)
    return passed


def s0(rehearsal: bool, memory: str) -> None:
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
    if not rehearsal:
        environment = {
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES") == "0",
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8",
            "LD_LIBRARY_PATH unset": "LD_LIBRARY_PATH" not in os.environ,
            "16 CPUs": set(range(16)) <= os.sched_getaffinity(0),
        }
        failures += [key for key, ok in environment.items() if not ok]
        report["environment"] = environment
        report["torch_cuda"] = torch.version.cuda
        failures += [] if torch.version.cuda == "13.0" else ["torch_cuda"]
        report["read_back"] = configure_cuda("math")
        free, total = torch.cuda.mem_get_info()
        report["gpu_used_gib"] = (total - free) / 2**30
        report["gpu"] = torch.cuda.get_device_name(0)
        failures += [] if "RTX 4090" in report["gpu"] else ["gpu name"]
        failures += [] if torch.cuda.get_device_capability(0) == (8, 9) else ["capability"]
        failures += [] if report["gpu_used_gib"] < 1 else ["gpu in use"]
        (LOGS / "nvidia-smi.txt").write_text(
            subprocess.run(["nvidia-smi", "-q"], capture_output=True, text=True, check=True).stdout, encoding="utf-8"
        )
    report["failures"] = failures
    (RESULTS / "session").mkdir(parents=True, exist_ok=True)
    (RESULTS / "session" / "s0.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1), flush=True)
    if failures:
        raise SystemExit(f"S0 failed: {failures}")


def manifest() -> None:
    files = sorted(path for path in RESULTS.rglob("*") if path.is_file() and path.name != "SHA256SUMS")
    lines = [f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(RESULTS)}" for path in files]
    (RESULTS / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"manifest: {len(lines)} files in {RESULTS / 'SHA256SUMS'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--started", type=float, required=True)
    parser.add_argument("--rehearsal", action="store_true")
    args = parser.parse_args()
    LOGS.mkdir(exist_ok=True)
    session = Session(args.started)
    threading.Thread(target=heartbeat, args=(session,), daemon=True).start()
    env = {"EMBEDPARITY_DEVICE": "cpu"} if args.rehearsal else {**BOX_ENV, "EMBEDPARITY_DEVICE": "cuda"}
    s0(args.rehearsal, env.get("EMBEDPARITY_MEMORY", os.environ.get("EMBEDPARITY_MEMORY", "8g")))

    run_step(session, "gate-labse", ["--gate-gpu", "labse"], env)
    labse = gate_passed("labse", "math")
    e5 = qwen3 = False
    attention = "math"
    if labse:
        run_step(session, "gate-e5", ["--gate-gpu", "e5"], env)
        e5 = gate_passed("e5", "math")
    if labse and not args.rehearsal:
        run_step(session, "probe-qwen3", ["--memory-probe", "qwen3"], env)
        probe_path = GATES / "qwen3-memory-math.json"
        if not probe_path.exists():
            raise SystemExit(f"{probe_path} is missing: the probe crashed. Pull the logs and terminate.")
        attention = attention_for(json.loads(probe_path.read_text(encoding="utf-8")))
        run_step(session, "gate-qwen3", ["--gate-gpu", "qwen3"], {**env, "EMBEDPARITY_ATTENTION": attention})
        qwen3 = gate_passed("qwen3", attention)
    decided = {**plan(labse, qwen3, e5), "qwen3_attention": attention}
    (RESULTS / "session" / "plan.json").write_text(json.dumps(decided, indent=1), encoding="utf-8")
    print(f"plan: {decided}", flush=True)
    if args.rehearsal:
        if not (labse and e5):
            raise SystemExit("Rehearsal: the CPU gates must pass against their own CPU reference")
        manifest()
        return

    for stage, model in (("b", "qwen3"), ("c", "e5")):
        stage_env = {**env, "EMBEDPARITY_DEVICE": decided[model]}
        stage_env["EMBEDPARITY_ATTENTION"] = attention if model == "qwen3" else "math"
        cases = tuple(spec.case for spec in CASES.values() if spec.model == model)
        if run_step(session, f"stage-{stage}", ["--stage", stage], stage_env, cases) != 0:
            manifest()
            raise SystemExit(f"Stage {stage} did not finish. Pull the logs and terminate.")
    manifest()
    print(f"done: ${dollars(session.seconds()):.2f}. Pull, verify the manifest, then terminate.", flush=True)


if __name__ == "__main__":
    main()

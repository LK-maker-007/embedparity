from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
# `python session/serve.py` puts session/ first on sys.path, and the box venv does not install the package
sys.path.insert(0, str(ROOT))

from embedparity.core.engines import ENGINES  # noqa: E402
from embedparity.core.gate import floor_exceeded  # noqa: E402
from embedparity.core.machine import parse_cpus  # noqa: E402
from embedparity.v1.calibrate import _reference_dir, set_aside  # noqa: E402
from embedparity.v1.study import PHASE3, load_pins  # noqa: E402
from session.run import (  # noqa: E402
    CAP_MARGIN,
    GATES,
    LOGS,
    RESULTS,
    Session,
    _docker,
    box_env,
    box_gpu,
    child_env,
    gate_passed,
    heartbeat,
    lock_pins,
    manifest,
    record_failure,
    run_step,
)

STUDY = "embedparity.v1.study"


def s0(engine: str, pins: dict[str, Any]) -> None:
    pinned = lock_pins(Path("requirements-gpu.txt").read_text(encoding="utf-8"))
    mismatched = {}
    for name, version in pinned.items():
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installed = None
        if installed != version:
            mismatched[name] = [version, installed]
    images = {}
    for role, ref in pins["engines"][engine]["images"].items():
        digests = json.loads(_docker("image", "inspect", "--format", "{{json .RepoDigests}}", ref))
        images[role] = any(entry.endswith(ref.rsplit("@", 1)[1]) for entry in digests)
    report: dict[str, Any] = {
        "engine": engine,
        "mismatched": mismatched,
        "images": images,
        "torchao_absent": importlib.util.find_spec("torchao") is None,
    }
    failures = ["mismatched"] if mismatched else []
    failures += [f"image {role}" for role, ok in images.items() if not ok]
    failures += [] if report["torchao_absent"] else ["torchao_absent"]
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
    checks = RESULTS / "session" / "gpu-checks.json"
    run_py = ROOT / "session" / "run.py"
    subprocess.run([sys.executable, "-u", str(run_py), "--gpu-checks", str(checks)], check=True, env=child_env({}))
    gpu = json.loads(checks.read_text(encoding="utf-8"))
    report["gpu"], report["expected_gpu"] = gpu, box_gpu()
    failures += [] if gpu["torch_cuda"] == "13.0" else ["torch_cuda"]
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


def excluded_reason(key: str) -> str | None:
    path = _reference_dir(key) / "reproduce.json"
    if not path.exists():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("diagnosis", {}).get("SciFact", {}).get("verdict") == "unexplained":
        return "SciFact not reproduced and no generic factor explains the gap (DESIGN 15)"
    floor = report.get("floor")
    if floor and floor_exceeded(floor["d_ref"], floor["n"]):
        return f"the reference floor {floor['d_ref']} of {floor['n']} exceeds 0.1% (DESIGN 7)"
    return None


def gate_e_passed(engine: str) -> bool:
    path = PHASE3 / "gate-e" / engine / "gate.json"
    return path.exists() and json.loads(path.read_text(encoding="utf-8"))["passed"]


def run_models(session: Session, engine: str, keys: list[str]) -> dict[str, str]:
    outcomes: dict[str, str] = {}
    costs: list[float] = []
    for key in keys:
        if (PHASE3 / key / engine / "run.json").exists():
            outcomes[key] = "already run"
            continue
        # A model starts only if the dearest model so far would still finish below the cap's margin
        if costs and session.spent() + max(costs) > session.cap - CAP_MARGIN:
            outcomes[key] = f"skipped at ${session.spent():.2f}: the dearest model so far cost ${max(costs):.2f}"
            print(f"{key}: {outcomes[key]}", flush=True)
            continue
        before = session.spent()
        if not (_reference_dir(key) / "arrays.npz").exists():
            set_aside(_reference_dir(key))
            code = run_step(session, f"reference-{key}", ["reference", key], {}, module=STUDY)
            if code != 0:
                reason = excluded_reason(key)
                if reason is None:
                    raise SystemExit(f"reference {key} exited {code} for a reason DESIGN 15 does not cover")
                outcomes[key] = f"excluded: {reason}"
                print(f"{key}: {outcomes[key]}", flush=True)
                continue
        set_aside(PHASE3 / key / engine)
        code = run_step(
            session,
            f"cell-{key}-{engine}",
            ["cell", key, engine],
            {},
            (f"{key}/{engine}",),
            module=STUDY,
            done_root=PHASE3,
        )
        if code != 0:
            raise SystemExit(f"cell {key}/{engine} exited {code}")
        outcomes[key] = json.loads((PHASE3 / key / engine / "run.json").read_text(encoding="utf-8"))["status"]
        costs.append(session.spent() - before)
    return outcomes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--started", type=float, required=True)
    parser.add_argument("--rate", type=float, required=True)
    parser.add_argument("--cap", type=float, required=True)
    parser.add_argument("--engine", choices=ENGINES, required=True)
    parser.add_argument("--models", default="")
    parser.add_argument("--gate-e-model", default="minilm-l6")
    args = parser.parse_args()
    pins = load_pins()
    ranked = sorted(pins["models"], key=lambda m: m["rank"])
    keys = [m["key"] for m in ranked if [m["key"], args.engine] in pins["cells"]]
    chosen = [key for key in args.models.split(",") if key]
    if set(chosen) - set(keys):
        parser.error(f"--models outside this engine's planned cells: {sorted(set(chosen) - set(keys))}")
    keys = [key for key in keys if not chosen or key in chosen]
    LOGS.mkdir(exist_ok=True)
    session = Session(args.started, args.rate, args.cap)
    print(f"session: {args.engine}, models {keys}, ${args.rate:.2f}/h, cap ${args.cap:.2f}", flush=True)
    threading.Thread(target=heartbeat, args=(session,), daemon=True).start()
    try:
        s0(args.engine, pins)
        manifest(RESULTS / "session" / "early-SHA256SUMS")
        if not (GATES / "labse-math.json").exists():
            set_aside(GATES / "labse-math")
            run_step(session, "gate-labse", ["--gate-gpu", "labse"], {})
        if not gate_passed("labse", "math"):
            raise SystemExit("gate G: the CUDA reference did not reproduce LaBSE on this box")
        if not gate_e_passed(args.engine):
            set_aside(PHASE3 / "gate-e" / args.engine)
            gate_args = ["gate-e", args.engine, "--model", args.gate_e_model]
            run_step(session, f"gate-e-{args.engine}", gate_args, {}, module=STUDY)
            if not gate_e_passed(args.engine):
                raise SystemExit(f"gate E: {args.engine} did not serve {args.gate_e_model} correctly")
        outcomes = run_models(session, args.engine, keys)
    except BaseException as error:
        record_failure(f"{type(error).__name__}: {error}")
        raise
    (RESULTS / "session" / "outcomes.json").write_text(json.dumps(outcomes, indent=1), encoding="utf-8")
    print(json.dumps(outcomes, indent=1), flush=True)
    failed = RESULTS / "session" / "FAILED"
    if failed.exists():
        failed.rename(failed.with_name(f"FAILED-{session.started:.0f}-resolved"))
    manifest(RESULTS / "SHA256SUMS")
    print(f"done: ${session.spent():.2f}. pull.sh verifies the manifest, then terminates.", flush=True)


if __name__ == "__main__":
    main()

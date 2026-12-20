from __future__ import annotations

import argparse
import json
import shutil
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
# `python session/hunt.py` puts session/ first on sys.path, and the box venv does not install the package
sys.path.insert(0, str(ROOT))

from embedparity.core.engines import ENGINES  # noqa: E402
from embedparity.hunt.__main__ import ON_BOX  # noqa: E402
from embedparity.hunt.base import PINS, WHERE, hunt_pins  # noqa: E402
from embedparity.hunt.models import COVER, field_values  # noqa: E402
from embedparity.v1.calibrate import set_aside  # noqa: E402
from session.run import (  # noqa: E402
    CAP_MARGIN,
    GATES,
    LOGS,
    RESULTS,
    Session,
    gate_passed,
    heartbeat,
    manifest,
    record_failure,
    run_step,
)
from session.serve import s0  # noqa: E402

HUNT = "embedparity.hunt"
COMMANDS = ("measure", "auto", "harm")
# DESIGN-HUNT 14.22: each place's jobs run in their own root, and a root belongs to one lane
ROOTS = {"box": Path("."), "box-cpu": Path("results/roots/cpu"), "laptop": Path("results/roots/laptop")}
LANES = {"box": "gpu", "box-cpu": "cpu", "laptop": "cpu"}


@dataclass(frozen=True)
class Job:
    command: str
    key: str
    engine: str
    where: str
    minutes: float

    @property
    def lane(self) -> str:
        return LANES[self.where]

    @property
    def name(self) -> str:
        return f"{self.lane}-{self.command}-{self.key}-{self.engine}-{self.where}"


def load_plan(path: Path) -> list[Job]:
    return [Job(**job) for job in json.loads(path.read_text(encoding="utf-8"))["jobs"]]


def check_plan(jobs: list[Job], pins: dict[str, Any]) -> None:
    keys = {entry["key"] for entry in pins["models"]}
    bad = [
        job
        for job in jobs
        if job.command not in COMMANDS
        or job.where not in WHERE
        or job.engine not in ENGINES
        or job.key not in keys
        or job.engine not in pins["where"][job.where]
    ]
    if bad:
        raise SystemExit(f"plan names what is not pinned: {bad}")


def assign(jobs: list[Job], boxes: int) -> list[dict[str, list[Job]]]:
    units: dict[tuple[str, str, str], list[Job]] = {}
    for job in jobs:
        units.setdefault((job.where, job.key, job.engine), []).append(job)
    out: list[dict[str, list[Job]]] = [{"gpu": [], "cpu": []} for _ in range(boxes)]
    load = [{"gpu": 0.0, "cpu": 0.0} for _ in range(boxes)]

    def models(box: int, lane: str) -> set[str]:
        return {job.key for job in out[box][lane]}

    # A unit, one model on one engine in one place, goes longest first onto the least loaded box. CPU units go first,
    # being the longer; a GPU unit then avoids a box whose CPU lane holds its model, a guard beside the lanes' folders
    for lane in ("cpu", "gpu"):
        mine = [unit for unit in units.values() if unit[0].lane == lane]
        mine.sort(key=lambda unit: (-sum(job.minutes for job in unit), unit[0].key, unit[0].engine, unit[0].where))
        for unit in mine:
            other = "gpu" if lane == "cpu" else "cpu"
            allowed = [box for box in range(boxes) if unit[0].key not in models(box, other)] or list(range(boxes))
            box = min(allowed, key=lambda b: (load[b][lane], b))
            out[box][lane].extend(unit)
            load[box][lane] += sum(job.minutes for job in unit)
    # Stage 1's scores run first in each lane, so a box that meets its cap has them already
    first = [{lane: sorted(jobs, key=lambda job: job.command != "measure") for lane, jobs in b.items()} for b in out]
    return first


def images(mine: dict[str, list[Job]]) -> list[str]:
    return list(dict.fromkeys(f"{job.where}:{job.engine}" for lane in ("gpu", "cpu") for job in mine[lane]))


def prepare_roots(mine: dict[str, list[Job]], base: Path) -> None:
    fields = sorted(COVER.glob("fields-*.json"))
    if not fields:
        raise SystemExit(f"no fields file in {COVER}: the cause search would change no config field")
    for where in {job.where for lane in mine.values() for job in lane}:
        root = base / ROOTS[where]
        if where == "laptop" and not (root / "results" / "hunt" / "ledger.jsonl").exists():
            raise SystemExit(f"the laptop's jobs need its roots archive unpacked into {root}")
        if ROOTS[where] != Path("."):
            # Every root reads the session's own pins and field counts, so no root can differ from the tarball
            (root / PINS).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(PINS, root / PINS)
            (root / COVER).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(fields[-1], root / COVER / fields[-1].name)
        if not field_values(root / COVER):
            raise SystemExit(f"{root / COVER} holds no field values")


def run_lane(session: Session, lane: str, jobs: list[Job], base: Path, outcomes: dict[str, str]) -> None:
    dearest = 0.0
    for job in jobs:
        # A job starts only if the dearest job of this lane so far would still finish below the cap's margin
        if session.spent() + dearest > session.cap - CAP_MARGIN:
            outcomes[job.name] = f"not started at ${session.spent():.2f}: the dearest job so far cost ${dearest:.2f}"
            print(f"{job.name}: {outcomes[job.name]}", flush=True)
            continue
        before = session.spent()
        device = "cpu" if job.where == "laptop" else "cuda"
        env = {"EMBEDPARITY_LANE": lane, ON_BOX: "1", "PYTHONPATH": str(ROOT)}
        args = [job.command, job.key, job.engine, job.where, "--device", device]
        code = run_step(
            session, job.name, args, env, module=HUNT, cwd=base / ROOTS[job.where], cleanup=f"embedparity-{lane}-"
        )
        outcomes[job.name] = "done" if code == 0 else f"exit {code}"
        dearest = max(dearest, session.spent() - before)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--boxes", type=int, required=True)
    parser.add_argument("--box", type=int, required=True)
    parser.add_argument("--images", action="store_true")
    parser.add_argument("--started", type=float)
    parser.add_argument("--rate", type=float)
    parser.add_argument("--cap", type=float)
    args = parser.parse_args()
    pins = hunt_pins()
    jobs = load_plan(args.plan)
    check_plan(jobs, pins)
    if not 0 <= args.box < args.boxes:
        parser.error(f"--box {args.box} is not one of {args.boxes} boxes")
    mine = assign(jobs, args.boxes)[args.box]
    if not mine["gpu"] and not mine["cpu"]:
        parser.error(f"box {args.box} of {args.boxes} has no jobs; rent fewer boxes")
    if args.images:
        print(",".join(images(mine)))
        return
    if args.started is None or args.rate is None or args.cap is None:
        parser.error("a session needs --started, --rate and --cap")
    LOGS.mkdir(exist_ok=True)
    base = Path.cwd()
    lanes = {lane: Session(args.started, args.rate, args.cap) for lane in ("gpu", "cpu") if mine[lane]}
    shown = {lane: [job.name for job in mine[lane]] for lane in lanes}
    print(f"session: box {args.box} of {args.boxes}, ${args.rate:.2f}/h, cap ${args.cap:.2f}", flush=True)
    print(f"jobs: {json.dumps(shown, indent=1)}", flush=True)
    for session in lanes.values():
        threading.Thread(target=heartbeat, args=(session,), daemon=True).start()
    try:
        for item in images(mine):
            where, engine = item.split(":")
            s0(engine, {"engines": pins["where"][where]})
            # s0 writes one file per call; each engine's check is kept under its own name
            shutil.copyfile(RESULTS / "session" / "s0.json", RESULTS / "session" / f"s0-{where}-{engine}.json")
        manifest(RESULTS / "session" / "early-SHA256SUMS")
        if not (GATES / "labse-math.json").exists():
            set_aside(GATES / "labse-math")
            run_step(lanes.get("gpu") or lanes["cpu"], "gate-labse", ["--gate-gpu", "labse"], {})
        if not gate_passed("labse", "math"):
            raise SystemExit("gate G: the CUDA reference did not reproduce LaBSE on this box")
        prepare_roots(mine, base)
        outcomes: dict[str, str] = {}
        threads = [
            threading.Thread(target=run_lane, args=(session, lane, mine[lane], base, outcomes))
            for lane, session in lanes.items()
        ]
        for thread in threads:
            thread.start()
        # The manifest that lets pull.sh end the box waits for both lanes
        for thread in threads:
            thread.join()
        (RESULTS / "session" / "outcomes.json").write_text(json.dumps(outcomes, indent=1), encoding="utf-8")
        print(json.dumps(outcomes, indent=1), flush=True)
        unfinished = {name: how for name, how in outcomes.items() if how != "done"}
        if unfinished:
            raise SystemExit(f"jobs not finished: {unfinished}")
    except BaseException as error:
        record_failure(f"{type(error).__name__}: {error}")
        raise
    manifest(RESULTS / "SHA256SUMS")
    spent = max(session.spent() for session in lanes.values())
    print(f"done: ${spent:.2f}. pull.sh verifies the manifest, then terminates.", flush=True)


if __name__ == "__main__":
    main()

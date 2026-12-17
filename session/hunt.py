from __future__ import annotations

import argparse
import json
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# `python session/hunt.py` puts session/ first on sys.path, and the box venv does not install the package
sys.path.insert(0, str(ROOT))

from embedparity.core.engines import ENGINES  # noqa: E402
from embedparity.hunt.base import hunt_pins  # noqa: E402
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


def run_pairs(session: Session, pairs: list[tuple[str, str]]) -> dict[str, str]:
    outcomes: dict[str, str] = {}
    dearest = 0.0
    for key, engine in pairs:
        name = f"{key}/{engine}"
        # A pair starts only if the dearest pair so far would still finish below the cap's margin
        if session.spent() + dearest > session.cap - CAP_MARGIN:
            outcomes[name] = f"not started at ${session.spent():.2f}: the dearest pair so far cost ${dearest:.2f}"
            print(f"{name}: {outcomes[name]}", flush=True)
            continue
        before = session.spent()
        code = run_step(
            session, f"hunt-{key}-{engine}", ["auto", key, engine, "box", "--device", "cuda"], {}, module=HUNT
        )
        outcomes[name] = "done" if code == 0 else f"exit {code}"
        dearest = max(dearest, session.spent() - before)
    return outcomes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--started", type=float, required=True)
    parser.add_argument("--rate", type=float, required=True)
    parser.add_argument("--cap", type=float, required=True)
    parser.add_argument("--engines", required=True)
    parser.add_argument("--models", required=True)
    args = parser.parse_args()
    pins = hunt_pins()
    box = {"engines": pins["where"]["box"]}
    engines, keys = args.engines.split(","), args.models.split(",")
    unknown = sorted((set(engines) - set(ENGINES)) | (set(keys) - {entry["key"] for entry in pins["models"]}))
    if unknown:
        parser.error(f"not pinned: {unknown}")
    LOGS.mkdir(exist_ok=True)
    session = Session(args.started, args.rate, args.cap)
    print(f"session: hunt {engines} on {keys}, ${args.rate:.2f}/h, cap ${args.cap:.2f}", flush=True)
    threading.Thread(target=heartbeat, args=(session,), daemon=True).start()
    try:
        for engine in engines:
            s0(engine, box)
        manifest(RESULTS / "session" / "early-SHA256SUMS")
        if not (GATES / "labse-math.json").exists():
            set_aside(GATES / "labse-math")
            run_step(session, "gate-labse", ["--gate-gpu", "labse"], {})
        if not gate_passed("labse", "math"):
            raise SystemExit("gate G: the CUDA reference did not reproduce LaBSE on this box")
        outcomes = run_pairs(session, [(key, engine) for key in keys for engine in engines])
        (RESULTS / "session" / "outcomes.json").write_text(json.dumps(outcomes, indent=1), encoding="utf-8")
        print(json.dumps(outcomes, indent=1), flush=True)
        unfinished = {name: how for name, how in outcomes.items() if how != "done"}
        if unfinished:
            raise SystemExit(f"pairs not finished: {unfinished}")
    except BaseException as error:
        record_failure(f"{type(error).__name__}: {error}")
        raise
    manifest(RESULTS / "SHA256SUMS")
    print(f"done: ${session.spent():.2f}. pull.sh verifies the manifest, then terminates.", flush=True)


if __name__ == "__main__":
    main()

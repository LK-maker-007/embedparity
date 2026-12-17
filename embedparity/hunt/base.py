from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from embedparity.core import engines
from embedparity.core.engines import API, EXTRA_BODY, serve
from embedparity.core.machine import free_port, write_json
from embedparity.core.reference import fetch_snapshot
from embedparity.hunt.attack.flags import Config, Flag
from embedparity.hunt.attack.inputs import Probe
from embedparity.hunt.attack.passes import Send, Target, sender
from embedparity.hunt.attack.paths import copy_without_exports
from embedparity.hunt.judge.oracles import OracleResult

ROOT = Path("results") / "hunt"
PINS = Path("results") / "pins" / "hunt.json"
WHERE = ("laptop", "box")


# DESIGN-HUNT 7: the laptop runs CPU images under the 4-CPU, 8 GB cap; the box gives its GPU to each container
LAPTOP_LIMITS = ("--cpuset-cpus", "0-3", "--memory", "8g")
# Both engines claim most of the GPU for their cache pool; the reference needs room beside them for two copies
BOX_ROOM = {"vllm": ("--gpu-memory-utilization", "0.55"), "sglang": ("--mem-fraction-static", "0.55")}
# bfloat16, the GPU default, rounds by as much as tau allows (FINDINGS P15). The hunt runs at the finest type each
# engine serves, where tau separates a fault from rounding, and the other types are paths of their own. SGLang's
# default attention has no float32 kernel; its float16 stays within tau
BOX_DTYPE = {"tei": "float32", "vllm": "float32", "sglang": "float16"}


def hunt_pins() -> dict[str, Any]:
    pins = json.loads(PINS.read_text(encoding="utf-8"))
    for place, engines_here in pins["where"].items():
        for engine, entry in engines_here.items():
            if any("@sha256:" not in ref for ref in entry["images"].values()):
                raise ValueError(f"{PINS}: {place}/{engine} has an image without a digest")
    return pins


def model(pins: dict[str, Any], key: str) -> dict[str, Any]:
    return next(m for m in pins["models"] if m["key"] == key)


def inputs_path(key: str) -> Path:
    return ROOT / "inputs" / f"{key}.json"


def load_probes(key: str) -> list[Probe]:
    payload = json.loads(inputs_path(key).read_text(encoding="utf-8"))
    return [Probe(p["id"], p["family"], p["text"], p["meta"]) for p in payload["probes"]]


def flags_path(where: str, engine: str) -> Path:
    return ROOT / "flags" / f"{where}-{engine}.json"


def config_id(config: Config) -> str:
    if config.changed is None:
        return "default"
    return re.sub(r"[^A-Za-z0-9._=-]", "_", f"{config.changed.lstrip('-')}={config.value}")


def code_record() -> dict[str, str]:
    package = Path(__file__).parents[1]
    files = sorted([*(package / "hunt").rglob("*.py"), *(package / "core").glob("*.py")])
    return {str(f.relative_to(package.parent)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def base_dtype(where: str, engine: str) -> str | None:
    return BOX_DTYPE.get(engine) if where == "box" else None


@contextmanager
def served_engine(
    pins: dict[str, Any],
    entry: dict[str, Any],
    engine: str,
    where: str,
    out: Path,
    config: Config,
    model_dir: Path | None = None,
) -> Iterator[engines.Served]:
    if where == "laptop":
        engines.RUN_ARGS, engines.LIMIT_ARGS = (), LAPTOP_LIMITS
    dtype = base_dtype(where, engine)
    room = (*BOX_ROOM.get(engine, ()), *(("--dtype", dtype) if dtype else ())) if where == "box" else ()
    snapshot = fetch_snapshot(entry["name"], entry["revision"])
    with serve(
        engine,
        {"engines": {engine: pins["where"][where][engine]}},
        entry["key"],
        entry["name"],
        entry["revision"],
        snapshot,
        out,
        free_port(),
        (*room, *config.args),
        config.env,
        model_dir=model_dir,
    ) as served:
        yield served


def api_senders(engine: str, base_url: str, served_model: str, width: int) -> dict[str, Send]:
    extra = EXTRA_BODY.get(engine, {})

    def make(api: str, body: dict[str, Any]) -> Send:
        return sender(Target(engine, base_url, api, served_model, {**extra, **body}))

    # DESIGN-HUNT 4: D on the engine's own route at half the width; E on the OpenAI route all five serve
    return {
        "dimensions": make(API[engine], {"dimensions": width // 2}),
        "float": make("openai", {"encoding_format": "float"}),
        "base64": make("openai", {"encoding_format": "base64"}),
    }


def saved_flags(where: str, engine: str, group: str) -> list[Flag]:
    saved = json.loads(flags_path(where, engine).read_text(encoding="utf-8"))[group]
    return [
        Flag(engine, f["name"], f["kind"], tuple(f["choices"]), f["default"], f["help"], f["negative"]) for f in saved
    ]


def folder(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9._=-]", "_", key)


def unfinished(output: Path, marker: Path) -> bool:
    if marker.exists():
        return False
    if output.exists():
        # A stage cut off half way leaves files no later stage may read as a result; they are kept, out of the way
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        aside = ROOT / "interrupted" / stamp / output.relative_to(ROOT)
        aside.parent.mkdir(parents=True, exist_ok=True)
        output.rename(aside)
        print(f"moved a half-finished {output} to {aside}", flush=True)
    return True


def local_copy(key: str, snapshot: Path) -> Path:
    return copy_without_exports(snapshot, engines.DATA / "local" / f"{key}-without-exports")


def run_limits(gpu: bool) -> tuple[str, ...]:
    return ("--gpus", "all") if gpu else LAPTOP_LIMITS


def save_oracles(path: Path, oracles: dict[str, Any]) -> None:
    payload = {
        name: {
            "failing": list(result.failing),
            "checked": list(result.checked),
            "values": [None if not np.isfinite(v) else float(v) for v in np.asarray(result.values, dtype=float)],
            "detail": result.detail,
        }
        for name, result in oracles.items()
    }
    write_json(path, payload)


def load_pass(where: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    return np.load(where / f"{name}.npy"), np.load(where / f"{name}-status.npy")


def run_dir(key: str, engine: str, where: str, index: int) -> tuple[Path, Config]:
    config = Config(**json.loads(flags_path(where, engine).read_text(encoding="utf-8"))["configs"][index])
    return ROOT / "runs" / where / key / engine / config_id(config), config


def load_oracles(path: Path) -> dict[str, OracleResult]:
    saved = json.loads(path.read_text(encoding="utf-8"))
    return {
        name: OracleResult(
            name,
            tuple(entry["failing"]),
            np.asarray([np.nan if v is None else v for v in entry["values"]], dtype=float),
            entry["detail"],
            tuple(entry["checked"]),
        )
        for name, entry in saved.items()
    }

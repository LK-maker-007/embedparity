from __future__ import annotations

import json
import os
import re
import shutil
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from embedparity.core.gate import TAU
from embedparity.hunt.attack.client import ROUTES, Route, embed_route
from embedparity.hunt.attack.flags import Config, Flag, config_for, help_text
from embedparity.hunt.attack.inputs import Probe
from embedparity.hunt.attack.passes import PassResult, Send, alone, batched, plan
from embedparity.hunt.judge.oracles import OracleResult, agree, norms, reference, rounding_tau, sanity

# DESIGN-HUNT 14.1: switches are boolean flags about caching or chunking; exports are optional model files
SWITCH = re.compile(r"\b(cache|prefix|chunk)", re.IGNORECASE)
# Parts no embedding model here has: every such switch costs a server start and can change nothing (FINDINGS P8)
ELSEWHERE = re.compile(
    r"mamba|ssm|disaggregat|dsa|mla|swa|sliding|hybrid|shard|nccl|indexer|lmcache|weight|\bmis\b|fp4", re.IGNORECASE
)
DTYPE = "--dtype"
SAME_DTYPE = {"half": "float16", "float": "float32", "auto": "the default"}
EXPORTS = ("onnx/", "openvino/")
FILE_PATHS = ("tei",)


@dataclass(frozen=True)
class PathSpec:
    axis: str
    name: str
    config: Config
    route: Route
    request: dict[str, Any] = field(default_factory=dict)
    files: str = "hub"

    @property
    def key(self) -> str:
        return f"{self.axis}:{self.name}"


def discover(engine: str, flags: Sequence[Flag], repo_files: Sequence[str]) -> list[PathSpec]:
    routes = ROUTES[engine]
    out = [PathSpec("default", "default", Config(engine), routes[0])]
    out += [PathSpec("route", route.path, Config(engine), route) for route in routes[1:]]
    for flag in flags:
        if flag.kind == "bool" and SWITCH.search(help_text(flag)) and not ELSEWHERE.search(flag.name):
            config = config_for(flag, "on")
            if config is not None:
                out.append(PathSpec("switch", f"{flag.name}={config.value}", config, routes[0]))
        elif flag.kind == "choice" and flag.name == DTYPE:
            for value in flag.choices:
                if value != flag.default and value not in SAME_DTYPE:
                    out.append(PathSpec("precision", f"{flag.name}={value}", config_for(flag, value), routes[0]))
    exports = sorted({e for e in EXPORTS if any(f.startswith(e) for f in repo_files)})
    if exports and engine in FILE_PATHS:
        name = "without " + " ".join(e.rstrip("/") for e in exports)
        out.append(PathSpec("files", name, Config(engine), routes[0], files="without-exports"))
    return out


def copy_without_exports(snapshot: Path, dest: Path) -> Path:
    if dest.exists():
        return dest
    # Snapshot files link into the cache's blobs, which a container cannot follow, so the copy dereferences them
    ignored = shutil.ignore_patterns(*(e.rstrip("/") for e in EXPORTS))
    return atomic_copy(snapshot, dest, ignored)


def atomic_copy(source: Path, dest: Path, ignore=None, fill: Callable[[Path], None] | None = None) -> Path:
    # Built aside and renamed in one step, so another process never reads a half-made copy; the first rename wins
    staging = dest.with_name(f"{dest.name}.partial-{os.getpid()}-{threading.get_ident()}")
    shutil.rmtree(staging, ignore_errors=True)
    shutil.copytree(source, staging, symlinks=False, ignore=ignore)
    if fill is not None:
        fill(staging)
    try:
        staging.rename(dest)
    except OSError:
        if not dest.exists():
            raise
        shutil.rmtree(staging)
    return dest


def route_sender(base_url: str, route: Route, served_model: str, extra: Mapping[str, Any]) -> Send:
    def send(texts: Sequence[str]):
        return embed_route(base_url, route, served_model, texts, extra)

    return send


def run_path(send: Send, probes: Sequence[Probe], out: Path, seed: int, default: bool) -> dict[str, PassResult]:
    out.mkdir(parents=True, exist_ok=True)
    layout = plan(probes, seed)
    results = {"served": batched("served", send, probes, layout["served"])}
    if default:
        # The default's repeat tells the dtype test whether the default itself is bit-stable (DESIGN-HUNT 14.9)
        results["repeat"] = batched("repeat", send, probes, layout["served"])
    results["alone"] = alone("alone", send, probes, layout["alone"])
    for name, result in results.items():
        np.save(out / f"{name}.npy", result.vectors)
        np.save(out / f"{name}-status.npy", result.status)
        (out / f"{name}.json").write_text(json.dumps({"seconds": result.seconds, **result.detail}), encoding="utf-8")
    return results


def _sane(result: PassResult, ids: Sequence[str], width: int) -> tuple[OracleResult, np.ndarray]:
    accepted = np.flatnonzero(result.accepted)
    vectors = result.vectors[accepted] if result.vectors.shape[1] else np.zeros((len(accepted), 0))
    check = sanity(vectors, [ids[i] for i in accepted], width)
    usable = np.zeros(len(ids), dtype=bool)
    usable[accepted] = check.values == 0
    return check, usable


def compare_paths(
    results: Mapping[str, Mapping[str, PassResult]],
    specs: Sequence[PathSpec],
    probes: Sequence[Probe],
    ref: np.ndarray,
    floor: np.ndarray,
    tau: float = TAU,
) -> dict[str, OracleResult]:
    ids = [p.id for p in probes]
    width = ref.shape[1]
    out: dict[str, OracleResult] = {}
    usable: dict[tuple[str, str], np.ndarray] = {}
    for spec in specs:
        for name, result in results.get(spec.key, {}).items():
            check, usable[spec.key, name] = _sane(result, ids, width)
            out[f"S7/{spec.key}/{name}"] = check
    for spec in specs:
        if spec.key not in results:
            continue
        served = results[spec.key]["served"]
        index = np.flatnonzero(usable[spec.key, "served"])
        chosen = [ids[i] for i in index]
        if served.vectors.shape[1] != width:
            out[f"R/{spec.key}"] = OracleResult("R", (), np.zeros(0), {"not_applicable": "wrong width"})
        else:
            vectors = served.vectors[index]
            here = rounding_tau(vectors, ref[index]) if spec.axis == "precision" else tau
            out[f"R/{spec.key}"] = reference(vectors, ref[index], floor[index], chosen, here)
            out[f"N/{spec.key}"] = norms(vectors, ref[index], chosen)
        # Precision paths differ from float32 by design; R and section 4's precision reference judge them
        if spec.axis in ("default", "precision") or "default:default" not in results:
            continue
        for name in ("served", "alone"):
            both = usable["default:default", name] & usable[spec.key, name]
            index = np.flatnonzero(both)
            left, right = results["default:default"][name].vectors, results[spec.key][name].vectors
            if not len(index) or left.shape[1] != right.shape[1]:
                out[f"P/{spec.key}/{name}"] = OracleResult("P", (), np.zeros(0), {"not_applicable": "nothing usable"})
                continue
            out[f"P/{spec.key}/{name}"] = agree("P", left[index], right[index], [ids[i] for i in index], tau)
    return out

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import list_repo_files
from transformers import AutoTokenizer

from embedparity import engines
from embedparity.calibrate import _download_held_out, _free_port, _write_json, machine_record
from embedparity.engines import API, ENGINES, EXTRA_BODY, EngineStartError, serve
from embedparity.hunt.applied import CONTEXT_OPTION, NORMALIZE_OFF, effect, reported_check, reported_value
from embedparity.hunt.client import ROUTES, tokenize
from embedparity.hunt.evaluate import evaluate, findings, summary
from embedparity.hunt.flags import Config, Flag, configs, control, parse_help, select
from embedparity.hunt.flags import summary as flag_summary
from embedparity.hunt.inputs import Probe, generate
from embedparity.hunt.mutate import run_rounds
from embedparity.hunt.oracles import OracleResult, reference
from embedparity.hunt.passes import SEED, Send, Target, alone, batched, plan, run_all, sender, statuses
from embedparity.hunt.paths import compare_paths, copy_without_exports, discover, route_sender, run_path
from embedparity.hunt.traces import search as search_traces
from embedparity.hunt.triage import REPOS, Signature, queries, record, search
from embedparity.reference import encode_reference, fetch_snapshot, load_reference_model
from embedparity.study import PINS as PHASE3_PINS
from embedparity.study import _registry_digest, load_pins

ROOT = Path("results") / "hunt"
PINS = Path("results") / "pins" / "hunt.json"
WHERE = ("laptop", "box")
IMAGES = {
    "laptop": {
        "tei": {"serve": "ghcr.io/huggingface/text-embeddings-inference:cpu-1.10.1"},
        "ollama": {"serve": "docker.io/ollama/ollama:0.40.22"},
        "llamacpp": {
            "serve": "ghcr.io/ggml-org/llama.cpp:server-v1.2.0",
            "convert": "ghcr.io/ggml-org/llama.cpp:full-v1.2.0",
        },
    },
    "box": {
        "tei": {"serve": "ghcr.io/huggingface/text-embeddings-inference:89-1.10.1"},
        "vllm": {"serve": "docker.io/vllm/vllm-openai:v0.35.0"},
        "sglang": {"serve": "docker.io/lmsysorg/sglang:v1.0.0"},
        "ollama": {"serve": "docker.io/ollama/ollama:0.40.22"},
        "llamacpp": {
            "serve": "ghcr.io/ggml-org/llama.cpp:server-cuda-v1.2.0",
            "convert": "ghcr.io/ggml-org/llama.cpp:full-cuda-v1.2.0",
        },
    },
}
# DESIGN-HUNT 7: the laptop runs CPU images under the 4-CPU, 8 GB cap; the box gives its GPU to each container
LAPTOP_LIMITS = ("--cpuset-cpus", "0-3", "--memory", "8g")


def build_pins() -> dict[str, Any]:
    phase3 = load_pins(PHASE3_PINS)
    where = {}
    for place, engines_here in IMAGES.items():
        where[place] = {
            engine: {"images": {role: f"{tag}@{_registry_digest(tag)}" for role, tag in tags.items()}}
            for engine, tags in engines_here.items()
        }
        if "ollama" in where[place]:
            where[place]["ollama"]["library"] = phase3["engines"]["ollama"]["library"]
    return {
        "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "phase3_pins_sha256": hashlib.sha256(PHASE3_PINS.read_bytes()).hexdigest(),
        "models": phase3["models"],
        "where": where,
    }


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


def make_inputs(key: str) -> None:
    entry = model(hunt_pins(), key)
    tokenizer = AutoTokenizer.from_pretrained(entry["name"], revision=entry["revision"])
    probes = generate(tokenizer, entry["token_limit"], _download_held_out())
    payload = {"model": entry["name"], "revision": entry["revision"], "probes": [asdict(p) for p in probes]}
    text = json.dumps(payload, ensure_ascii=False)
    path = inputs_path(key)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    families: dict[str, int] = {}
    for probe in probes:
        families[probe.family] = families.get(probe.family, 0) + 1
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    print(json.dumps({"key": key, "probes": len(probes), "families": families, "sha256": sha}), flush=True)


def make_reference(key: str, device: str) -> None:
    entry = model(hunt_pins(), key)
    out = ROOT / "reference" / f"{key}.npz"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    probes = load_probes(key)
    texts = [p.text for p in probes]
    snapshot = fetch_snapshot(entry["name"], entry["revision"])
    reference_model = load_reference_model(snapshot, device=device)
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot))
    limit = entry["token_limit"]
    ids = [tokenizer(t, add_special_tokens=True)["input_ids"] for t in texts]
    counts = [
        len(tokenizer(t, add_special_tokens=True, truncation=True, max_length=limit)["input_ids"]) for t in texts
    ]
    arrays = {
        "ref": encode_reference(reference_model, texts, 1),
        "floor": encode_reference(reference_model, texts, 32),
        "counts": np.asarray(counts, dtype=np.int64),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **arrays)
    _write_json(out.with_suffix(".ids.json"), ids)
    _write_json(
        out.with_suffix(".json"), {"model": entry["name"], "revision": entry["revision"], "machine": machine_record()}
    )
    print(json.dumps({"key": key, "shape": list(arrays["ref"].shape), "out": str(out)}), flush=True)


def flags_path(where: str, engine: str) -> Path:
    return ROOT / "flags" / f"{where}-{engine}.json"


def make_flags(where: str, engine: str, help_file: Path) -> None:
    text = help_file.read_text(encoding="utf-8")
    parsed, unparsed = parse_help(engine, text)
    preserving, changing = select(parsed)
    built = configs(engine, preserving)
    path = flags_path(where, engine)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "help_file": str(help_file),
        "help_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "unparsed": unparsed,
        "preserving": flag_summary(preserving),
        "changing": flag_summary(changing),
        "configs": [asdict(c) for c in built],
    }
    _write_json(path, payload)
    print(
        json.dumps({"engine": engine, "preserving": len(preserving), "changing": len(changing), "configs": len(built)})
    )


def config_id(config: Config) -> str:
    if config.changed is None:
        return "default"
    return re.sub(r"[^A-Za-z0-9._=-]", "_", f"{config.changed.lstrip('-')}={config.value}")


def code_record() -> dict[str, str]:
    files = sorted(Path("embedparity/hunt").glob("*.py")) + [Path("embedparity/engines.py")]
    return {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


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
    _write_json(path, payload)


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
    snapshot = fetch_snapshot(entry["name"], entry["revision"])
    with serve(
        engine,
        {"engines": {engine: pins["where"][where][engine]}},
        entry["key"],
        entry["name"],
        entry["revision"],
        snapshot,
        out,
        _free_port(),
        config.args,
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


def run(key: str, engine: str, where: str, index: int) -> None:
    pins = hunt_pins()
    entry = model(pins, key)
    out, config = run_dir(key, engine, where, index)
    if out.exists():
        raise FileExistsError(f"Refusing to reuse {out}")
    out.mkdir(parents=True)
    probes = load_probes(key)
    arrays = np.load(ROOT / "reference" / f"{key}.npz")
    ref_ids = json.loads((ROOT / "reference" / f"{key}.ids.json").read_text(encoding="utf-8"))
    limit = entry["token_limit"]
    record: dict[str, Any] = {
        "model": key,
        "name": entry["name"],
        "revision": entry["revision"],
        "engine": engine,
        "where": where,
        "images": pins["where"][where][engine]["images"],
        "config": asdict(config),
        "machine": machine_record(),
        "code": code_record(),
    }
    started = time.time()
    try:
        with served_engine(pins, entry, engine, where, out, config) as served:
            record["settings"] = served.settings
            target = Target(engine, served.base_url, API[engine], served.served_model, EXTRA_BODY.get(engine, {}))
            api = api_senders(engine, served.base_url, served.served_model, int(arrays["ref"].shape[1]))
            results = run_all(sender(target), probes, out / "passes", api=api)
            engine_ids = [
                tokenize(served.base_url, engine, p.text) if len(ids) <= limit else None
                for p, ids in zip(probes, ref_ids, strict=True)
            ]
    except EngineStartError as error:
        record.update(status="config rejected", detail=str(error), seconds=time.time() - started)
        _write_json(out / "run.json", record)
        print(json.dumps({k: record[k] for k in ("model", "engine", "where", "status")}), flush=True)
        return
    have_ids = any(ids is not None for ids in engine_ids)
    oracles = evaluate(
        results,
        probes,
        arrays["ref"],
        arrays["floor"],
        int(arrays["ref"].shape[1]),
        engine_ids if have_ids else None,
        ref_ids if have_ids else None,
        arrays["counts"].tolist(),
    )
    save_oracles(out / "oracles.json", oracles)
    record.update(
        status="ok",
        statuses=statuses(results),
        oracles=summary(oracles),
        findings=findings(oracles),
        seconds=time.time() - started,
    )
    _write_json(out / "run.json", record)
    print(
        json.dumps(
            {
                "model": key,
                "engine": engine,
                "config": config_id(config),
                "findings": {name: len(failing) for name, failing in record["findings"].items()},
            },
            default=float,
        ),
        flush=True,
    )


def own_pooling(snapshot: Path) -> str:
    modes = json.loads((snapshot / "1_Pooling" / "config.json").read_text(encoding="utf-8"))
    names = {"pooling_mode_cls_token": "cls", "pooling_mode_mean_tokens": "mean", "pooling_mode_lasttoken": "last"}
    return next((name for field, name in names.items() if modes.get(field)), "other")


def run_control(key: str, engine: str, where: str, attempt: int = 1, also: tuple[str, ...] = ()) -> None:
    pins = hunt_pins()
    entry = model(pins, key)
    probes = load_probes(key)
    arrays = np.load(ROOT / "reference" / f"{key}.npz")
    ref_ids = json.loads((ROOT / "reference" / f"{key}.ids.json").read_text(encoding="utf-8"))
    own = own_pooling(fetch_snapshot(entry["name"], entry["revision"]))
    cut = entry["token_limit"] // 4
    body: dict[str, Any] = {}
    if engine == "ollama":
        # DESIGN-HUNT 9: Ollama has no pooling flag, so a context below the long inputs is its control
        config, body = Config(engine, changed="options.num_ctx", value=str(cut)), {"options": {"num_ctx": cut}}
    else:
        saved = json.loads(flags_path(where, engine).read_text(encoding="utf-8"))["changing"]
        flags = [
            Flag(engine, f["name"], f["kind"], tuple(f["choices"]), f["default"], f["help"], f["negative"])
            for f in saved
        ]
        found = control(engine, flags, own)
        if found is None:
            raise ValueError(
                f"{engine} lists no pooling flag with choices: DESIGN-HUNT 9 is amended before its control"
            )
        config = found
    # DESIGN-HUNT 8b step 4: one more factor at a time, named in the folder, to narrow a cause
    for item in also:
        name, value = item.split("=", 1)
        config = Config(engine, (*config.args, f"--{name}", value), config.env, config.changed, config.value)
    # DESIGN-HUNT 8b: repeats on fresh servers go beside the first, so 2 of 3 can be read from disk
    suffix = "".join(f"+{item}" for item in also) + ("" if attempt == 1 else f"-attempt-{attempt}")
    out = ROOT / "runs" / where / key / engine / f"control-{config_id(config)}{suffix}"
    if out.exists():
        raise FileExistsError(f"Refusing to reuse {out}")
    out.mkdir(parents=True)
    record: dict[str, Any] = {"model": key, "engine": engine, "where": where, "own_pooling": own}
    record.update(config=asdict(config), body=body, images=pins["where"][where][engine]["images"], code=code_record())
    started = time.time()
    try:
        with served_engine(pins, entry, engine, where, out, config) as served:
            record["settings"] = served.settings
            extra = {**EXTRA_BODY.get(engine, {}), **body}
            target = Target(engine, served.base_url, API[engine], served.served_model, extra)
            result = batched("served", sender(target), probes, plan(probes, SEED)["served"])
    except EngineStartError as error:
        record.update(status="config rejected", detail=str(error), fired=False, seconds=time.time() - started)
        _write_json(out / "control.json", record)
        print(json.dumps({k: record[k] for k in ("model", "engine", "status", "fired")}), flush=True)
        return
    np.save(out / "served.npy", result.vectors)
    np.save(out / "served-status.npy", result.status)
    index = np.flatnonzero(result.accepted)
    if engine == "ollama":
        index = np.asarray([i for i in index if len(ref_ids[i]) > cut], dtype=np.int64)
    ids = [probes[i].id for i in index]
    oracle = reference(result.vectors[index], arrays["ref"][index], arrays["floor"][index], ids)
    checked = len(index) - oracle.detail["d_ref"]
    # It fires when R fails on more than half the inputs it checks (DESIGN-HUNT 9)
    fired = checked > 0 and len(oracle.failing) > checked / 2
    record.update(
        status="ok",
        checked=checked,
        failing=len(oracle.failing),
        fired=bool(fired),
        R=oracle.detail,
        seconds=time.time() - started,
    )
    _write_json(out / "control.json", record)
    print(json.dumps({k: record[k] for k in ("model", "engine", "checked", "failing", "fired")}), flush=True)


def saved_flags(where: str, engine: str, group: str) -> list[Flag]:
    saved = json.loads(flags_path(where, engine).read_text(encoding="utf-8"))[group]
    return [
        Flag(engine, f["name"], f["kind"], tuple(f["choices"]), f["default"], f["help"], f["negative"]) for f in saved
    ]


def folder(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9._=-]", "_", key)


def load_pass(where: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    return np.load(where / f"{name}.npy"), np.load(where / f"{name}-status.npy")


def run_paths(key: str, engine: str, where: str) -> None:
    pins = hunt_pins()
    entry = model(pins, key)
    out = ROOT / "paths" / where / key / engine
    if out.exists():
        raise FileExistsError(f"Refusing to reuse {out}")
    out.mkdir(parents=True)
    probes = load_probes(key)
    arrays = np.load(ROOT / "reference" / f"{key}.npz")
    repo_files = list_repo_files(entry["name"], revision=entry["revision"])
    specs = discover(engine, saved_flags(where, engine, "preserving"), repo_files)
    # Every path is on disk before any request (DESIGN-HUNT 2 rule 3)
    _write_json(out / "paths.json", {"repo_files": repo_files, "paths": [asdict(spec) for spec in specs]})
    snapshot = fetch_snapshot(entry["name"], entry["revision"])
    results: dict[str, dict[str, Any]] = {}
    records: dict[str, Any] = {}
    started = time.time()
    for spec in specs:
        local = None
        if spec.files != "hub":
            local = copy_without_exports(snapshot, engines.DATA / "local" / f"{key}-without-exports")
        path_out = out / folder(spec.key)
        print(f"path {spec.key}", flush=True)
        try:
            with served_engine(pins, entry, engine, where, path_out, spec.config, model_dir=local) as served:
                extra = {**EXTRA_BODY.get(engine, {}), **spec.request}
                send = route_sender(served.base_url, spec.route, served.served_model, extra)
                results[spec.key] = run_path(send, probes, path_out, SEED, spec.axis == "default")
                records[spec.key] = {"status": "ok", "settings": served.settings}
        except EngineStartError as error:
            records[spec.key] = {"status": "path rejected", "detail": str(error)}
            continue
        codes = statuses(results[spec.key])
        records[spec.key]["statuses"] = codes
        if set(codes["served"]) == {"404"}:
            records[spec.key]["status"] = "route absent"
            del results[spec.key]
    oracles = compare_paths(results, specs, probes, arrays["ref"], arrays["floor"])
    ids = [p.id for p in probes]
    default = results.get("default:default")
    for spec in specs:
        if records[spec.key]["status"] != "ok" or spec.axis not in ("switch", "precision"):
            continue
        oracles[f"A-reported/{spec.key}"] = reported_check(spec.config, records[spec.key]["settings"])
        # A dtype the default already reports is the default; only another dtype must change the bits
        _, default_value = reported_value(spec.config, records["default:default"]["settings"])
        if spec.axis == "precision" and default is not None and str(default_value).lower() != spec.config.value:
            both = default["served"].accepted & results[spec.key]["served"].accepted
            index = np.flatnonzero(both)
            oracles[f"A-effect/{spec.key}"] = effect(
                "dtype",
                spec.config.changed,
                default["served"].vectors[index],
                results[spec.key]["served"].vectors[index],
                [ids[i] for i in index],
                default["repeat"].vectors[index],
            )
    save_oracles(out / "oracles.json", oracles)
    record = {
        "model": key,
        "engine": engine,
        "where": where,
        "images": pins["where"][where][engine]["images"],
        "revision": entry["revision"],
        "machine": machine_record(),
        "code": code_record(),
        "paths": records,
        "oracles": summary(oracles),
        "findings": findings(oracles),
        "seconds": time.time() - started,
    }
    _write_json(out / "run.json", record)
    print(json.dumps({"model": key, "engine": engine, "findings": {k: len(v) for k, v in record["findings"].items()}}))


def run_applied(key: str, engine: str, where: str, without_exports: bool = False) -> None:
    pins = hunt_pins()
    entry = model(pins, key)
    paths_out = ROOT / "paths" / where / key / engine
    out = ROOT / "applied" / where / key / (f"{engine}-without-exports" if without_exports else engine)
    default_dir = paths_out / folder("default:default")
    local = None
    if without_exports:
        # One factor at a time (DESIGN-HUNT 8b): the same settings on the other backend, against that backend's path
        specs = json.loads((paths_out / "paths.json").read_text(encoding="utf-8"))["paths"]
        files = next(spec for spec in specs if spec["axis"] == "files")
        default_dir = paths_out / folder(f"files:{files['name']}")
        snapshot = fetch_snapshot(entry["name"], entry["revision"])
        local = copy_without_exports(snapshot, engines.DATA / "local" / f"{key}-without-exports")
    if out.exists():
        raise FileExistsError(f"Refusing to reuse {out}")
    if not default_dir.exists():
        raise FileNotFoundError(f"{default_dir}: run the paths command first, its default path is the baseline")
    out.mkdir(parents=True)
    probes = load_probes(key)
    ref_ids = json.loads((ROOT / "reference" / f"{key}.ids.json").read_text(encoding="utf-8"))
    ids = [p.id for p in probes]
    limit = entry["token_limit"] // 4
    own = own_pooling(fetch_snapshot(entry["name"], entry["revision"]))
    # DESIGN-HUNT 14.2: one setting per class, each against the default path's served pass
    cases: list[tuple[str, Config, dict[str, Any]]] = []
    pooling = control(engine, saved_flags(where, engine, "changing"), own)
    if pooling is not None:
        cases.append(("pooling", pooling, {}))
    context = next(
        (f for f in saved_flags(where, engine, "preserving") if f.kind == "int" and re.search(r"ctx|context", f.name)),
        None,
    )
    if context is not None:
        cases.append(("context", Config(engine, (context.name, str(limit)), {}, context.name, str(limit)), {}))
    elif engine in CONTEXT_OPTION:
        option = CONTEXT_OPTION[engine]
        cases.append(
            ("context", Config(engine, changed=f"options.{option}", value=str(limit)), {"options": {option: limit}})
        )
    if engine in NORMALIZE_OFF:
        field = next(iter(NORMALIZE_OFF[engine]))
        cases.append(("normalisation", Config(engine, changed=field, value="off"), NORMALIZE_OFF[engine]))
    default_vectors, default_status = load_pass(default_dir, "served")
    layout = plan(probes, SEED)
    oracles: dict[str, OracleResult] = {}
    records: dict[str, Any] = {}
    started = time.time()
    for kind, config, request in cases:
        name = f"{kind}:{config.changed}={config.value}"
        case_out = out / folder(name)
        print(f"applied {name}", flush=True)
        try:
            with served_engine(pins, entry, engine, where, case_out, config, model_dir=local) as served:
                extra = {**EXTRA_BODY.get(engine, {}), **request}
                send = route_sender(served.base_url, ROUTES[engine][0], served.served_model, extra)
                result = batched("served", send, probes, layout["served"])
                settings = served.settings
        except EngineStartError as error:
            records[name] = {"status": "setting rejected", "detail": str(error)}
            continue
        np.save(case_out / "served.npy", result.vectors)
        np.save(case_out / "served-status.npy", result.status)
        records[name] = {"status": "ok", "statuses": statuses({"served": result})["served"], "settings": settings}
        if config.args:
            oracles[f"A-reported/{name}"] = reported_check(config, settings)
        both = (default_status == 200) & result.accepted
        if kind == "context":
            both &= np.asarray([len(r) > limit for r in ref_ids])
        index = np.flatnonzero(both)
        if result.vectors.shape[1] != default_vectors.shape[1]:
            continue
        oracles[f"A-effect/{name}"] = effect(
            kind, config.changed, default_vectors[index], result.vectors[index], [ids[i] for i in index]
        )
    save_oracles(out / "oracles.json", oracles)
    record = {
        "model": key,
        "engine": engine,
        "where": where,
        "images": pins["where"][where][engine]["images"],
        "revision": entry["revision"],
        "machine": machine_record(),
        "code": code_record(),
        "without_exports": without_exports,
        "cases": records,
        "oracles": summary(oracles),
        "findings": findings(oracles),
        "seconds": time.time() - started,
    }
    _write_json(out / "run.json", record)
    print(json.dumps({"model": key, "engine": engine, "findings": {k: len(v) for k, v in record["findings"].items()}}))


def run_traces(key: str, engine: str, where: str) -> None:
    pins = hunt_pins()
    entry = model(pins, key)
    out = ROOT / "traces" / where / key / engine
    if out.exists():
        raise FileExistsError(f"Refusing to reuse {out}")
    out.mkdir(parents=True)
    probes = load_probes(key)
    started = time.time()
    with served_engine(pins, entry, engine, where, out, Config(engine)) as served:
        extra = EXTRA_BODY.get(engine, {})
        route = ROUTES[engine][0]
        send = route_sender(served.base_url, route, served.served_model, extra)
        # Each request's solo vector comes from the same server, alone and idle (DESIGN-HUNT 14.3)
        solo = alone("alone", send, probes, plan(probes, SEED)["alone"])
        np.save(out / "alone.npy", solo.vectors)
        result = search_traces(served.base_url, route, served.served_model, probes, solo.vectors, out, extra)
    record = {
        "model": key,
        "engine": engine,
        "where": where,
        "images": pins["where"][where][engine]["images"],
        "revision": entry["revision"],
        "machine": machine_record(),
        "code": code_record(),
        "search": result,
        "seconds": time.time() - started,
    }
    _write_json(out / "run.json", record)
    print(json.dumps({"model": key, "engine": engine, **result}), flush=True)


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


def run_mutation(key: str, engine: str, where: str, index: int, rounds: int, device: str) -> None:
    pins = hunt_pins()
    entry = model(pins, key)
    base, config = run_dir(key, engine, where, index)
    out = base / "mutation"
    if out.exists():
        raise FileExistsError(f"Refusing to reuse {out}")
    probes = load_probes(key)
    oracles = load_oracles(base / "oracles.json")
    snapshot = fetch_snapshot(entry["name"], entry["revision"])
    reference_model = load_reference_model(snapshot, device=device)
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot))
    width = int(np.load(ROOT / "reference" / f"{key}.npz")["ref"].shape[1])

    def reference(texts):
        return encode_reference(reference_model, texts, 1), encode_reference(reference_model, texts, 32)

    natural = [p.text for p in probes if p.family == "natural"]
    with served_engine(pins, entry, engine, where, out, config) as served:
        target = Target(engine, served.base_url, API[engine], served.served_model, EXTRA_BODY.get(engine, {}))
        history = run_rounds(sender(target), probes, oracles, reference, width, tokenizer, natural, out, rounds)
    _write_json(out / "history.json", {"code": code_record(), "rounds": history})


def run_triage(key: str, engine: str, where: str, index: int) -> None:
    base, config = run_dir(key, engine, where, index)
    record_path = base / "run.json"
    run_record = json.loads(record_path.read_text(encoding="utf-8"))
    found = run_record.get("findings", {})
    probes = {p.id: p for p in load_probes(key)}
    entry = model(hunt_pins(), key)
    architecture = json.loads(
        (fetch_snapshot(entry["name"], entry["revision"]) / "config.json").read_text(encoding="utf-8")
    )["architectures"][0]
    out = base / "triage"
    out.mkdir(exist_ok=True)
    for oracle, failing in found.items():
        families = sorted({probes[pid].family for pid in failing if pid in probes})
        signature = Signature(
            engine, oracle, config.changed, families[0] if len(families) == 1 else None, architecture, entry["name"]
        )
        candidates = search(REPOS[engine], queries(signature))
        _write_json(out / f"{oracle.replace('/', '_')}.json", {**record(signature, candidates), "failing": failing})
        print(json.dumps({"oracle": oracle, "failing": len(failing), "candidates": len(candidates)}), flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="embedparity.hunt")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("pin")
    commands.add_parser("inputs").add_argument("key")
    reference = commands.add_parser("reference")
    reference.add_argument("key")
    reference.add_argument("--device", default="cpu")
    flags = commands.add_parser("flags")
    flags.add_argument("where", choices=WHERE)
    flags.add_argument("engine", choices=ENGINES)
    flags.add_argument("help_file", type=Path)
    runner = commands.add_parser("run")
    runner.add_argument("key")
    runner.add_argument("engine", choices=ENGINES)
    runner.add_argument("where", choices=WHERE)
    runner.add_argument("--config", type=int, default=0)
    for name in ("mutate", "triage", "control", "paths", "applied", "traces"):
        command = commands.add_parser(name)
        command.add_argument("key")
        command.add_argument("engine", choices=ENGINES)
        command.add_argument("where", choices=WHERE)
        if name in ("mutate", "triage"):
            command.add_argument("--config", type=int, default=0)
        if name == "applied":
            command.add_argument("--without-exports", action="store_true")
        if name == "control":
            command.add_argument("--attempt", type=int, default=1)
            command.add_argument("--also", action="append", default=[])
        if name == "mutate":
            command.add_argument("--rounds", type=int, default=5)
            command.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if args.command == "pin":
        if PINS.exists():
            raise FileExistsError(f"Refusing to overwrite {PINS}")
        pins = build_pins()
        _write_json(PINS, pins)
        print(json.dumps(pins["where"], indent=1), flush=True)
    elif args.command == "inputs":
        make_inputs(args.key)
    elif args.command == "reference":
        make_reference(args.key, args.device)
    elif args.command == "flags":
        make_flags(args.where, args.engine, args.help_file)
    elif args.command == "mutate":
        run_mutation(args.key, args.engine, args.where, args.config, args.rounds, args.device)
    elif args.command == "paths":
        run_paths(args.key, args.engine, args.where)
    elif args.command == "applied":
        run_applied(args.key, args.engine, args.where, args.without_exports)
    elif args.command == "traces":
        run_traces(args.key, args.engine, args.where)
    elif args.command == "control":
        run_control(args.key, args.engine, args.where, args.attempt, tuple(args.also))
    elif args.command == "triage":
        run_triage(args.key, args.engine, args.where, args.config)
    else:
        run(args.key, args.engine, args.where, args.config)


if __name__ == "__main__":
    main()

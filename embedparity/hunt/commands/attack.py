from __future__ import annotations

import json
import re
import time
from dataclasses import asdict
from typing import Any

import numpy as np
from huggingface_hub import list_repo_files
from transformers import AutoTokenizer

from embedparity.core import engines
from embedparity.core.engines import API, EXTRA_BODY, EngineStartError
from embedparity.core.gate import TAU
from embedparity.core.guard import ServerUnstable
from embedparity.core.machine import machine_record, write_json
from embedparity.core.reference import encode_reference, fetch_snapshot, load_reference_model
from embedparity.hunt.attack.applied import CONTEXT_OPTION, NORMALIZE_OFF, effect, reported_check, reported_value
from embedparity.hunt.attack.client import ROUTES, tokenize
from embedparity.hunt.attack.flags import Config, Flag, control
from embedparity.hunt.attack.mutate import run_rounds
from embedparity.hunt.attack.passes import SEED, Target, alone, batched, plan, run_all, sender, statuses
from embedparity.hunt.attack.paths import compare_paths, copy_without_exports, discover, route_sender, run_path
from embedparity.hunt.attack.traces import search as search_traces
from embedparity.hunt.base import (
    ROOT,
    api_senders,
    code_record,
    config_id,
    flags_path,
    folder,
    hunt_pins,
    load_oracles,
    load_pass,
    load_probes,
    model,
    pair_tau,
    run_dir,
    save_oracles,
    saved_flags,
    served_engine,
)
from embedparity.hunt.judge import own_code
from embedparity.hunt.judge.declared import declaration, declared, own_pooling
from embedparity.hunt.judge.disputes import disputed_inputs
from embedparity.hunt.judge.evaluate import evaluate, findings, summary
from embedparity.hunt.judge.loud import loud_oracles
from embedparity.hunt.judge.oracles import OracleResult, reference, rounding_tau, undispute
from embedparity.hunt.prove.session import Session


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
        # A server that kept dying under the hunt leaves its losses behind; they are findings of their own
        loud = loud_oracles(out, probes)
        status = "unstable" if isinstance(error, ServerUnstable) else "config rejected"
        record.update(status=status, detail=str(error), seconds=time.time() - started, findings=findings(loud))
        if loud:
            save_oracles(out / "oracles.json", loud)
            record["oracles"] = summary(loud)
        write_json(out / "run.json", record)
        print(json.dumps({k: record[k] for k in ("model", "engine", "where", "status")}), flush=True)
        return
    have_ids = any(ids is not None for ids in engine_ids)
    tau = default_tau(results["served"], arrays["ref"]) if config.changed is None else pair_tau(key, engine, where)
    oracles = evaluate(
        results,
        probes,
        arrays["ref"],
        arrays["floor"],
        int(arrays["ref"].shape[1]),
        engine_ids if have_ids else None,
        ref_ids if have_ids else None,
        arrays["counts"].tolist(),
        tau=tau,
    )
    oracles = undispute(oracles, disputed_inputs(entry, probes, ref_ids))
    says = declared(fetch_snapshot(entry["name"], entry["revision"]))
    oracles["A-declared"] = declaration(says, record["settings"])
    oracles.update(loud_oracles(out, probes))
    save_oracles(out / "oracles.json", oracles)
    record.update(
        status="ok",
        tau=tau,
        statuses=statuses(results),
        oracles=summary(oracles),
        findings=findings(oracles),
        seconds=time.time() - started,
    )
    write_json(out / "run.json", record)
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


def default_tau(served: Any, ref: np.ndarray) -> float:
    # DESIGN-HUNT 14.17.3: the engine's own type, measured by how far its rows round, sets the pair's tolerance
    if served.vectors.shape[1] != ref.shape[1]:
        return TAU
    index = np.flatnonzero(served.accepted & np.isfinite(served.vectors).all(axis=1))
    return rounding_tau(served.vectors[index], ref[index]) if len(index) else TAU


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
        write_json(out / "control.json", record)
        print(json.dumps({k: record[k] for k in ("model", "engine", "status", "fired")}), flush=True)
        return
    np.save(out / "served.npy", result.vectors)
    np.save(out / "served-status.npy", result.status)
    index = np.flatnonzero(result.accepted)
    if engine == "ollama":
        index = np.asarray([i for i in index if len(ref_ids[i]) > cut], dtype=np.int64)
    ids = [probes[i].id for i in index]
    tau = pair_tau(key, engine, where)
    oracle = reference(result.vectors[index], arrays["ref"][index], arrays["floor"][index], ids, tau)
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
    write_json(out / "control.json", record)
    print(json.dumps({k: record[k] for k in ("model", "engine", "checked", "failing", "fired")}), flush=True)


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
    write_json(out / "paths.json", {"repo_files": repo_files, "paths": [asdict(spec) for spec in specs]})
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
            lost = isinstance(error, ServerUnstable)
            records[spec.key] = {"status": "path unstable" if lost else "path rejected", "detail": str(error)}
            continue
        codes = statuses(results[spec.key])
        records[spec.key]["statuses"] = codes
        if set(codes["served"]) == {"404"}:
            records[spec.key]["status"] = "route absent"
            del results[spec.key]
    oracles = compare_paths(results, specs, probes, arrays["ref"], arrays["floor"], pair_tau(key, engine, where))
    ref_ids = json.loads((ROOT / "reference" / f"{key}.ids.json").read_text(encoding="utf-8"))
    oracles = undispute(oracles, disputed_inputs(entry, probes, ref_ids))
    for spec in specs:
        for name, result in loud_oracles(out / folder(spec.key), probes).items():
            oracles[f"L/{spec.key}/{name.split('/', 1)[1]}"] = result
    ids = [p.id for p in probes]
    default = results.get("default:default")
    for spec in specs:
        if records[spec.key]["status"] != "ok" or spec.axis not in ("switch", "precision"):
            continue
        oracles[f"A-reported/{spec.key}"] = reported_check(spec.config, records[spec.key]["settings"])
        # A dtype the default already reports is the default; only another dtype must change the bits
        _, default_value = reported_value(spec.config, records.get("default:default", {}).get("settings", {}))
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
    write_json(out / "run.json", record)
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
    if engine == "vllm":
        # vLLM takes its pooling as JSON, so its help lists no choices for the rule to pick from
        other = "CLS" if own != "cls" else "MEAN"
        pooling = Config(engine, ("--pooler-config", json.dumps({"pooling_type": other})), {}, "pooling_type", other)
    if pooling is not None:
        cases.append(("pooling", pooling, {}))
    context = next(
        (
            f
            for f in saved_flags(where, engine, "preserving")
            if f.kind == "int" and re.search(r"ctx|context|max-model-len", f.name)
        ),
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
    if not (default_dir / "served.npy").exists():
        record = {"model": key, "engine": engine, "where": where, "status": "the default path did not serve"}
        write_json(out / "run.json", {**record, "findings": {}})
        print(json.dumps(record), flush=True)
        return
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
    write_json(out / "run.json", record)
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
    try:
        with served_engine(pins, entry, engine, where, out, Config(engine)) as served:
            extra = EXTRA_BODY.get(engine, {})
            route = ROUTES[engine][0]
            send = route_sender(served.base_url, route, served.served_model, extra)
            # Each request's solo vector comes from the same server, alone and idle (DESIGN-HUNT 14.3)
            solo = alone("alone", send, probes, plan(probes, SEED)["alone"])
            np.save(out / "alone.npy", solo.vectors)
            tau = pair_tau(key, engine, where)
            result = search_traces(
                served.base_url, route, served.served_model, probes, solo.vectors, out, extra, tau=tau
            )
    except EngineStartError as error:
        result = {"status": "engine did not start", "detail": str(error)}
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
    write_json(out / "run.json", record)
    print(json.dumps({"model": key, "engine": engine, **result}), flush=True)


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
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot))
    width = int(np.load(ROOT / "reference" / f"{key}.npz")["ref"].shape[1])
    if own_code.ships_code(snapshot):
        session = Session(key, engine, where, device)

        def reference(texts):
            # The twin encodes one input at a time, so it has no second, batched opinion to give
            rows = session.bench.encode(texts)
            return rows, rows
    else:
        reference_model = load_reference_model(snapshot, device=device)

        def reference(texts):
            return encode_reference(reference_model, texts, 1), encode_reference(reference_model, texts, 32)

    natural = [p.text for p in probes if p.family == "natural"]
    with served_engine(pins, entry, engine, where, out, config) as served:
        target = Target(engine, served.base_url, API[engine], served.served_model, EXTRA_BODY.get(engine, {}))
        send, tau = sender(target), pair_tau(key, engine, where)
        history = run_rounds(send, probes, oracles, reference, width, tokenizer, natural, out, rounds, tau=tau)
    write_json(out / "history.json", {"code": code_record(), "rounds": history})

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from transformers import AutoTokenizer

from embedparity.calibrate import (
    DET_PROBE,
    RESULTS,
    SEED,
    TASKS,
    ModelSpec,
    _download_held_out,
    _free_port,
    _keyed,
    _reference_dir,
    _write_json,
    machine_record,
    reproduce,
)
from embedparity.encoders import CachedEncoder
from embedparity.engines import (
    API,
    ENGINES,
    EXTRA_BODY,
    EngineStartError,
    InputsRejected,
    client_cut,
    embed,
    llamacpp_count,
    serve,
)
from embedparity.gate import TAU, rule_l1, rule_l2, rule_s
from embedparity.probes import p_det, visibility
from embedparity.reference import fetch_snapshot
from embedparity.scoring import bootstrap_interval, compare, holm, score, sign_flip_p
from embedparity.tei import ContainerOutOfMemory

PINS = RESULTS / "pins" / "phase3.json"
PHASE3 = RESULTS / "phase3"
CENSUS = RESULTS / "census-2026-12-16"
C3_MODELS = 3
# An engine that cannot start a model fails that cell; gate E then runs on a model it can start (DESIGN-PHASE3 9.1)
GATE_E_MODEL, GATE_E_INPUTS = "minilm-l6", 32
KEYS = {
    "sentence-transformers/all-MiniLM-L6-v2": "minilm-l6",
    "BAAI/bge-small-en-v1.5": "bge-small",
    "BAAI/bge-m3": "bge-m3",
    "BAAI/bge-large-en-v1.5": "bge-large",
    "intfloat/multilingual-e5-small": "me5-small",
    "ibm-granite/granite-embedding-small-english-r2": "granite-r2",
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2": "pmpnet",
    "BAAI/bge-base-en-v1.5": "bge-base",
    "intfloat/multilingual-e5-large": "me5-large",
    "Snowflake/snowflake-arctic-embed-l-v2.0": "arctic-l2",
}
# Static exclusions, each with its evidence; they are not cells and do not count in m
UNSERVED = {("granite-r2", "sglang"): "no ModernBERT model file in python/sglang/srt/models at 168f85b3"}
IMAGE_TAGS = {
    "tei": {"serve": "ghcr.io/huggingface/text-embeddings-inference:89-1.10.1"},
    "vllm": {"serve": "docker.io/vllm/vllm-openai:v0.35.0"},
    "sglang": {"serve": "docker.io/lmsysorg/sglang:v1.0.0"},
    "ollama": {"serve": "docker.io/ollama/ollama:0.40.22"},
    "llamacpp": {
        "serve": "ghcr.io/ggml-org/llama.cpp:server-cuda-v1.1.1",
        "convert": "ghcr.io/ggml-org/llama.cpp:full-cuda-v1.1.1",
    },
}
_MANIFEST_TYPES = ", ".join(
    [
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    ]
)


def _registry_digest(tagged: str) -> str:
    host, _, rest = tagged.partition("/")
    repository, _, tag = rest.rpartition(":")
    if host == "docker.io":
        token_url = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repository}:pull"
        api = "https://registry-1.docker.io"
    else:
        token_url, api = f"https://{host}/token?scope=repository:{repository}:pull", f"https://{host}"
    with urllib.request.urlopen(token_url, timeout=60) as response:
        token = json.load(response)["token"]
    request = urllib.request.Request(
        f"{api}/v2/{repository}/manifests/{tag}",
        method="HEAD",
        headers={"Authorization": f"Bearer {token}", "Accept": _MANIFEST_TYPES},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.headers["Docker-Content-Digest"]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_pins(census: Path = CENSUS) -> dict[str, Any]:
    published = json.loads((census / "published.json").read_text(encoding="utf-8"))
    st = {entry["name"]: entry for entry in json.loads((census / "st_config.json").read_text(encoding="utf-8"))}
    models = []
    for rank, entry in enumerate(published["models"], 1):
        max_seq = st[entry["name"]]["sentence_bert_config"].get("max_seq_length")
        if max_seq is None:
            url = f"https://huggingface.co/{entry['name']}/resolve/{entry['revision']}/tokenizer_config.json"
            with urllib.request.urlopen(url, timeout=60) as response:
                max_seq = json.load(response)["model_max_length"]
        scores = {task: entry[task]["main_score"] for task in TASKS if "main_score" in entry[task]}
        models.append(
            {
                "key": KEYS[entry["name"]],
                "name": entry["name"],
                "revision": entry["revision"],
                "rank": rank,
                "downloads": entry["downloads"],
                "token_limit": int(max_seq),
                "published": scores,
            }
        )
    library = {}
    for entry in json.loads((census / "ollama_identity.json").read_text(encoding="utf-8")):
        checks = entry["checks"].values()
        if len(checks) == 2 and all(isinstance(c, dict) and c["max_abs_diff"] == 0.0 for c in checks):
            library[KEYS[entry["model"]]] = {
                "name": entry["library"],
                "model_layer": entry["model_layer"]["digest"],
            }
    engines = {}
    for engine, tags in IMAGE_TAGS.items():
        engines[engine] = {"images": {role: f"{tag}@{_registry_digest(tag)}" for role, tag in tags.items()}}
    engines["ollama"]["library"] = library
    keys = [m["key"] for m in models]
    cells = [[k, e] for k in keys for e in ("tei", "vllm", "sglang", "llamacpp") if (k, e) not in UNSERVED]
    cells += [[k, "ollama"] for k in keys if k in library]
    sources = ["published.json", "st_config.json", "ollama_identity.json"]
    return {
        "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "results_commit": published["results_commit"],
        "models": models,
        "engines": engines,
        "unserved": {f"{k}/{e}": why for (k, e), why in UNSERVED.items()},
        "cells": cells,
        "m": len(cells),
        "sources": {name: _sha256_file(census / name) for name in sources},
    }


def load_pins(path: Path = PINS) -> dict[str, Any]:
    pins = json.loads(path.read_text(encoding="utf-8"))
    keys = {m["key"] for m in pins["models"]}
    problems = [f"cell {c}" for c in pins["cells"] if c[0] not in keys or c[1] not in ENGINES]
    problems += [] if pins["m"] == len(pins["cells"]) else [f"m {pins['m']} for {len(pins['cells'])} cells"]
    problems += ["duplicate cells"] if len({tuple(c) for c in pins["cells"]}) != len(pins["cells"]) else []
    for engine, entry in pins["engines"].items():
        problems += [f"{engine} {role}" for role, ref in entry["images"].items() if "@sha256:" not in ref]
    if problems:
        raise ValueError(f"{path} does not check: {problems}")
    return pins


def spec_for(pins: Mapping[str, Any], key: str) -> ModelSpec:
    model = next(m for m in pins["models"] if m["key"] == key)
    # Step A measures TEI's CPU tanh GeLU (DESIGN 8), which Phase 3 does not test, so it is not run
    return ModelSpec(model["name"], model["revision"], False, model["token_limit"], model["published"])


def rule_q(d_q: int, d_q_ref: int) -> bool:
    return d_q > d_q_ref


def c3_verdict(flags: Mapping[tuple[str, str], bool]) -> dict[str, Any]:
    models = sorted({key for (key, _), flagged in flags.items() if flagged})
    return {"models": models, "count": len(models), "needed": C3_MODELS, "holds": len(models) >= C3_MODELS}


def claim_q(l2: Mapping[str, bool], q: Mapping[str, bool | None]) -> dict[str, Any]:
    misses = sorted(cell for cell, flagged in l2.items() if flagged and q.get(cell) is not True)
    q_only = sorted(cell for cell, flagged in q.items() if flagged and not l2.get(cell, False))
    return {"misses": misses, "q_only": q_only, "holds": not misses}


def _reference(key: str) -> tuple[dict[str, np.ndarray], dict, list[str], list[str], dict[str, Any]]:
    folder = _reference_dir(key)
    arrays = dict(np.load(folder / "arrays.npz"))
    strings = json.loads((folder / "strings.json").read_text(encoding="utf-8"))
    keyed = {(task, pt, text): embedded for task, pt, text, embedded in strings["keyed"]}
    held = json.loads((folder / "held_out.json").read_text(encoding="utf-8"))
    report = json.loads((folder / "reproduce.json").read_text(encoding="utf-8"))
    probe = [held["prompt"] + text for text in held["texts"]][:DET_PROBE]
    return arrays, keyed, strings["unique"], probe, report


def collect_passes(
    embed_with: Callable[[Sequence[str], int], np.ndarray], unique: Sequence[str], probe: Sequence[str], out: Path
) -> dict[str, Any]:
    passes: dict[str, Any] = {}
    # Each pass is saved as it ends, so a failure later in the cell cannot lose it
    for name, texts, batch in (
        ("served", unique, 32),
        ("alone_first", probe, 1),
        ("alone_second", probe, 1),
        ("batched_first", probe, 32),
        ("batched_second", probe, 32),
    ):
        started = time.monotonic()
        passes[name] = embed_with(texts, batch)
        passes[f"{name}_seconds"] = time.monotonic() - started
        np.save(out / f"{name}.npy", passes[name])
    return passes


def analyse(
    key: str,
    label: str,
    arrays: Mapping[str, np.ndarray],
    keyed: dict,
    unique: Sequence[str],
    passes: Mapping[str, Any],
    reference_report: Mapping[str, Any],
    out: Path,
) -> dict[str, Any]:
    index = {text: i for i, text in enumerate(unique)}
    served = passes["served"]
    deviant = visibility(served, arrays["erf"], TAU)
    d_ref = reference_report["floor"]["d_ref"]
    scores = {}
    for side, vectors in (("reference", arrays["erf"]), ("served", served)):
        for task in TASKS:
            encoder = CachedEncoder(_keyed(vectors, keyed, index, task), f"embedparity/p3/{key}/{label}/{side}")
            scores[(side, task)] = score(encoder, task, out / f"{side}-{task}")
    l2 = compare(scores[("reference", "SciFact")], scores[("served", "SciFact")])
    _write_json(out / "per_query.json", {"query_ids": l2.query_ids, "delta": l2.delta.tolist()})
    det = p_det(passes["alone_first"], passes["alone_second"], passes["batched_first"], passes["batched_second"], TAU)
    probe_ref = arrays["probe_erf"][:DET_PROBE]
    d_q = len(visibility(passes["batched_first"], probe_ref, TAU))
    d_q_ref = len(visibility(probe_ref, arrays["probe_floor"], TAU))
    s_drop = scores[("reference", "STS12")].main_score - scores[("served", "STS12")].main_score
    return {
        "n": len(unique),
        "d_case": len(deviant),
        "d_ref": d_ref,
        "l1": rule_l1(len(deviant), d_ref),
        "deviant": deviant,
        "l2_p": sign_flip_p(l2.delta, SEED),
        "l2_mean_delta": l2.mean_delta,
        "l2_interval": bootstrap_interval(l2.delta, SEED),
        "scores": {f"{side}/{task}": s.main_score for (side, task), s in scores.items()},
        "s_drop": s_drop,
        "s": rule_s(s_drop),
        "p_det": {"label": det.label, **det.detail},
        "q": {
            "d_q": d_q,
            "d_q_ref": d_q_ref,
            "flag": rule_q(d_q, d_q_ref),
            "seconds": passes["batched_first_seconds"],
        },
        "pass_seconds": {k: v for k, v in passes.items() if k.endswith("_seconds")},
        "reproduction": {
            "published": reference_report.get("published"),
            "diagnosis": reference_report.get("diagnosis"),
        },
    }


def run_cell(key: str, engine: str) -> None:
    pins = load_pins()
    if [key, engine] not in pins["cells"]:
        raise SystemExit(f"{key}/{engine} is not a planned cell")
    spec = spec_for(pins, key)
    out = PHASE3 / key / engine
    if out.exists():
        raise FileExistsError(f"Refusing to reuse {out}")
    out.mkdir(parents=True)
    arrays, keyed, unique, probe, reference_report = _reference(key)
    snapshot = fetch_snapshot(spec.name, spec.revision)
    run: dict[str, Any] = {
        "model": key,
        "name": spec.name,
        "revision": spec.revision,
        "engine": engine,
        "images": pins["engines"][engine]["images"],
        "machine": machine_record(),
    }
    started = time.time()
    try:
        with serve(engine, pins, key, spec.name, spec.revision, snapshot, out, _free_port()) as served:
            _write_json(out / "settings.json", served.settings)
            sent_unique, sent_probe = list(unique), list(probe)
            if served.limit is not None:
                tokenizer = AutoTokenizer.from_pretrained(str(snapshot))
                count = llamacpp_count(served.base_url)
                sent_unique = client_cut(unique, tokenizer, count, served.limit)
                sent_probe = client_cut(probe, tokenizer, count, served.limit)
                run["client_cut"] = {
                    "limit": served.limit,
                    "cut": sum(a != b for a, b in zip(unique, sent_unique, strict=True)),
                }

            def embed_with(texts: Sequence[str], batch: int) -> np.ndarray:
                return embed(
                    served.base_url,
                    API[engine],
                    served.served_model,
                    texts,
                    batch,
                    EXTRA_BODY.get(engine),
                    label=f"{key}/{engine} batch {batch}",
                )

            # The probe passes send the cut strings in the cut case, as a user's client would
            passes = collect_passes(embed_with, sent_unique, sent_probe, out)
    except (EngineStartError, InputsRejected, ContainerOutOfMemory) as error:
        run.update(
            status="failed",
            error=type(error).__name__,
            detail=str(error),
            rejected=getattr(error, "rejected", None),
            seconds=time.time() - started,
        )
        _write_json(out / "run.json", run)
        print(json.dumps({k: run[k] for k in ("model", "engine", "status", "error")}), flush=True)
        return
    run.update(status="ok", **analyse(key, engine, arrays, keyed, unique, passes, reference_report, out))
    run["seconds"] = time.time() - started
    _write_json(out / "run.json", run)
    print(
        json.dumps({k: run[k] for k in ("model", "engine", "d_case", "d_ref", "l2_p", "l2_mean_delta", "s_drop")}),
        flush=True,
    )


def gate_e(engine: str, key: str = GATE_E_MODEL) -> None:
    pins = load_pins()
    spec = spec_for(pins, key)
    out = PHASE3 / "gate-e" / engine
    out.mkdir(parents=True, exist_ok=False)
    texts = _download_held_out()[:GATE_E_INPUTS]
    snapshot = fetch_snapshot(spec.name, spec.revision)
    # None of the ten models has a Dense module, so the vector width is the hidden size
    width = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))["hidden_size"]
    report: dict[str, Any] = {"engine": engine, "model": spec.name, "inputs": len(texts), "width": width}
    with serve(engine, pins, key, spec.name, spec.revision, snapshot, out, _free_port()) as served:
        report["settings"] = served.settings
        vectors = embed(
            served.base_url,
            API[engine],
            served.served_model,
            texts,
            GATE_E_INPUTS,
            EXTRA_BODY.get(engine),
            label=f"gate E {engine}",
        )
    report["shape"] = list(vectors.shape)
    report["passed"] = vectors.shape == (GATE_E_INPUTS, width)
    _write_json(out / "gate.json", report)
    print(json.dumps({k: report[k] for k in ("engine", "shape", "passed")}), flush=True)
    if not report["passed"]:
        raise SystemExit(f"gate E {engine}: shape {vectors.shape}, expected {(GATE_E_INPUTS, width)}")


def reference(key: str) -> None:
    reproduce(key, spec_for(load_pins(), key))


def collect_runs(roots: Sequence[Path]) -> dict[tuple[str, str], dict[str, Any]]:
    runs: dict[tuple[str, str], dict[str, Any]] = {}
    for root in roots:
        for path in sorted(root.glob("*/*/run.json")):
            run = json.loads(path.read_text(encoding="utf-8"))
            cell = (run["model"], run["engine"])
            if cell in runs:
                raise ValueError(f"{cell} appears twice, the second time in {path}")
            runs[cell] = {**run, "path": str(path)}
    return runs


def family_report(pins: Mapping[str, Any], runs: Mapping[tuple[str, str], Mapping[str, Any]]) -> dict[str, Any]:
    cells = [tuple(c) for c in pins["cells"]]
    unplanned = sorted(set(runs) - set(cells))
    if unplanned:
        raise ValueError(f"Runs outside the planned family: {unplanned}")
    name = {c: f"{c[0]}/{c[1]}" for c in cells}
    ok = {c: runs.get(c, {}).get("status") == "ok" for c in cells}
    # A planned cell with no measurement enters Holm with p = 1, so m never shrinks after data
    adjusted = holm({name[c]: runs[c]["l2_p"] if ok[c] else 1.0 for c in cells}, pins["m"])
    l2 = {name[c]: rule_l2(adjusted[name[c]]) for c in cells}
    q = {name[c]: runs[c]["q"]["flag"] if ok[c] else None for c in cells}
    detail = {}
    for c in cells:
        run = runs.get(c)
        entry: dict[str, Any] = {
            "status": run["status"] if run else "not run",
            "l2_p_adjusted": adjusted[name[c]],
            "l2": l2[name[c]],
            "q": q[name[c]],
        }
        if run:
            entry["path"] = run["path"]
            entry.update({k: run[k] for k in ("error", "detail") if k in run})
        if ok[c]:
            entry.update(
                {
                    k: run[k]
                    for k in (
                        "n",
                        "d_case",
                        "d_ref",
                        "l1",
                        "l2_p",
                        "l2_mean_delta",
                        "l2_interval",
                        "s_drop",
                        "s",
                        "p_det",
                        "reproduction",
                    )
                }
            )
        detail[name[c]] = entry
    return {
        "m": pins["m"],
        "c3": c3_verdict({c: l2[name[c]] for c in cells}),
        "claim_q": claim_q(l2, q),
        "cells": detail,
    }


def results_table(pins: Mapping[str, Any], report: Mapping[str, Any], pins_sha256: str) -> str:
    engines = [e for e in ENGINES if any(c[1] == e for c in pins["cells"])]
    lines = [
        "# Phase 3: SciFact nDCG@10, served against MTEB's reference",
        "",
        f"Pins `results/pins/phase3.json` sha256 `{pins_sha256}`; m = {report['m']}; MTEB results commit "
        f"`{pins['results_commit']}`.",
        f"C3: {report['c3']['count']} models with an L2-flagged cell, {report['c3']['needed']} needed, "
        f"{'holds' if report['c3']['holds'] else 'killed'}. Claim Q: "
        f"{'holds' if report['claim_q']['holds'] else 'dropped'}, misses {report['claim_q']['misses']}.",
        "",
        "Images: " + "; ".join(f"{e} `{ref}`" for e in engines for ref in pins["engines"][e]["images"].values()),
        "",
        "| rank | model | revision | " + " | ".join(engines) + " |",
        "|---|---|---|" + "---|" * len(engines),
    ]
    for model in pins["models"]:
        row = [str(model["rank"]), model["name"], f"`{model['revision'][:8]}`"]
        for engine in engines:
            key = f"{model['key']}/{engine}"
            cell = report["cells"].get(key)
            if cell is None:
                row.append(pins["unserved"].get(key, "not planned"))
            elif cell["status"] != "ok":
                row.append(f"{cell['status']}: {cell.get('error', '')}")
            else:
                low, high = cell["l2_interval"]
                gap = cell["reproduction"]["published"]["SciFact"]["gap"]
                flags = " ".join(
                    f"{n}={'yes' if cell[k] else 'no'}" for n, k in (("L2", "l2"), ("S", "s"), ("Q", "q"))
                )
                row.append(
                    f"Δ {cell['l2_mean_delta']:+.4f} [{low:+.4f}, {high:+.4f}], p_adj {cell['l2_p_adjusted']:.3g}, "
                    f"D {cell['d_case']}/{cell['n']}, {flags}, repro gap {gap:.4f}, [run]({cell['path']})"
                )
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def report(roots: Sequence[Path], out: Path) -> None:
    pins = load_pins()
    result = family_report(pins, collect_runs(roots))
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "report.json", result)
    (out / "TABLE.md").write_text(results_table(pins, result, _sha256_file(PINS)), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("m", "c3", "claim_q")}, indent=1), flush=True)


def check(args: argparse.Namespace) -> None:
    key = "check-" + re.sub(r"[^A-Za-z0-9._-]", "_", f"{args.model}-{args.revision[:12]}")
    spec = ModelSpec(args.model, args.revision, False, args.limit or 0, {})
    if not (_reference_dir(key) / "reproduce.json").exists():
        reproduce(key, spec)
    arrays, keyed, unique, probe, reference_report = _reference(key)
    out = RESULTS / "check" / key / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out.mkdir(parents=True)
    api_key = os.environ[args.api_key_env] if args.api_key_env else None
    extra = json.loads(args.extra_body) if args.extra_body else {}
    sent_unique, sent_probe = unique, probe
    if args.client_cut:
        tokenizer = AutoTokenizer.from_pretrained(str(fetch_snapshot(args.model, args.revision)))

        def count(text: str) -> int:
            return len(tokenizer(text, add_special_tokens=True)["input_ids"])

        sent_unique = client_cut(unique, tokenizer, count, args.limit)
        sent_probe = client_cut(probe, tokenizer, count, args.limit)

    def embed_with(texts: Sequence[str], batch: int) -> np.ndarray:
        return embed(args.url, args.api, args.served_model, texts, batch, extra, api_key, label=f"check {batch}")

    record: dict[str, Any] = {
        "url": args.url,
        "model": args.model,
        "revision": args.revision,
        "api": args.api,
        "extra_body": extra,
        "machine": machine_record(),
    }
    if args.quick:
        started = time.monotonic()
        vectors = embed_with(sent_probe, 32)
        probe_ref = arrays["probe_erf"][:DET_PROBE]
        d_q = len(visibility(vectors, probe_ref, TAU))
        d_q_ref = len(visibility(probe_ref, arrays["probe_floor"], TAU))
        record["q"] = {
            "d_q": d_q,
            "d_q_ref": d_q_ref,
            "flag": rule_q(d_q, d_q_ref),
            "seconds": time.monotonic() - started,
        }
    else:
        passes = collect_passes(embed_with, sent_unique, sent_probe, out)
        record.update(analyse(key, "check", arrays, keyed, unique, passes, reference_report, out))
        record["note"] = "a single check: l2_p is a raw p-value, with no family and no Holm correction"
    _write_json(out / "run.json", record)
    print(
        json.dumps({k: v for k, v in record.items() if k not in ("deviant", "machine")}, indent=1, default=float),
        flush=True,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="embedparity.study")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("pin")
    commands.add_parser("reference").add_argument("key")
    gate = commands.add_parser("gate-e")
    gate.add_argument("engine", choices=ENGINES)
    gate.add_argument("--model", default=GATE_E_MODEL)
    cell = commands.add_parser("cell")
    cell.add_argument("key")
    cell.add_argument("engine", choices=ENGINES)
    summary = commands.add_parser("report")
    summary.add_argument("--out", type=Path, required=True)
    summary.add_argument("roots", nargs="+", type=Path)
    endpoint = commands.add_parser("check")
    endpoint.add_argument("--url", required=True)
    endpoint.add_argument("--served-model", required=True)
    endpoint.add_argument("--model", required=True)
    endpoint.add_argument("--revision", required=True)
    endpoint.add_argument("--api", choices=("tei", "openai", "ollama"), default="openai")
    endpoint.add_argument("--extra-body")
    endpoint.add_argument("--api-key-env")
    endpoint.add_argument("--client-cut", action="store_true")
    endpoint.add_argument("--limit", type=int)
    endpoint.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "pin":
        if PINS.exists():
            raise FileExistsError(f"Refusing to overwrite {PINS}")
        pins = build_pins()
        _write_json(PINS, pins)
        print(json.dumps({"m": pins["m"], "engines": {e: v["images"] for e, v in pins["engines"].items()}}, indent=1))
    elif args.command == "reference":
        reference(args.key)
    elif args.command == "gate-e":
        gate_e(args.engine, args.model)
    elif args.command == "cell":
        run_cell(args.key, args.engine)
    elif args.command == "report":
        report(args.roots, args.out)
    elif args.client_cut and args.limit is None:
        parser.error("--client-cut needs --limit, because an unknown endpoint does not report its limit")
    else:
        check(args)


if __name__ == "__main__":
    main()

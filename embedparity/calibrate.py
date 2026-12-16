from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import socket
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mteb
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from embedparity.diagnose import ManualHypothesis, diagnose
from embedparity.encoders import CachedEncoder, Key, ReplayEncoder
from embedparity.gate import FAMILY_SIZE, TAU, CaseOutcome, floor_exceeded, gate_g1, rule_l1, rule_l2, rule_s
from embedparity.probes import (
    cosines,
    emulate_pretokenizer,
    p_dense,
    p_det,
    p_mask,
    p_pad,
    p_tok,
    visibility,
)
from embedparity.reference import (
    distinct_vectors,
    embedded_strings,
    encode_reference,
    encode_reference_ids,
    fetch_snapshot,
    load_reference_model,
    max_copy_deviation,
    run_mteb_reference,
)
from embedparity.scoring import MAIN_SCORE_TOLERANCE, bootstrap_interval, compare, holm, score, sign_flip_p
from embedparity.tei import DOCKER_CONTEXT, ContainerOutOfMemory, embed, tei_server, tokenize

RESULTS = Path("results")
GATE_DIR = RESULTS / "gpu-gate"
TEI_IMAGE = "ghcr.io/huggingface/text-embeddings-inference:cpu-{tag}"
TASKS = ("SciFact", "STS12")
# A model must reproduce this task's published score; gaps on the other tasks are diagnosed and reported (DESIGN 15)
CONFIRMATORY = "SciFact"
SCIFACT_REPO = "mteb/scifact"
SCIFACT_REVISION = "d56462d0e63a25450459c4f213e49ffdb866f7f9"
REPRODUCTION_TOLERANCE = 0.002
TANH = "gelu_pytorch_tanh"
SEED = 0
HELD_OUT_SIZE = 805
DENSE_PROBE, DET_PROBE, MASK_ALONE, MASK_GROUPS, MASK_REPEATS, PAD_REQUESTS = 200, 500, 50, 16, 5, 7
MOUNTED_TAGS = ("0.3.0", "0.4.0", "0.6.0", "1.0.0")
BATCH_MECHANISMS = ("pad", "mask-883")
ISSUE_94_STRINGS = {
    "0.3.0": [" ".join(["Car"] * 510)],
    "0.4.0": [" ".join(["Car"] * 510)],
    "0.6.0": [" ".join(["Car"] * 507) + tail for tail in (" ", " \n", " \n ")],
}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    revision: str
    bert_family: bool
    token_limit: int
    published: dict[str, float]
    manual: tuple[ManualHypothesis, ...] = ()


@dataclass(frozen=True)
class CaseSpec:
    case: str
    model: str
    revision: str
    tag: str
    backend: str
    mechanism: str
    reference: str
    request_batch: int = 32
    budgets: tuple[int, ...] = ()


MODELS = {
    "labse": ModelSpec(
        "sentence-transformers/LaBSE",
        "e34fab64a3011d2176c99545a93d5cbddc9a91b7",
        True,
        256,
        {"SciFact": 0.38198, "STS12": 0.6508166563535989},
    ),
    "minilm": ModelSpec(
        "sentence-transformers/all-MiniLM-L6-v2",
        "8b3219a92973c328a8e22fadcfa821b5dc75636a",
        True,
        256,
        {"SciFact": 0.64508, "STS12": 0.7236899998079941},
    ),
    "qwen3": ModelSpec(
        "Qwen/Qwen3-Embedding-0.6B",
        "b22da495047858cce924d27d76261e96be6febc0",
        False,
        32768,
        {"SciFact": 0.69718, "STS12": 0.829953},
        (
            ManualHypothesis(
                "STS12", "Retrieve semantically similar text.", "Retrieve semantically similar text", "M42"
            ),
        ),
    ),
    "e5": ModelSpec(
        "intfloat/multilingual-e5-large", "ab10c1a7f42e74530fe7ae5be82e6d4f11a719eb", True, 512, {"SciFact": 0.70196}
    ),
}
LABSE_MAIN = "836121a0533e5664b21c7aacc5d22951f2b8b25b"
MINILM_MAIN = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
QWEN3_ONNX = "3d106eabb5535a84de3ae88f45887a78259b52de"
E5, Q3, LB = MODELS["e5"].revision, MODELS["qwen3"].revision, MODELS["labse"].revision
# TEI's default of 16,384 tokens cannot start Qwen3 on CPU (#760): warmup needs at least 51.5 GB for attention alone
QWEN3_BUDGETS = (8192, 4096)
CASES = {
    spec.case: spec
    for spec in [
        CaseSpec("e5-030", "e5", E5, "0.3.0", "candle", "tok-emulated", "tanh"),
        CaseSpec("e5-040", "e5", E5, "0.4.0", "candle", "tok-emulated", "tanh"),
        CaseSpec("e5-060", "e5", E5, "0.6.0", "candle", "tok-emulated", "tanh"),
        CaseSpec("e5-100", "e5", E5, "1.0.0", "candle", "tok", "tanh"),
        CaseSpec("e5-1101", "e5", E5, "1.10.1", "ort", "tok", "erf"),
        CaseSpec("q3-194", "qwen3", Q3, "1.9.4", "candle", "mask-883", "erf", budgets=QWEN3_BUDGETS),
        CaseSpec("q3-1101", "qwen3", Q3, "1.10.1", "candle", "mask-883", "erf", budgets=QWEN3_BUDGETS),
        CaseSpec("q3-ort-174", "qwen3", QWEN3_ONNX, "1.7.4", "ort", "pad", "erf", budgets=QWEN3_BUDGETS),
        CaseSpec("lb-100", "labse", LB, "1.0.0", "candle", "dense", "tanh"),
        # On TEI 1.9.4 and 1.10.1 CPU, any LaBSE batch of two or more inputs fails with 424, and the router
        # batches whatever is queued, so these cases send one input at a time and wait for each answer
        CaseSpec("lb-194", "labse", LB, "1.9.4", "candle", "dense", "tanh", request_batch=1),
        CaseSpec("lb-1101", "labse", LB, "1.10.1", "candle", "dense", "tanh", request_batch=1),
        CaseSpec("lb-ort-1101", "labse", LABSE_MAIN, "1.10.1", "ort", "dense", "own"),
        CaseSpec("ctl-1101", "minilm", MINILM_MAIN, "1.10.1", "ort", "none", "erf"),
    ]
}
STAGES = {"a": ("labse", "minilm"), "b": ("qwen3",), "c": ("e5",)}


@dataclass(frozen=True)
class Machine:
    device: str
    cpus: tuple[int, ...]
    memory: str
    attention: str

    @property
    def cpu_set(self) -> str:
        return ",".join(str(cpu) for cpu in self.cpus)


def parse_cpus(text: str) -> tuple[int, ...]:
    cpus: list[int] = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        if not first.isdigit() or (last and not last.isdigit()) or int(last or first) < int(first):
            raise ValueError(f"EMBEDPARITY_CPUS={text!r} is not a CPU list such as 0-7 or 0,2,4-6")
        cpus.extend(range(int(first), int(last or first) + 1))
    if len(set(cpus)) != len(cpus):
        raise ValueError(f"EMBEDPARITY_CPUS={text!r} names a CPU twice")
    return tuple(sorted(cpus))


def machine_from_env(environ: Mapping[str, str]) -> Machine:
    device = environ.get("EMBEDPARITY_DEVICE", "cpu")
    memory = environ.get("EMBEDPARITY_MEMORY", "8g")
    attention = environ.get("EMBEDPARITY_ATTENTION", "math")
    if device not in ("cpu", "cuda"):
        raise ValueError(f"EMBEDPARITY_DEVICE={device!r} is neither cpu nor cuda")
    if not re.fullmatch(r"[1-9][0-9]*[kmg]", memory):
        raise ValueError(f"EMBEDPARITY_MEMORY={memory!r} is not a Docker memory size such as 8g")
    if attention not in ("math", "efficient"):
        raise ValueError(f"EMBEDPARITY_ATTENTION={attention!r} is neither math nor efficient")
    return Machine(device, parse_cpus(environ.get("EMBEDPARITY_CPUS", "0-3")), memory, attention)


MACHINE = machine_from_env(os.environ)


def held_out_texts(queries_path: Path, qrels_path: Path) -> list[str]:
    queries = [json.loads(line) for line in queries_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    test_ids = {json.loads(line)["query-id"] for line in qrels_path.read_text(encoding="utf-8").splitlines() if line}
    test_texts = {q["text"] for q in queries if q["_id"] in test_ids}
    texts = list(dict.fromkeys(q["text"] for q in queries if q["_id"] not in test_ids and q["text"] not in test_texts))
    if len(texts) != HELD_OUT_SIZE:
        raise ValueError(f"Expected {HELD_OUT_SIZE} held-out SciFact queries, got {len(texts)}")
    return texts


def _download_held_out() -> list[str]:
    paths = [
        Path(hf_hub_download(SCIFACT_REPO, name, repo_type="dataset", revision=SCIFACT_REVISION))
        for name in ("queries.jsonl", "qrels/test.jsonl")
    ]
    return held_out_texts(*paths)


def equal_length_groups(texts: Sequence[str], count: Callable[[str], int], size: int, groups: int) -> list[list[str]]:
    by_length: dict[int, list[str]] = {}
    chosen: list[list[str]] = []
    for text in texts:
        bucket = by_length.setdefault(count(text), [])
        bucket.append(text)
        if len(bucket) == size:
            chosen.append(list(bucket))
            bucket.clear()
            if len(chosen) == groups:
                return chosen
    raise ValueError(f"Only {len(chosen)} groups of {size} equal-length texts, {groups} needed")


def long_inputs(texts: Sequence[str], count: Callable[[str], int], n: int, low: int, high: int) -> list[str]:
    result, pieces = [], []
    for text in texts:
        pieces.append(text)
        joined = " ".join(pieces)
        tokens = count(joined)
        if tokens > high:
            pieces = [text]
        elif tokens >= low:
            result.append(joined)
            pieces = []
            if len(result) == n:
                return result
    raise ValueError(f"Only {len(result)} long inputs could be built, {n} needed")


def truncate_ids(ids: Sequence[int], limit: int) -> list[int]:
    # Truncation keeps the trailing special token, as the e5 template `<s> $A </s>` adds it after cutting
    return list(ids) if len(ids) <= limit else [*ids[: limit - 1], ids[-1]]


def tok_probe_ids(
    tag: str, served_ids: Sequence[Sequence[int]], ref_ids: Sequence[Sequence[int]], limit: int
) -> tuple[Sequence[Sequence[int]], Sequence[Sequence[int]]]:
    if tag != "0.3.0":
        return served_ids, ref_ids
    # 0.3.0 cuts after adding special tokens and loses `</s>` (core/src/tokenization.rs:132 at v0.3.0)
    return [list(ids[:limit]) for ids in served_ids], [truncate_ids(ids, limit) for ids in ref_ids]


def combine_labels(parts: Sequence[dict[str, Any]]) -> dict[str, Any]:
    reasons = [p["reason"] for p in parts if p["label"] == "excluded"]
    if reasons:
        return {"label": "excluded", "gross": False, "visible": [], "reasons": reasons}
    visible_parts = [p for p in parts if p["label"] == "bad-visible"]
    if visible_parts:
        visible = sorted({i for p in visible_parts for i in p["visible"]})
        gross = all(p["gross"] for p in visible_parts)
        return {"label": "bad-visible", "gross": gross, "visible": visible, "reasons": []}
    label = "bad-invisible" if any(p["label"] == "bad-invisible" for p in parts) else "ok"
    return {"label": label, "gross": False, "visible": [], "reasons": []}


def determinism_exclusion(label: str, mechanism: str) -> str | None:
    if label == "nondeterministic":
        return "nondeterministic output"
    # Batch dependence is what the pad and mask cases measure; anywhere else nobody predicted it
    if label == "batch-dependent" and mechanism not in BATCH_MECHANISMS:
        return "batch-dependent output nobody predicted"
    return None


def mechanism_part(probe_bad: bool, visible: Sequence[int], gross: bool = False) -> dict[str, Any]:
    if not probe_bad:
        return {"label": "ok", "gross": False, "visible": []}
    if gross:
        return {"label": "bad-visible", "gross": True, "visible": []}
    return {"label": "bad-visible" if visible else "bad-invisible", "gross": False, "visible": list(visible)}


def _reference_dir(model: str) -> Path:
    return RESULTS / "reference" / model


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


def _image_digests() -> dict[str, str]:
    path = RESULTS / "pins" / "images.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run `python -m embedparity.calibrate --pull` first")
    return json.loads(path.read_text(encoding="utf-8"))


def pull() -> None:
    path = RESULTS / "pins" / "images.json"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    digests = {}
    for tag in sorted({spec.tag for spec in CASES.values()}):
        image = TEI_IMAGE.format(tag=tag)
        subprocess.run(["docker", "--context", DOCKER_CONTEXT, "pull", image], check=True)
        inspected = subprocess.run(
            ["docker", "--context", DOCKER_CONTEXT, "image", "inspect", "--format", "{{json .RepoDigests}}", image],
            capture_output=True,
            text=True,
            check=True,
        )
        digests[tag] = json.loads(inspected.stdout)[0].split("@", 1)[1]
        print(f"{image} {digests[tag]}", flush=True)
    _write_json(path, digests)


def _task_strings(calls) -> tuple[dict[tuple[str, str | None, str], str], list[str]]:
    keyed: dict[tuple[str, str | None, str], str] = {}
    for task in TASKS:
        for (prompt_type, text), embedded in embedded_strings(calls, task).items():
            keyed[(task, prompt_type, text)] = embedded
    unique = list(dict.fromkeys(keyed.values()))
    return keyed, unique


def _keyed(vectors: np.ndarray, keyed: dict, index: dict[str, int], task: str) -> dict[Key, np.ndarray]:
    return {(pt, text): vectors[index[embedded]] for (t, pt, text), embedded in keyed.items() if t == task}


def _query_prompt(calls) -> str:
    prompts = {c.prompt for c in calls if c.task == "SciFact" and c.prompt_type == "query"}
    if len(prompts) != 1:
        raise ValueError(f"Expected one SciFact query prompt, got {prompts}")
    return prompts.pop() or ""


def check_published(spec: ModelSpec, scores: dict[str, float], out: Path, report: dict[str, Any]) -> None:
    for task, published in spec.published.items():
        gap = abs(scores[task] - published)
        report.setdefault("published", {})[task] = {"published": published, "gap": gap}
        if gap > REPRODUCTION_TOLERANCE:
            report.setdefault("diagnosis", {})[task] = diagnose(
                spec.name,
                spec.revision,
                task,
                published,
                out / "diagnosis" / task,
                MACHINE.device,
                REPRODUCTION_TOLERANCE,
                spec.manual,
            )
    confirmatory = report.get("diagnosis", {}).get(CONFIRMATORY)
    if confirmatory is not None and confirmatory["verdict"] == "unexplained":
        _write_json(out / "reproduce.json", report)
        raise SystemExit(
            f"{spec.name} {CONFIRMATORY}: MTEB here scores {scores[CONFIRMATORY]}, published "
            f"{spec.published[CONFIRMATORY]}, and no generic factor closes the gap"
        )


def reproduce(model: str, spec: ModelSpec | None = None) -> None:
    spec = MODELS[model] if spec is None else spec
    out = _reference_dir(model)
    run = run_mteb_reference(spec.name, spec.revision, TASKS, out / "R", device=MACHINE.device)
    report: dict[str, Any] = {
        "model": spec.name,
        "revision": spec.revision,
        "R": run.scores,
        "versions": run.versions,
        "machine": machine_record(),
    }

    check_published(spec, run.scores, out, report)

    scifact = score(
        CachedEncoder(distinct_vectors(run.calls, "SciFact"), "embedparity/r2"), "SciFact", out / "R2-cache"
    )
    replay = ReplayEncoder([c for c in run.calls if c.task == "STS12"], "embedparity/r2-replay")
    sts = score(replay, "STS12", out / "R2-replay")
    replay.assert_consumed()
    sts_distinct = score(
        CachedEncoder(distinct_vectors(run.calls, "STS12"), "embedparity/r2-d"), "STS12", out / "R2-d"
    )
    report["R2"] = {
        "SciFact": scifact.main_score,
        "STS12_replay": sts.main_score,
        "STS12_distinct": sts_distinct.main_score,
        "STS12_max_copy_deviation": max_copy_deviation(run.calls, "STS12"),
    }
    for name, got, want in (("SciFact", scifact, run.scores["SciFact"]), ("STS12", sts, run.scores["STS12"])):
        if abs(got.main_score - want) > MAIN_SCORE_TOLERANCE:
            _write_json(out / "reproduce.json", report)
            raise SystemExit(f"R2 {name}: harness {got.main_score}, MTEB {want}")

    keyed, unique = _task_strings(run.calls)
    index = {text: i for i, text in enumerate(unique)}
    erf = _first_vectors(run.calls, keyed, unique)

    held_out = _download_held_out()
    prompt = _query_prompt(run.calls)
    probe_strings = [prompt + text for text in held_out]
    snapshot = fetch_snapshot(spec.name, spec.revision)
    base = load_reference_model(snapshot, device=MACHINE.device)
    arrays = {
        "erf": erf,
        "floor": encode_reference(base, unique, 1),
        "probe_erf": encode_reference(base, probe_strings, 32),
        "probe_floor": encode_reference(base, probe_strings[:DET_PROBE], 1),
    }
    d_ref = len(visibility(arrays["erf"], arrays["floor"], TAU))
    report["floor"] = {"d_ref": d_ref, "n": len(unique)}
    if floor_exceeded(d_ref, len(unique)):
        _write_json(out / "reproduce.json", report)
        raise SystemExit(f"{spec.name}: {d_ref} of {len(unique)} inputs fall below tau against themselves")

    if spec.bert_family:
        tanh = load_reference_model(snapshot, hidden_act=TANH, device=MACHINE.device)
        arrays["tanh"] = encode_reference(tanh, unique, 32)
        arrays["probe_tanh"] = encode_reference(tanh, probe_strings, 32)
        report["step_A"] = _step_a(arrays, keyed, index, out)
    if model == "labse":
        reduced = load_reference_model(snapshot, drop_dense=True, hidden_act=TANH, device=MACHINE.device)
        arrays["dense_free_tanh"] = encode_reference(reduced, unique, 32)
        arrays["probe_dense_free_tanh"] = encode_reference(reduced, probe_strings, 32)
        own = fetch_snapshot(spec.name, LABSE_MAIN)
        for name, drop in (("own", False), ("own_dense_free", True)):
            loaded = load_reference_model(own, drop_dense=drop, device=MACHINE.device)
            arrays[name] = encode_reference(loaded, unique, 32)
            arrays[f"probe_{name}"] = encode_reference(loaded, probe_strings, 32)

    np.savez(out / "arrays.npz", **arrays)
    _write_json(out / "strings.json", {"keyed": [[*k, v] for k, v in keyed.items()], "unique": unique})
    _write_json(out / "held_out.json", {"prompt": prompt, "texts": held_out})
    _write_json(out / "reproduce.json", report)
    print(json.dumps(report, indent=1, default=float), flush=True)


def _first_vectors(calls, keyed: dict, unique: list[str]) -> np.ndarray:
    index = {text: i for i, text in enumerate(unique)}
    first = {**distinct_vectors(calls, "SciFact"), **distinct_vectors(calls, "STS12")}
    vectors = np.zeros((len(unique), next(iter(first.values())).shape[0]), dtype=np.float32)
    filled = np.zeros(len(unique), dtype=bool)
    for (_, pt, text), embedded in keyed.items():
        if not filled[index[embedded]]:
            vectors[index[embedded]] = first[(pt, text)]
            filled[index[embedded]] = True
    return vectors


def _step_a(arrays: dict[str, np.ndarray], keyed: dict, index: dict[str, int], out: Path) -> dict[str, Any]:
    scores = {}
    for name in ("erf", "tanh"):
        for task in TASKS:
            encoder = CachedEncoder(_keyed(arrays[name], keyed, index, task), f"embedparity/a-{name}")
            scores[(name, task)] = score(encoder, task, out / f"A-{name}-{task}")
    comparison = compare(scores[("erf", "SciFact")], scores[("tanh", "SciFact")])
    return {
        "d_act": len(visibility(arrays["erf"], arrays["tanh"], TAU)),
        "scifact_mean_delta": comparison.mean_delta,
        "scifact_p": sign_flip_p(comparison.delta, SEED),
        "scifact_interval": bootstrap_interval(comparison.delta, SEED),
        "sts12_delta": scores[("tanh", "STS12")].main_score - scores[("erf", "STS12")].main_score,
    }


def _comparison_arrays(case: CaseSpec, arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    chosen = {"task": arrays[case.reference], "probe": arrays[f"probe_{case.reference}"]}
    if case.mechanism == "dense":
        free = {"tanh": "dense_free_tanh", "own": "own_dense_free"}[case.reference]
        chosen["task_free"], chosen["probe_free"] = arrays[free], arrays[f"probe_{free}"]
    return chosen


def _version_at_least(tag: str, version: tuple[int, ...]) -> bool:
    return tuple(int(part) for part in tag.split(".")) >= version


def _tok_part(model, served_ids, ref_ids, limit: int) -> tuple[dict[str, Any], dict[str, Any]]:
    tok = p_tok(served_ids, ref_ids, limit)
    inside = tok.detail["inside_limit"]
    visible: list[int] = []
    if inside:
        own = encode_reference_ids(model, [truncate_ids(ref_ids[i], limit) for i in inside], 32)
        theirs = encode_reference_ids(model, [truncate_ids(served_ids[i], limit) for i in inside], 32)
        visible = [inside[i] for i in visibility(own, theirs, TAU)]
    return mechanism_part(tok.label == "tok-bad", visible), {"p_tok": tok.detail, "visible": len(visible)}


def run_case(case_id: str) -> None:
    case = CASES[case_id]
    spec = MODELS[case.model]
    out = RESULTS / "calibration" / case_id
    if out.exists():
        raise FileExistsError(f"Refusing to reuse {out}")
    budget = _case_budget(case)
    ref_dir = _reference_dir(case.model)
    arrays = dict(np.load(ref_dir / "arrays.npz"))
    strings = json.loads((ref_dir / "strings.json").read_text(encoding="utf-8"))
    keyed = {(task, pt, text): embedded for task, pt, text, embedded in strings["keyed"]}
    unique = strings["unique"]
    index = {text: i for i, text in enumerate(unique)}
    held = json.loads((ref_dir / "held_out.json").read_text(encoding="utf-8"))
    probe_strings = [held["prompt"] + text for text in held["texts"]]
    d_ref = json.loads((ref_dir / "reproduce.json").read_text(encoding="utf-8"))["floor"]["d_ref"]
    comparison = _comparison_arrays(case, arrays)
    digest = _image_digests()[case.tag]
    mount = fetch_snapshot(spec.name, case.revision) if case.tag in MOUNTED_TAGS else None
    model = load_reference_model(
        fetch_snapshot(spec.name, spec.revision),
        hidden_act=TANH if case.reference == "tanh" else None,
        device=MACHINE.device,
    )
    tokenizer = model[0].tokenizer

    def count(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=True)["input_ids"])

    parts: list[dict[str, Any]] = []
    details: dict[str, Any] = {}
    vectors: dict[str, np.ndarray] = {}
    out.mkdir(parents=True)
    started = time.time()
    image = TEI_IMAGE.format(tag=case.tag)
    with tei_server(
        image,
        digest,
        spec.name,
        case.revision,
        _free_port(),
        out / "tei.log",
        mount=mount,
        cpus=MACHINE.cpu_set,
        memory=MACHINE.memory,
        max_batch_tokens=budget,
    ) as server:
        (out / "tei_help.txt").write_text(server.help_text, encoding="utf-8")
        _write_json(out / "openapi.json", server.openapi)
        details["info"], details["backend"] = server.info, server.backend
        if server.backend != case.backend:
            parts.append({"label": "excluded", "reason": f"backend {server.backend}, expected {case.backend}"})
        vectors["served"] = served = embed(server, unique, case.request_batch)

        det_inputs = probe_strings[:DET_PROBE]
        # One input per request, one at a time: the model sees one sequence per batch, so batching is ruled out
        alone_first, alone_second = embed(server, det_inputs, 1), embed(server, det_inputs, 1)
        batched_first = embed(server, det_inputs, case.request_batch)
        batched_second = embed(server, det_inputs, case.request_batch)
        # Saved at once, so a failure later in the case cannot lose the passes a label rests on
        np.savez(
            out / "determinism.npz",
            alone_first=alone_first,
            alone_second=alone_second,
            batched_first=batched_first,
            batched_second=batched_second,
        )
        det = p_det(alone_first, alone_second, batched_first, batched_second, TAU)
        details["p_det"] = {"label": det.label, **det.detail}
        reason = determinism_exclusion(det.label, case.mechanism)
        if reason is not None:
            parts.append({"label": "excluded", "reason": reason})

        if case.mechanism == "tok-emulated":
            path = fetch_snapshot(spec.name, spec.revision) / "tokenizer.json"
            emulated, plain = emulate_pretokenizer(path, case.tag), Tokenizer.from_file(str(path))
            checks = ISSUE_94_STRINGS[case.tag]
            served_checks = embed(server, checks, len(checks))
            expected = encode_reference_ids(model, [emulated.encode(text).ids for text in checks], len(checks))
            details["emulation_cosines"] = cosines(served_checks, expected).tolist()
            if min(details["emulation_cosines"]) < TAU:
                parts.append({"label": "excluded", "reason": "the tokenizer emulation does not reproduce TEI"})
            emulated_ids, plain_ids = tok_probe_ids(
                case.tag,
                [emulated.encode(text).ids for text in unique],
                [plain.encode(text).ids for text in unique],
                spec.token_limit,
            )
            part, details["tok"] = _tok_part(model, emulated_ids, plain_ids, spec.token_limit)
            parts.append(part)
        elif _version_at_least(case.tag, (1, 0, 0)):
            served_ids = tokenize(server, unique)
            ref_ids = [tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"] for text in unique]
            part, details["tok"] = _tok_part(model, served_ids, ref_ids, spec.token_limit)
            if case.mechanism == "tok":
                parts.append(part)
            elif part["label"] != "ok":
                parts.append({"label": "excluded", "reason": "a tokenizer mismatch nobody predicted"})

        if case.mechanism == "dense":
            dense = p_dense(
                embed(server, probe_strings[:DENSE_PROBE], case.request_batch),
                comparison["probe"][:DENSE_PROBE],
                comparison["probe_free"][:DENSE_PROBE],
                TAU,
            )
            details["p_dense"] = {"label": dense.label, **dense.detail}
            details["dense_reach"] = len(visibility(comparison["task"], comparison["task_free"], TAU))
            if dense.label == "unpredicted":
                parts.append({"label": "excluded", "reason": "Dense probe matched neither reference"})
            else:
                parts.append(mechanism_part(dense.label == "dense-missing", [], gross=True))

        if case.mechanism == "mask-883":
            alone = embed(server, probe_strings[:MASK_ALONE], 1)
            groups = equal_length_groups(probe_strings, count, 4, MASK_GROUPS)
            singles = {text: embed(server, [text], 1)[0] for group in groups for text in group}
            grouped = np.concatenate([embed(server, g, 4) for _ in range(MASK_REPEATS) for g in groups])
            grouped_alone = np.stack([singles[t] for _ in range(MASK_REPEATS) for g in groups for t in g])
            mask = p_mask(alone, comparison["probe"][:MASK_ALONE], grouped, grouped_alone, TAU)
            details["p_mask"] = {"label": mask.label, **mask.detail}
            vectors["alone"] = embed(server, unique, 1)
            visible = visibility(served, vectors["alone"], TAU)
            parts.append(mechanism_part(mask.label == "mask-bad" or bool(visible), visible))

        if case.backend == "ort":
            longs = long_inputs(probe_strings, count, PAD_REQUESTS, 200, spec.token_limit)
            shorts = probe_strings[: PAD_REQUESTS * 7]
            batched = np.concatenate(
                [embed(server, [longs[r], *shorts[7 * r : 7 * r + 7]], 8)[1:] for r in range(PAD_REQUESTS)]
            )
            pad = p_pad(batched, embed(server, shorts, 1), TAU)
            details["p_pad"] = {"label": pad.label, **pad.detail}
            visible = []
            if case.mechanism == "pad" or pad.label == "pad-bad":
                if "alone" not in vectors:
                    vectors["alone"] = embed(server, unique, 1)
                visible = visibility(served, vectors["alone"], TAU)
            parts.append(mechanism_part(pad.label == "pad-bad" or bool(visible), visible))

    deviant = visibility(served, comparison["task"], TAU)
    scores = {}
    for side, side_vectors in (("reference", comparison["task"]), ("served", served)):
        for task in TASKS:
            encoder = CachedEncoder(_keyed(side_vectors, keyed, index, task), f"embedparity/{case_id}/{side}")
            scores[(side, task)] = score(encoder, task, out / f"{side}-{task}")
    l2 = compare(scores[("reference", "SciFact")], scores[("served", "SciFact")])
    user_facing = "own" if case.reference == "own" else "erf"
    gap = score(
        CachedEncoder(_keyed(arrays[user_facing], keyed, index, "SciFact"), f"embedparity/{case_id}/{user_facing}"),
        "SciFact",
        out / f"{user_facing}-SciFact",
    )
    combined = combine_labels(parts)
    run = {
        "case": case_id,
        "spec": asdict(case),
        "digest": digest,
        "label": combined["label"],
        "gross": combined["gross"],
        "reasons": combined["reasons"],
        "visible": combined["visible"],
        "d_case": len(deviant),
        "d_ref": d_ref,
        "deviant": deviant,
        "l2_p": sign_flip_p(l2.delta, SEED),
        "l2_mean_delta": l2.mean_delta,
        "l2_interval": bootstrap_interval(l2.delta, SEED),
        "s_drop": scores[("reference", "STS12")].main_score - scores[("served", "STS12")].main_score,
        "user_facing_scifact_gap": scores[("served", "SciFact")].main_score - gap.main_score,
        "details": details,
        "max_batch_tokens": budget,
        "machine": machine_record(),
        "seconds": time.time() - started,
    }
    np.savez(out / "vectors.npz", **vectors)
    _write_json(out / "per_query.json", {"query_ids": l2.query_ids, "delta": l2.delta.tolist()})
    _write_json(out / "run.json", run)
    print(json.dumps({k: run[k] for k in ("case", "label", "d_case", "d_ref", "l2_p", "s_drop")}), flush=True)


def gate_report() -> None:
    out = RESULTS / "calibration" / "gate.json"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    runs = {r["case"]: r for r in (json.loads(p.read_text(encoding="utf-8")) for p in out.parent.glob("*/run.json"))}
    missing = sorted(set(CASES) - set(runs))
    if missing:
        raise SystemExit(f"The gate needs all {len(CASES)} cases; missing {missing}")
    adjusted = holm({case: run["l2_p"] for case, run in runs.items()}, FAMILY_SIZE)
    outcomes = [
        CaseOutcome(
            case=case,
            label=run["label"],
            gross=run["gross"],
            d_case=run["d_case"],
            d_ref=run["d_ref"],
            deviant=frozenset(run["deviant"]),
            visible=frozenset(run["visible"]),
            l2_p_adjusted=adjusted[case],
            s_drop=run["s_drop"],
        )
        for case, run in sorted(runs.items())
    ]
    verdict = gate_g1(outcomes)
    l2_only = [o.case for o in outcomes if rule_l2(o.l2_p_adjusted) and not rule_s(o.s_drop)]
    s_only = [o.case for o in outcomes if rule_s(o.s_drop) and not rule_l2(o.l2_p_adjusted)]
    report = {
        "passed": verdict.passed,
        "failures": verdict.failures,
        "cases": {
            o.case: {
                "label": o.label,
                "l1": rule_l1(o.d_case, o.d_ref),
                "l2_p_adjusted": o.l2_p_adjusted,
                "l2": rule_l2(o.l2_p_adjusted),
                "s": rule_s(o.s_drop),
            }
            for o in outcomes
        },
        "c2": {"l2_not_s": l2_only, "s_not_l2": s_only},
    }
    _write_json(out, report)
    print(json.dumps(report, indent=1), flush=True)


def _scifact_corpus_texts(split) -> list[str]:
    return [
        (f"{t} {x}".strip() if t else x.strip())
        for t, x in zip(split["corpus"]["title"], split["corpus"]["text"], strict=True)
    ]


def _price_sample(count: Callable[[str], int], size: int = 200) -> list[str]:
    texts: list[str] = []
    for name in TASKS:
        task = mteb.get_task(name)
        task.load_data()
        if name == "SciFact":
            split = task.dataset["default"]["test"]
            texts += _scifact_corpus_texts(split)
            texts += list(split["queries"]["text"])
        else:
            texts += list(task.dataset["test"]["sentence1"]) + list(task.dataset["test"]["sentence2"])
    ranked = sorted(dict.fromkeys(texts), key=count)
    return [ranked[i] for i in np.linspace(0, len(ranked) - 1, size).round().astype(int)]


def encode_counts(model: str, n: int = 10429, r_encodes: int = 11699) -> tuple[int, int]:
    spec = MODELS[model]
    cases = [c for c in CASES.values() if c.model == model]
    reference = r_encodes + n + (n if spec.bert_family else 0) + (3 * n if model == "labse" else 0)
    # e5-040's tokenizer visibility runs the reference on both id sets of nearly every input
    reference += 2 * n if any(c.case == "e5-040" for c in cases) else 0
    alone = sum(1 for c in cases if c.mechanism in ("mask-883", "pad"))
    served = len(cases) * (n + 1800) + alone * n
    return reference, served


def _budget_path(model: str) -> Path:
    return RESULTS / "calibration" / f"{model}-budget.json"


def _case_budget(case: CaseSpec) -> int | None:
    if not case.budgets:
        return None
    path = _budget_path(case.model)
    if not path.exists():
        raise SystemExit(f"{case.case} needs a token budget: run --budget-check {case.model} first")
    chosen = json.loads(path.read_text(encoding="utf-8"))["chosen"]
    if chosen is None:
        raise SystemExit(f"{case.case}: no candidate budget started every image ({path})")
    return chosen


def budget_check(model: str) -> None:
    out = _budget_path(model)
    if out.exists():
        raise FileExistsError(f"Refusing to reuse {out}")
    spec = MODELS[model]
    cases = [c for c in CASES.values() if c.model == model and c.budgets]
    candidates = cases[0].budgets
    if any(c.budgets != candidates for c in cases):
        raise ValueError(f"{model}: the budgeted cases list different candidates")
    attempts: list[dict[str, Any]] = []
    chosen = None
    for budget in candidates:
        for case in cases:
            mount = fetch_snapshot(spec.name, case.revision) if case.tag in MOUNTED_TAGS else None
            log = RESULTS / "calibration" / f"{model}-budget-logs" / f"{case.case}-{budget}.log"
            try:
                with tei_server(
                    TEI_IMAGE.format(tag=case.tag),
                    _image_digests()[case.tag],
                    spec.name,
                    case.revision,
                    _free_port(),
                    log,
                    mount=mount,
                    cpus=MACHINE.cpu_set,
                    memory=MACHINE.memory,
                    max_batch_tokens=budget,
                ) as server:
                    embed(server, ["The cat sits on the mat.", "Dogs run.", "Le chat dort.", "Proteins fold."], 4)
            except ContainerOutOfMemory as error:
                attempts.append(
                    {"case": case.case, "budget": budget, "started": False, "error": str(error).splitlines()[0]}
                )
                print(f"{case.case}: killed for memory at {budget} tokens", flush=True)
                break
            attempts.append({"case": case.case, "budget": budget, "started": True})
            print(f"{case.case}: started at {budget} tokens", flush=True)
        else:
            chosen = budget
            break
    _write_json(
        out,
        {
            "model": model,
            "candidates": candidates,
            "attempts": attempts,
            "chosen": chosen,
            "machine": machine_record(),
        },
    )
    if chosen is None:
        raise SystemExit(f"{model}: no candidate budget in {candidates} started every image")
    print(f"{model}: every budgeted image starts at {chosen} tokens", flush=True)


def price(model: str) -> None:
    spec = MODELS[model]
    base = load_reference_model(fetch_snapshot(spec.name, spec.revision), device=MACHINE.device)
    tokenizer = base[0].tokenizer
    sample = _price_sample(lambda text: len(tokenizer(text)["input_ids"]))
    started = time.perf_counter()
    encode_reference(base, sample, 32)
    reference_rate = len(sample) / (time.perf_counter() - started)
    case = next(c for c in CASES.values() if c.model == model and c.tag == "1.10.1")
    digest = _image_digests()[case.tag]
    log = RESULTS / "price" / model / "tei.log"
    with tei_server(
        TEI_IMAGE.format(tag=case.tag),
        digest,
        spec.name,
        case.revision,
        _free_port(),
        log,
        cpus=MACHINE.cpu_set,
        memory=MACHINE.memory,
        max_batch_tokens=_case_budget(case),
    ) as server:
        embed(server, sample[:8], min(8, case.request_batch))
        started = time.perf_counter()
        embed(server, sample, case.request_batch)
        served_rate = len(sample) / (time.perf_counter() - started)
    reference_encodes, served_encodes = encode_counts(model)
    hours = (reference_encodes / reference_rate + served_encodes / served_rate) / 3600
    report = {
        "model": spec.name,
        "reference_texts_per_s": reference_rate,
        "tei_texts_per_s": served_rate,
        "reference_encodes": reference_encodes,
        "tei_encodes": served_encodes,
        "hours": hours,
        "machine": machine_record(),
    }
    _write_json(RESULTS / "price" / model / "price.json", report)
    print(json.dumps(report, indent=1), flush=True)


def machine_record() -> dict[str, Any]:
    record: dict[str, Any] = {
        "code": os.environ.get("EMBEDPARITY_CODE", "unrecorded"),
        "device": MACHINE.device,
        "cpus": list(MACHINE.cpus),
        "memory": MACHINE.memory,
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
    }
    if MACHINE.device == "cuda":
        record |= {
            "attention": MACHINE.attention,
            "gpu": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "torch_cuda": torch.version.cuda,
            "fp32_precision": {
                "global": torch.backends.fp32_precision,
                "matmul": torch.backends.cuda.matmul.fp32_precision,
                "cudnn": torch.backends.cudnn.fp32_precision,
            },
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            "sdp": {
                "math": torch.backends.cuda.math_sdp_enabled(),
                "efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
                "flash": torch.backends.cuda.flash_sdp_enabled(),
                "cudnn": torch.backends.cuda.cudnn_sdp_enabled(),
            },
            "cublas_workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        }
    return record


def configure_cuda(attention: str) -> dict[str, Any]:
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before Python starts; deterministic cuBLAS needs it")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"Expected exactly one visible CUDA device, found {torch.cuda.device_count()}")
    torch.backends.fp32_precision = "ieee"
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(attention == "efficient")
    torch.backends.cuda.enable_math_sdp(attention == "math")
    record = machine_record()
    expected = {
        "fp32_precision": {"global": "ieee", "matmul": "ieee", "cudnn": "ieee"},
        "deterministic": True,
        "deterministic_warn_only": False,
        "sdp": {"math": attention == "math", "efficient": attention == "efficient", "flash": False, "cudnn": False},
    }
    wrong = {key: record[key] for key, value in expected.items() if record[key] != value}
    if wrong:
        raise RuntimeError(f"CUDA settings did not read back as set: {wrong}")
    print(json.dumps(record), flush=True)
    return record


def _texts_sha256(texts: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()


def sample_cpu(model: str) -> None:
    if MACHINE.device != "cpu":
        raise RuntimeError("--sample-cpu computes the CPU side of gate G and runs with EMBEDPARITY_DEVICE=cpu")
    out = GATE_DIR / f"{model}-cpu.npz"
    if out.exists():
        raise FileExistsError(f"Refusing to reuse {out}")
    spec = MODELS[model]
    base = load_reference_model(fetch_snapshot(spec.name, spec.revision), device="cpu")
    tokenizer = base[0].tokenizer
    sample = _price_sample(lambda text: len(tokenizer(text)["input_ids"]))
    vectors = encode_reference(base, sample, 32)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, vectors=vectors, texts=np.array(sample), texts_sha256=np.array(_texts_sha256(sample)))
    print(f"{model}: {vectors.shape} CPU sample vectors written to {out}", flush=True)


def gate_gpu(model: str) -> bool:
    out = GATE_DIR / f"{model}-{MACHINE.attention}.json"
    if out.exists():
        raise FileExistsError(f"Refusing to reuse {out}")
    spec = MODELS[model]
    snapshot = fetch_snapshot(spec.name, spec.revision)
    record: dict[str, Any] = {"model": model}
    if model == "labse":
        ref = _reference_dir(model)
        cpu = np.load(ref / "arrays.npz")
        cpu_scores = json.loads((ref / "reproduce.json").read_text(encoding="utf-8"))["R"]
        run = run_mteb_reference(
            spec.name, spec.revision, TASKS, GATE_DIR / f"{model}-{MACHINE.attention}" / "R", device=MACHINE.device
        )
        keyed, unique = _task_strings(run.calls)
        if unique != json.loads((ref / "strings.json").read_text(encoding="utf-8"))["unique"]:
            raise ValueError("The gate run embedded different strings from the CPU reference")
        base = load_reference_model(snapshot, device=MACHINE.device)
        twice = [encode_reference(base, unique[:200], 32) for _ in range(2)]
        published_gap = {task: abs(run.scores[task] - spec.published[task]) for task in TASKS}
        rows = visibility(_first_vectors(run.calls, keyed, unique), cpu["erf"], TAU)
        floor_rows = visibility(encode_reference(base, unique, 1), cpu["floor"], TAU)
        record |= {
            "below_tau": len(rows),
            "below_tau_rows": rows,
            "below_tau_floor": len(floor_rows),
            "below_tau_floor_rows": floor_rows,
            "identical_twice": bool(np.array_equal(*twice)),
            "scores": run.scores,
            "published_gap": published_gap,
            "gpu_minus_cpu": {task: run.scores[task] - cpu_scores[task] for task in TASKS},
        }
        passed = (
            record["below_tau"] == 0
            and record["below_tau_floor"] == 0
            and record["identical_twice"]
            and all(gap <= REPRODUCTION_TOLERANCE for gap in published_gap.values())
        )
    else:
        cpu = np.load(GATE_DIR / f"{model}-cpu.npz")
        texts = [str(text) for text in cpu["texts"]]
        if _texts_sha256(texts) != str(cpu["texts_sha256"]):
            raise ValueError(f"{model}: the CPU sample's texts do not match its recorded sha256")
        base = load_reference_model(snapshot, device=MACHINE.device)
        twice = [encode_reference(base, texts, 32) for _ in range(2)]
        rows = visibility(twice[0], cpu["vectors"], TAU)
        record |= {"below_tau": len(rows), "below_tau_rows": rows, "identical_twice": bool(np.array_equal(*twice))}
        passed = record["below_tau"] == 0 and record["identical_twice"]
    record |= {"passed": passed, "machine": machine_record()}
    _write_json(out, record)
    print(json.dumps(record, indent=1, default=float), flush=True)
    return passed


def memory_probe(model: str) -> None:
    if MACHINE.device != "cuda":
        raise RuntimeError("--memory-probe measures CUDA memory and runs with EMBEDPARITY_DEVICE=cuda")
    out = GATE_DIR / f"{model}-memory-{MACHINE.attention}.json"
    if out.exists():
        raise FileExistsError(f"Refusing to reuse {out}")
    spec = MODELS[model]
    base = load_reference_model(fetch_snapshot(spec.name, spec.revision), device="cuda")
    tokenizer = base[0].tokenizer
    task = mteb.get_task("SciFact")
    task.load_data()
    texts = _scifact_corpus_texts(task.dataset["default"]["test"])
    longest = sorted(texts, key=lambda text: len(tokenizer(text)["input_ids"]), reverse=True)[:32]
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    # Running out of memory is the measurement that sends Qwen3 to the efficient backend, so it is recorded
    try:
        encode_reference(base, longest, 32)
        oom = False
    except torch.OutOfMemoryError:
        oom = True
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    record = {
        "model": model,
        "attention": MACHINE.attention,
        "oom": oom,
        "tokens_max": len(tokenizer(longest[0])["input_ids"]),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "device_total_gib": total / 2**30,
        "device_used_gib": (total - free) / 2**30,
        "seconds": time.perf_counter() - started,
        "machine": machine_record(),
    }
    _write_json(out, record)
    print(json.dumps(record, indent=1, default=float), flush=True)


def set_aside(path: Path) -> None:
    if path.exists():
        target = RESULTS / "incomplete" / f"{path.name}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
        target.parent.mkdir(parents=True, exist_ok=True)
        path.rename(target)
        print(f"{path} was left by an earlier attempt without its completion file; moved to {target}", flush=True)


def run_stage(stage: str, only: Sequence[str] = ()) -> None:
    if MACHINE.device == "cuda":
        for path in (
            GATE_DIR / "labse-math.json",
            *(GATE_DIR / f"{m}-{MACHINE.attention}.json" for m in STAGES[stage]),
        ):
            if not path.exists():
                raise SystemExit(f"No gate file at {path}; run --gate-gpu first")
            if not json.loads(path.read_text(encoding="utf-8"))["passed"]:
                raise SystemExit(f"Gate G did not pass ({path}); that reference stays on CPU")
    for model in STAGES[stage]:
        cases = [c.case for c in CASES.values() if c.model == model and (not only or c.case in only)]
        if not cases:
            continue
        if any(c.budgets for c in CASES.values() if c.model == model) and not _budget_path(model).exists():
            budget_check(model)
        if (_reference_dir(model) / "arrays.npz").exists():
            print(f"{model}: reference already complete, skipped", flush=True)
        else:
            set_aside(_reference_dir(model))
            reproduce(model)
        for case in cases:
            if (RESULTS / "calibration" / case / "run.json").exists():
                print(f"{case}: already run, skipped", flush=True)
            else:
                set_aside(RESULTS / "calibration" / case)
                run_case(case)


def limit_cpus(cpus: Sequence[int]) -> None:
    os.sched_setaffinity(0, set(cpus))
    torch.set_num_threads(len(cpus))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m embedparity.calibrate")
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--pull", action="store_true")
    command.add_argument("--price", choices=sorted(MODELS))
    command.add_argument("--reproduce", choices=sorted(MODELS))
    command.add_argument("--stage", choices=sorted(STAGES))
    command.add_argument("--case", choices=sorted(CASES))
    command.add_argument("--gate", action="store_true")
    command.add_argument("--sample-cpu", choices=("e5", "qwen3"))
    command.add_argument("--gate-gpu", choices=("e5", "labse", "qwen3"))
    command.add_argument("--memory-probe", choices=("qwen3",))
    command.add_argument("--budget-check", choices=("qwen3",))
    parser.add_argument("--only", default="")
    args = parser.parse_args(argv)
    only = tuple(case for case in args.only.split(",") if case)
    unknown = [case for case in only if case not in CASES]
    if unknown or (only and not args.stage):
        parser.error(f"--only takes cases of --stage, got {args.only!r}")
    limit_cpus(MACHINE.cpus)
    if MACHINE.device == "cuda":
        configure_cuda(MACHINE.attention)
    if args.pull:
        pull()
    elif args.price:
        price(args.price)
    elif args.reproduce:
        reproduce(args.reproduce)
    elif args.stage:
        run_stage(args.stage, only)
    elif args.case:
        run_case(args.case)
    elif args.sample_cpu:
        sample_cpu(args.sample_cpu)
    elif args.gate_gpu:
        if not gate_gpu(args.gate_gpu):
            raise SystemExit(1)
    elif args.memory_probe:
        memory_probe(args.memory_probe)
    elif args.budget_check:
        budget_check(args.budget_check)
    else:
        gate_report()


if __name__ == "__main__":
    main()

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import HfHubHTTPError
from transformers import AutoTokenizer

from embedparity.core import engines
from embedparity.core.engines import registry_digest
from embedparity.core.held_out import download_held_out
from embedparity.core.machine import machine_record, write_json
from embedparity.core.reference import encode_reference, fetch_snapshot, load_reference_model
from embedparity.hunt import models
from embedparity.hunt.attack.flags import configs, parse_help, select
from embedparity.hunt.attack.flags import summary as flag_summary
from embedparity.hunt.attack.inputs import Probe, generate
from embedparity.hunt.base import (
    PINS,
    ROOT,
    flags_path,
    hunt_pins,
    inputs_path,
    load_probes,
    local_copy,
    model,
    run_limits,
)
from embedparity.hunt.judge import own_code
from embedparity.hunt.judge.own_reference import encode_floor
from embedparity.v1.study import PINS as PHASE3_PINS
from embedparity.v1.study import load_pins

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
# The longest probe is 8 times this, so a model with a limit of 8,192 is still sent texts it must cut
LENGTH_CAP = 2048
HELP = {
    "tei": ("--help",),
    "vllm": ("--help=all",),
    "sglang": ("python3", "-m", "sglang.launch_server", "--help"),
    "ollama": ("serve", "--help"),
    "llamacpp": ("--help",),
}


def build_pins() -> dict[str, Any]:
    phase3 = load_pins(PHASE3_PINS)
    where = {}
    for place, engines_here in IMAGES.items():
        where[place] = {
            engine: {"images": {role: f"{tag}@{registry_digest(tag)}" for role, tag in tags.items()}}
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


def within_vocabulary(tokenizer: Any, probes: list[Probe], size: int | None) -> tuple[list[Probe], list[str]]:
    if size is None:
        return probes, []
    ids = tokenizer([probe.text for probe in probes], add_special_tokens=False)["input_ids"]
    fits = [max(row, default=0) < size for row in ids]
    return (
        [probe for probe, ok in zip(probes, fits, strict=True) if ok],
        [probe.id for probe, ok in zip(probes, fits, strict=True) if not ok],
    )


def make_inputs(key: str) -> None:
    entry = model(hunt_pins(), key)
    tokenizer = AutoTokenizer.from_pretrained(entry["name"], revision=entry["revision"])
    probes = generate(tokenizer, min(entry["token_limit"], LENGTH_CAP), download_held_out())
    known = json.loads(
        Path(hf_hub_download(entry["name"], "config.json", revision=entry["revision"])).read_text("utf-8")
    )
    probes, unknown = within_vocabulary(tokenizer, probes, known.get("vocab_size"))
    if unknown:
        # EmbeddingGemma's tokenizer has an image token its text model has no row for; no reference can read it
        print(json.dumps({"key": key, "left out, no row in the model": unknown}, ensure_ascii=False), flush=True)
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
    limit = entry["token_limit"]
    out.parent.mkdir(parents=True, exist_ok=True)
    made_by: dict[str, Any] = {"code": "transformers"}
    if own_code.ships_code(snapshot):
        # A model that ships its code is what that code computes; its card loads it that way (FINDINGS P7)
        local, gpu = own_code.with_code(local_copy(key, snapshot), entry.get("code", {})), device.startswith("cuda")
        own = own_code.encode(local, texts, out.with_suffix(".own"), run_limits(gpu), gpu)
        ids, counts = own.ids, [min(len(i), own.limit) for i in own.ids]
        arrays = {"ref": own.ref, "floor": own.floor}
        made_by = {"code": "the model's own", **own.packages}
    else:
        reference_model = load_reference_model(snapshot, device=device)
        tokenizer = AutoTokenizer.from_pretrained(str(snapshot))
        ids = [tokenizer(t, add_special_tokens=True)["input_ids"] for t in texts]
        counts = [
            len(tokenizer(t, add_special_tokens=True, truncation=True, max_length=limit)["input_ids"]) for t in texts
        ]
        ref = encode_reference(reference_model, texts, 1)

        def again(chosen: list[str], batch: int) -> np.ndarray:
            return encode_reference(reference_model, chosen, batch)

        arrays = {"ref": ref, "floor": encode_floor(again, texts, [len(i) for i in ids], ref)}
    arrays["counts"] = np.asarray(counts, dtype=np.int64)
    np.savez(out, **arrays)
    write_json(out.with_suffix(".ids.json"), ids)
    write_json(
        out.with_suffix(".json"),
        {"model": entry["name"], "revision": entry["revision"], "machine": machine_record(), "made_by": made_by},
    )
    print(json.dumps({"key": key, "shape": list(arrays["ref"].shape), "out": str(out)}), flush=True)


def read_help(where: str, engine: str) -> Path:
    path = ROOT / "flags" / "help" / f"{where}-{engine}.txt"
    if not path.exists():
        image = hunt_pins()["where"][where][engine]["images"]["serve"]
        # Settings can depend on the device the engine sees, so its help is read where it will run
        place = run_limits(where == "box", where)
        text = engines._docker("run", "--rm", *place, image, *HELP[engine])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return path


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
    write_json(path, payload)
    print(
        json.dumps({"engine": engine, "preserving": len(preserving), "changing": len(changing), "configs": len(built)})
    )


def add_model(key: str, name: str, revision: str, why: str) -> None:
    pins = hunt_pins()
    if any(entry["key"] == key or entry["name"] == name for entry in pins["models"]):
        raise ValueError(f"{key} or {name} is already pinned")
    limit = models.token_limit(name, revision)
    code = models.code_pins(name, revision)
    entry = {"key": key, "name": name, "revision": revision, "token_limit": limit, "why": why}
    pins["models"].append({**entry, **({"code": code} if code else {})})
    write_json(PINS, pins)
    print(json.dumps(pins["models"][-1]), flush=True)


def run_cover(gpu_bytes: float) -> None:
    out = PINS.parent / "cover.json"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    saved = sorted(models.COVER.glob("listing-*.json"))
    if not saved:
        raise FileNotFoundError(f"No listing in {models.COVER}; run the fields command first")
    listed = json.loads(saved[-1].read_text(encoding="utf-8"))

    def modules_of(name: str, revision: str) -> list[dict[str, Any]] | None:
        try:
            return json.loads(Path(hf_hub_download(name, "modules.json", revision=revision)).read_text("utf-8"))
        except (HfHubHTTPError, ValueError):
            # A gated or broken repository has no modules to read; it is left out with the rest it cannot use
            return None

    def bytes_of(name: str, revision: str) -> int | None:
        files = HfApi().model_info(name, revision=revision, files_metadata=True).siblings or []
        weights = [f for f in files if f.rfilename.endswith(".safetensors")] or [
            f for f in files if f.rfilename.endswith(".bin")
        ]
        return sum(f.size or 0 for f in weights) or None

    result = models.cover(listed, gpu_bytes, modules_of, bytes_of)
    pins = hunt_pins()
    pinned = set()
    for entry in pins["models"]:
        config = json.loads(
            Path(hf_hub_download(entry["name"], "config.json", revision=entry["revision"])).read_text()
        )
        pinned.add("/".join(config.get("architectures") or []))
    stamp = time.strftime("%Y-%m-%d", time.gmtime())
    added = []
    for rank, group in enumerate(result["groups"], 1):
        group["already_pinned"] = group["architectures"] in pinned
        if group["already_pinned"] or group["pick"] is None:
            continue
        taken = {entry["key"] for entry in hunt_pins()["models"]}
        key = models.pin_key(group["pick"]["name"], taken)
        why = f"cover rank {rank} of {len(result['groups'])}, {stamp}"
        add_model(key, group["pick"]["name"], group["pick"]["revision"], why)
        added.append(key)
    write_json(out, {"listing": str(saved[-1]), "built": stamp, **result, "added": added})
    print(json.dumps({"covered": result["covered"], "groups": len(result["groups"]), "added": added}), flush=True)

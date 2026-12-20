from __future__ import annotations

import json
import re
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import HfHubHTTPError, HFValidationError

from embedparity.hunt.judge.own_code import code_repos

ID = re.compile(r"(?<![\w./-])([A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]+)(?![\w/-])")
NAMED = re.compile(r"embed|pooling", re.IGNORECASE)
SUFFIXES = (".md", ".mdx", ".rst", ".py", ".rs", ".go", ".ipynb")
TASKS = ("sentence-similarity", "feature-extraction")
COVER = Path("results") / "hunt" / "cover"
# DESIGN-HUNT 14.17.1: the Hub's most-downloaded models tagged sentence-transformers, read once and kept
LISTED = 1000


def mentioned(source: Path) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for path in sorted(p for p in source.rglob("*") if p.suffix in SUFFIXES and p.is_file()):
        where = str(path.relative_to(source))
        if NAMED.search(where):
            for name in set(ID.findall(path.read_text(encoding="utf-8", errors="replace"))):
                found.setdefault(name, []).append(where)
    return found


def advertised(source: Path) -> list[dict[str, Any]]:
    api, out = HfApi(), []
    for name, files in sorted(mentioned(source).items()):
        try:
            info = api.model_info(name)
        except (HfHubHTTPError, HFValidationError):
            # Most matches are paths or import names, not models
            continue
        if info.pipeline_tag in TASKS or info.library_name == "sentence-transformers":
            out.append({"name": info.id, "revision": info.sha, "downloads": info.downloads or 0, "files": files})
    return sorted(out, key=lambda entry: -entry["downloads"])


def token_limit(name: str, revision: str) -> int:
    files = set(HfApi().list_repo_files(name, revision=revision))
    for file, field in (
        ("sentence_bert_config.json", "max_seq_length"),
        ("tokenizer_config.json", "model_max_length"),
    ):
        if file in files:
            path = Path(hf_hub_download(name, file, revision=revision))
            value = json.loads(path.read_text(encoding="utf-8")).get(field)
            if value and value < 1e9:
                return int(value)
    raise ValueError(f"{name}@{revision} states no length limit")


def code_pins(name: str, revision: str) -> dict[str, str]:
    config = json.loads(Path(hf_hub_download(name, "config.json", revision=revision)).read_text(encoding="utf-8"))
    # Code kept in another repository is loaded from its head, so the head on the day of pinning is recorded
    return {repo: HfApi().model_info(repo).sha for repo in sorted(code_repos(config))}


def listing(limit: int = LISTED) -> list[dict[str, Any]]:
    expand = ["config", "downloads", "safetensors", "siblings", "sha", "gated"]
    found = HfApi().list_models(filter="sentence-transformers", sort="downloads", limit=limit, expand=expand)
    return [
        {
            "name": m.id,
            "revision": m.sha,
            "downloads": m.downloads or 0,
            "architectures": list((m.config or {}).get("architectures") or []),
            "gated": bool(m.gated),
            "parameters": m.safetensors.total if m.safetensors else None,
            "files": sorted(s.rfilename for s in (m.siblings or [])),
        }
        for m in found
    ]


def count_values(
    listed: list[dict[str, Any]], read: Callable[[str, str], dict[str, Any]]
) -> tuple[dict[str, list[list[Any]]], dict[str, str]]:
    counts: dict[str, Counter] = {}
    skipped: dict[str, str] = {}
    for entry in listed:
        if entry["gated"] or "config.json" not in entry["files"]:
            skipped[entry["name"]] = "gated" if entry["gated"] else "no config.json"
            continue
        try:
            config = read(entry["name"], entry["revision"])
        except (HfHubHTTPError, ValueError) as error:
            skipped[entry["name"]] = f"{type(error).__name__}: {error}"
            continue
        for field, value in config.items():
            if isinstance(value, (bool, int, float, str)):
                # json keeps true and 1 apart; a Counter would fold them together
                counts.setdefault(field, Counter())[json.dumps(value)] += 1
    fields = {
        field: [[json.loads(value), n] for value, n in sorted(seen.items(), key=lambda pair: (-pair[1], pair[0]))]
        for field, seen in sorted(counts.items())
    }
    return fields, skipped


def make_field_values(limit: int = LISTED) -> Path:
    stamp = time.strftime("%Y-%m-%d", time.gmtime())
    listing_path, fields_path = COVER / f"listing-{stamp}.json", COVER / f"fields-{stamp}.json"
    for path in (listing_path, fields_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
    listed = listing(limit)
    COVER.mkdir(parents=True, exist_ok=True)
    listing_path.write_text(json.dumps(listed, ensure_ascii=False), encoding="utf-8")

    def read(name: str, revision: str) -> dict[str, Any]:
        return json.loads(Path(hf_hub_download(name, "config.json", revision=revision)).read_text("utf-8"))

    fields, skipped = count_values(listed, read)
    payload = {"listing": str(listing_path), "listed": len(listed), "skipped": skipped, "fields": fields}
    fields_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"listed": len(listed), "skipped": len(skipped), "fields": len(fields)}), flush=True)
    return fields_path


def field_values(folder: Path = COVER) -> dict[str, list[Any]]:
    # The newest count is the one searched with; with none on disk no config field is changed
    saved = sorted(folder.glob("fields-*.json"))
    if not saved:
        return {}
    fields = json.loads(saved[-1].read_text(encoding="utf-8"))["fields"]
    return {field: [value for value, _ in values] for field, values in fields.items()}


# DESIGN-HUNT 14.17.1: architectures are taken in order of use until they hold this share of it
COVERED = 0.95
# A model is pinned when its float32 weights take at most this share of the GPU, the rest left to the engine
FIT_SHARE = 0.8


def dense(modules: list[dict[str, Any]]) -> bool:
    kinds = [str(module.get("type", "")) for module in modules]
    return any(k.endswith("Pooling") and "Splade" not in k and "Sparse" not in k for k in kinds)


def cover(
    listed: list[dict[str, Any]],
    gpu_bytes: float,
    modules_of: Callable[[str, str], list[dict[str, Any]] | None],
    bytes_of: Callable[[str, str], int | None],
) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for entry in listed:
        modules = modules_of(entry["name"], entry["revision"]) if "modules.json" in entry["files"] else None
        if entry["architectures"] and modules is not None and dense(modules):
            groups.setdefault("/".join(entry["architectures"]), []).append(entry)
    whole = sum(entry["downloads"] for members in groups.values() for entry in members)
    ranked = sorted(groups.items(), key=lambda item: (-sum(e["downloads"] for e in item[1]), item[0]))
    out, running = [], 0
    for architecture, members in ranked:
        if whole and running / whole >= COVERED:
            break
        share = sum(entry["downloads"] for entry in members)
        running += share
        pick, dropped = None, {}
        for entry in sorted(members, key=lambda e: (-e["downloads"], e["name"])):
            # Without a parameter count the weight files are read as two bytes a parameter, the larger guess
            parameters = entry["parameters"] or (bytes_of(entry["name"], entry["revision"]) or 0) / 2 or None
            if entry["gated"]:
                dropped[entry["name"]] = "gated, and a box holds no login"
            elif parameters is None:
                dropped[entry["name"]] = "no size known"
            elif parameters * 4 > FIT_SHARE * gpu_bytes:
                dropped[entry["name"]] = f"{parameters:.0f} parameters do not fit {gpu_bytes:.0f} bytes in float32"
            else:
                pick = {**{k: entry[k] for k in ("name", "revision", "downloads")}, "parameters": parameters}
                break
        out.append(
            {
                "architectures": architecture,
                "downloads": share,
                "share": share / whole,
                "cumulative": running / whole,
                "pick": pick,
                "dropped": dropped,
            }
        )
    return {
        "gpu_bytes": gpu_bytes,
        "dense_downloads": whole,
        "covered": running / whole if whole else 0.0,
        "groups": out,
    }


def pin_key(name: str, taken: set[str]) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", name.split("/")[-1].lower()).strip("-")
    key, number = base, 2
    while key in taken:
        key, number = f"{base}-{number}", number + 1
    return key

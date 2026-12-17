from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

REPOS = {
    "tei": "huggingface/text-embeddings-inference",
    "vllm": "vllm-project/vllm",
    "sglang": "sgl-project/sglang",
    "ollama": "ollama/ollama",
    "llamacpp": "ggml-org/llama.cpp",
}
# DESIGN-HUNT 8 step 3: the words each oracle's failure is described with in a report
ORACLE_WORDS = {
    "R": ["embedding different sentence-transformers", "embedding wrong results", "embeddings mismatch"],
    "S1": ["embedding batch different", "batch size changes embedding"],
    "S2": ["embedding order batch", "embedding batch order different"],
    "S3": ["embedding nondeterministic", "embedding not deterministic"],
    "S4": ["embedding concurrent requests", "embedding under load"],
    "S5": ["embedding prefix cache", "embedding cache wrong"],
    "S6": ["embedding duplicate inputs batch", "same input batch different embedding"],
    "S7": ["embedding nan", "embedding zero vector"],
    "N": ["embedding normalize", "embedding norm"],
    "T": ["tokenizer mismatch embedding", "tokenize different transformers"],
    "U": ["prompt_tokens usage embedding", "token count embedding"],
    "D": ["embedding dimensions matryoshka", "dimensions normalize"],
    "E": ["embedding base64 encoding_format", "encoding_format float base64"],
    "P": ["embedding different endpoint", "embedding backend different results", "embedding cache on off different"],
    "A": ["setting ignored embedding", "pooling ignored", "config not applied embedding"],
    "C": ["embedding cancelled request", "embedding client disconnect", "embedding concurrent requests wrong"],
}
SEARCH_LIMIT = 30
# GitHub's search API allows 30 requests a minute for an authenticated user
PAUSE_S = 2.5
RETRY_AFTER_S = (10, 30, 60, 120)


@dataclass(frozen=True)
class Signature:
    engine: str
    oracle: str
    flag: str | None
    family: str | None
    architecture: str | None
    model: str | None


@dataclass(frozen=True)
class Candidate:
    kind: str
    number: int
    title: str
    state: str
    created: str
    url: str
    query: str
    body: str = ""


def queries(signature: Signature) -> list[str]:
    # The dimensions pass fails by its width, which nobody reports in the words for NaN
    oracle = "D" if signature.oracle == "S7/dimensions" else signature.oracle
    base = ORACLE_WORDS[oracle.split("-")[0].split("/")[0]]
    out = list(base)
    if signature.flag:
        name = signature.flag.lstrip("-")
        out += [f"{name} embedding", f"{name.replace('-', ' ')} embedding"]
    if signature.architecture:
        out.append(f"{signature.architecture} embedding wrong")
    if signature.model:
        out.append(signature.model.split("/")[-1])
    if signature.family and signature.family not in ("natural",):
        out.append(f"embedding {signature.family}")
    return list(dict.fromkeys(out))


def _gh(args: Sequence[str]) -> list[dict[str, Any]]:
    for wait in (*RETRY_AFTER_S, None):
        process = subprocess.run(["gh", *args], capture_output=True, text=True)
        if process.returncode == 0:
            return json.loads(process.stdout)
        # A dropped connection or a rate limit passes; a search skipped for one would read as "no report found"
        if wait is not None:
            print(f"gh failed, trying again in {wait} s: {process.stderr.strip()}", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"gh {' '.join(args)} failed with {process.returncode}:\n{process.stdout}{process.stderr}")


def search(
    repo: str, terms: Sequence[str], run: Callable[[Sequence[str]], list[dict[str, Any]]] = _gh
) -> list[Candidate]:
    found: dict[tuple[str, int], Candidate] = {}
    fields = "number,title,state,createdAt,url,body"
    for term in terms:
        for kind in ("issues", "prs"):
            # gh quotes an argument that holds spaces, which finds only that exact phrase, so each word goes alone
            rows = run(["search", kind, *term.split(), "--repo", repo, "--limit", str(SEARCH_LIMIT), "--json", fields])
            for row in rows:
                key = (kind, int(row["number"]))
                found.setdefault(
                    key,
                    Candidate(
                        kind,
                        key[1],
                        row["title"],
                        row["state"],
                        row["createdAt"],
                        row["url"],
                        term,
                        row.get("body") or "",
                    ),
                )
            time.sleep(PAUSE_S)
    return sorted(found.values(), key=lambda c: (c.kind, -c.number))

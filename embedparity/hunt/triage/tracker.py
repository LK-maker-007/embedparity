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
SEARCH_LIMIT = 30
# GitHub's search API allows 30 requests a minute for an authenticated user
PAUSE_S = 2.5
RETRY_AFTER_S = (10, 30, 60, 120)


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

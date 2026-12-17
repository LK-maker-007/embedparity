from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from typing import Any

from embedparity.hunt.triage.tracker import PAUSE_S, REPOS, Candidate, Signature, _gh, queries, search

CONTROL = "embedding"
READ_COMMENTS = 20
MATCH = "every word"
VERDICTS = ("known", "by design", "false alarm", "no report found")
# What a user would call each change the cause finder can name
PLAIN_WORDS = {
    "direction": ["is_causal embedding", "bidirectional embedding", "causal attention embedding"],
    "pooling": ["mean pooling", "pooling ignored"],
    "limit": ["truncation max_seq_length", "embedding max length"],
    "tokens": ["special tokens embedding", "eos token embedding", "add_special_tokens embedding"],
    "activation": ["gelu tanh embedding"],
    "dense": ["Dense module sentence-transformers"],
    "normalise": ["normalize embedding"],
    "positions": ["position_ids padding", "position ids pad token"],
    "normalised in": ["normalize float32 embedding", "normalize bfloat16", "embedding unit length"],
}


def terms(entry: Mapping[str, Any], architecture: str | None, name: str) -> list[str]:
    config = entry["config"]
    family = entry["family"] or None
    signature = Signature(entry["engine"], entry["oracle"], config.get("changed"), family, architecture, name)
    out = queries(signature)
    for setting in (entry.get("imitate") or {}).get("cause") or {}:
        out += PLAIN_WORDS[setting]
    out += [str(next(iter(entry["request"])))] if entry["request"] else []
    return list(dict.fromkeys(out))


def words(entry: Mapping[str, Any], searched: Sequence[str]) -> set[str]:
    cause = json.dumps((entry.get("imitate") or {}).get("cause") or {})
    text = " ".join([*searched, cause, entry["oracle"], str(entry["config"].get("changed"))])
    return {word for word in re.findall(r"[a-z0-9_.-]{4,}", text.lower()) if word not in ("embedding", "none")}


def comments(repo: str, number: int) -> list[dict[str, Any]]:
    return _gh(["api", f"repos/{repo}/issues/{number}/comments?per_page=100"])


def verify(
    entry: Mapping[str, Any],
    architecture: str | None,
    name: str,
    run: Callable[[Sequence[str]], list[dict[str, Any]]] = _gh,
    read: Callable[[str, int], list[dict[str, Any]]] = comments,
) -> dict[str, Any]:
    repo = REPOS[entry["engine"]]
    if not search(repo, [CONTROL], run):
        # An empty control means the search itself is broken, so it can say nothing about this finding
        raise RuntimeError(f"{repo}: the control search for {CONTROL!r} returned nothing")
    searched = terms(entry, architecture, name)
    sought = words(entry, searched)

    def rank(text: str) -> int:
        found = text.lower()
        return sum(word in found for word in sought)

    found: list[Candidate] = search(repo, searched, run)
    ordered = sorted(found, key=lambda c: (-rank(f"{c.title} {c.body}"), -c.number))
    saved = []
    for position, candidate in enumerate(ordered):
        said: list[str] = []
        if position < READ_COMMENTS:
            said = [f"{c['user']['login']} {c['created_at']}: {c['body']}" for c in read(repo, candidate.number)]
            time.sleep(PAUSE_S / 10)
        score = rank(" ".join([candidate.title, candidate.body, *said]))
        saved.append({**asdict(candidate), "comments": said, "words_found": score})
    saved.sort(key=lambda c: (-c["words_found"], -c["number"]))
    return {
        "repo": repo,
        "searched": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "match": MATCH,
        "terms": searched,
        "words": sorted(sought),
        "candidates": saved,
    }

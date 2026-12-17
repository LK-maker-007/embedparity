from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from typing import Any

from embedparity.hunt.triage.tracker import PAUSE_S, REPOS, Candidate, Signature, _gh, queries, search

CONTROL = "embedding"
READ_COMMENTS = 60
MATCH = "every word, best passage"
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


def naming(entry: Mapping[str, Any]) -> set[str]:
    # The setting, the request field and the cause say where the fault is; the oracle's words only say what happened
    cause = json.dumps((entry.get("imitate") or {}).get("cause") or {})
    text = " ".join([str(entry["config"].get("changed") or ""), *map(str, entry.get("request") or {}), cause])
    found = set(re.findall(r"[a-z0-9_.-]{4,}", text.lower()))
    return found | {part for word in found for part in re.split(r"[-_.]", word) if len(part) >= 4}


def words(entry: Mapping[str, Any], searched: Sequence[str]) -> set[str]:
    cause = json.dumps((entry.get("imitate") or {}).get("cause") or {})
    text = " ".join([*searched, cause, entry["oracle"], str(entry["config"].get("changed"))])
    return {word for word in re.findall(r"[a-z0-9_.-]{4,}", text.lower()) if word != "none"}


def comments(repo: str, number: int, kind: str) -> list[dict[str, Any]]:
    said = _gh(["api", f"repos/{repo}/issues/{number}/comments?per_page=100"])
    if kind == "prs":
        # A reviewer's remark on one line of code is kept apart; SGLang's cache fault was named in one (FINDINGS N21)
        said += _gh(["api", f"repos/{repo}/pulls/{number}/comments?per_page=100"])
    return said


def passages(candidate: Candidate, said: Sequence[str]) -> list[str]:
    return [part.strip() for part in [*re.split(r"\n\s*\n", candidate.body), *said] if part.strip()]


def hidden(candidate: Candidate) -> bool:
    # GitHub matches words in comments too, so a report found by words it does not show holds them in a comment
    shown = f"{candidate.title} {candidate.body}".lower()
    return any(word.lower() not in shown for word in candidate.query.split())


def weights(sought: set[str], texts: Sequence[str]) -> dict[str, float]:
    # A word most reports hold says little, so each counts by how rare it is among the reports found
    low = [text.lower() for text in texts]
    return {word: math.log((len(low) + 1) / (sum(word in text for text in low) + 1)) for word in sought}


def best_passage(title: str, parts: Sequence[str], weight: Mapping[str, float]) -> tuple[float, str]:
    # A long report holds every word somewhere; one that names the fault holds them together
    head = title.lower()

    def score(part: str) -> float:
        text = part.lower()
        return sum(w * ((word in text) + (word in head)) for word, w in weight.items())

    return max(((score(part), part) for part in parts or [""]), key=lambda pair: pair[0])


def verify(
    entry: Mapping[str, Any],
    architecture: str | None,
    name: str,
    run: Callable[[Sequence[str]], list[dict[str, Any]]] = _gh,
    read: Callable[[str, int, str], list[dict[str, Any]]] = comments,
) -> dict[str, Any]:
    repo = REPOS[entry["engine"]]
    if not search(repo, [CONTROL], run):
        # An empty control means the search itself is broken, so it can say nothing about this finding
        raise RuntimeError(f"{repo}: the control search for {CONTROL!r} returned nothing")
    searched = terms(entry, architecture, name)
    sought = words(entry, searched)

    found: list[Candidate] = search(repo, searched, run)
    weight = weights(sought, [f"{c.title} {c.body}" for c in found])
    ordered = sorted(found, key=lambda c: (-best_passage(c.title, passages(c, []), weight)[0], -c.number))
    saved = []
    for position, candidate in enumerate(ordered):
        said: list[str] = []
        if position < READ_COMMENTS or hidden(candidate):
            said = [
                # A deleted account leaves its comments with no user
                f"{(c.get('user') or {}).get('login', 'ghost')} {c['created_at']}: {c['body']}"
                for c in read(repo, candidate.number, candidate.kind)
            ]
            time.sleep(PAUSE_S / 10)
        saved.append((candidate, said))
    weight = weights(sought, [" ".join([c.title, c.body, *said]) for c, said in saved])
    weight = {word: w * (2 if word in naming(entry) else 1) for word, w in weight.items()}
    judged = []
    for candidate, said in saved:
        score, passage = best_passage(candidate.title, passages(candidate, said), weight)
        judged.append({**asdict(candidate), "comments": said, "score": round(score, 3), "passage": passage[:600]})
    judged.sort(key=lambda c: (-c["score"], -c["number"]))
    return {
        "repo": repo,
        "searched": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "match": MATCH,
        "terms": searched,
        "words": sorted(sought),
        "candidates": judged,
    }

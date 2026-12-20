from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from typing import Any

from embedparity.hunt.triage.tracker import PAUSE_S, REPOS, Candidate, _gh, search

CONTROL = "embedding"
READ_COMMENTS = 60
MATCH = "every word, best passage"
VERDICTS = ("known", "by design", "false alarm", "no report found")
# A short input is searched as it is: a typed special token names its fault better than any description
SHORT_INPUT = 40
WORD = re.compile(r"[A-Za-z_][\w.]{3,}")


def terms(entry: Mapping[str, Any], architecture: str | None, name: str) -> list[str]:
    # DESIGN-HUNT 14.18.2: every term comes from the finding itself, none from a list of ours
    out = [name.split("/")[-1], architecture or ""]
    for field, values in ((entry.get("imitate") or {}).get("cause") or {}).items():
        out += [field, *(str(v) for v in values if WORD.fullmatch(str(v)) and str(v) not in ("True", "False", "None"))]
    out.append(str(entry["config"].get("changed") or "").lstrip("-"))
    # The path that separates a finding is written setting=value; the setting is what a report would name
    out += [factor.split("=")[0].lstrip("-") for factor in (entry.get("localise") or {}).get("separates") or []]
    signature = (entry.get("confirm") or {}).get("signature")
    if signature:
        out.append(" ".join(WORD.findall(signature)[:6]))
    text = (entry.get("shrink") or {}).get("text")
    if isinstance(text, str) and len(text.strip()) < SHORT_INPUT:
        out.append(text.strip())
    out += [str(next(iter(entry["request"])))] if entry["request"] else []
    return [term for term in dict.fromkeys(out) if term]


def naming(entry: Mapping[str, Any]) -> set[str]:
    # The setting, the request field and the cause say where the fault is; the oracle's words only say what happened
    cause = json.dumps((entry.get("imitate") or {}).get("cause") or {})
    text = " ".join([str(entry["config"].get("changed") or ""), *map(str, entry.get("request") or {}), cause])
    found = set(re.findall(r"[a-z0-9_.-]{4,}", text.lower()))
    return found | {part for word in found for part in re.split(r"[-_.]", word) if len(part) >= 4}


def words(entry: Mapping[str, Any], searched: Sequence[str]) -> set[str]:
    cause = json.dumps((entry.get("imitate") or {}).get("cause") or {})
    text = " ".join([*searched, cause, entry["oracle"].split("/")[0], str(entry["config"].get("changed"))])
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

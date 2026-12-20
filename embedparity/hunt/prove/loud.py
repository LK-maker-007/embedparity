from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from embedparity.core import guard
from embedparity.hunt.judge.loud import losses, mark
from embedparity.hunt.ledger import Finding
from embedparity.hunt.prove.bench import ATTEMPTS, NEEDED, Bench, send_for
from embedparity.hunt.prove.shrink import ddmin

# Each step of the shrink is a fresh server, minutes on a GPU engine (DESIGN-HUNT 14.17.4)
SHRINK_STARTS = 40


def lost_requests(finding: Finding) -> list[dict[str, Any]]:
    source = Path(finding.source)
    # A run keeps its passes one folder below its server's record; a path keeps both in one folder
    folder = source if (source / "loud.jsonl").exists() else source.parent
    wanted = finding.oracle.rsplit("/", 1)[-1]
    return [e for e in losses(folder) if e["kind"] in guard.FINDING_KINDS and mark(e["signature"]) == wanted]


def lost_again(bench: Bench, finding: Finding, texts: Sequence[str], signature: str, limit: float) -> bool:
    with bench.open(finding.engine, finding.config, finding.files) as served:
        folder = served.log_path.parent
        seen = len(losses(folder))
        watched = guard.SERVERS[served.base_url]
        watched.restarts, watched.fixed = False, limit
        send_for(finding, served)(list(texts))
    return any(entry["signature"] == signature for entry in losses(folder)[seen:])


def confirm_loud(bench: Bench, finding: Finding) -> dict[str, Any]:
    entries = lost_requests(finding)
    if not entries:
        return {"state": "not seen again", "attempts": [], "steady": [], "detail": "no lost request is on disk"}
    first = entries[0]
    texts, signature, limit = first["texts"], first["signature"], first.get("limit") or guard.FIRST_LIMIT_S
    hits = [lost_again(bench, finding, texts, signature, limit) for _ in range(ATTEMPTS)]
    times = sum(hits)
    state = "confirmed" if times >= NEEDED else "flaky" if times else "not seen again"
    steady = list(finding.failing) if state == "confirmed" else []
    return {
        "state": state,
        "attempts": hits,
        "steady": steady,
        "kind": first["kind"],
        "signature": signature,
        "texts": texts,
        "limit": limit,
    }


def shrink_loud(bench: Bench, finding: Finding, confirmed: dict[str, Any]) -> dict[str, Any]:
    signature, limit = confirmed["signature"], confirmed["limit"]

    def fails(chosen: list[str]) -> bool:
        return bool(chosen) and lost_again(bench, finding, chosen, signature, limit)

    try:
        kept, detail = ddmin(list(confirmed["texts"]), fails, budget=SHRINK_STARTS)
    except ValueError as error:
        return {"unit": None, "reason": str(error)}
    return {"unit": "request", "texts": kept, "detail": detail, "kind": confirmed["kind"], "signature": signature}

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from embedparity.core.engines import EngineStartError, Served
from embedparity.hunt.attack.inputs import Probe
from embedparity.hunt.attack.passes import SEED, PassResult, alone, batched, plan
from embedparity.hunt.judge.oracles import row_cosines
from embedparity.hunt.ledger import Finding
from embedparity.hunt.prove.bench import ATTEMPTS, NEEDED, Bench, send_for
from embedparity.hunt.prove.shrink import ddmin

# Every candidate is a fresh server and two passes, minutes on a GPU engine, so the search stops early
BUDGET = 8


def depends_on_history(finding: Finding) -> bool:
    # Only a caching or chunking switch keeps something from one request for the next
    return finding.path.startswith("switch:") and finding.oracle.split("/")[0] in ("P", "R")


def _below(left: np.ndarray, right: np.ndarray, tau: float) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return row_cosines(left, right) < tau


def twice(bench: Bench, finding: Finding, served: Served, items: Sequence[Probe]) -> dict[str, PassResult]:
    # The two passes of a path (DESIGN-HUNT 14.1): every text in batches, then every text again alone
    send, layout = send_for(finding, served), plan(items, SEED)
    return {
        "served": batched("served", send, items, layout["served"]),
        "alone": alone("alone", send, items, layout["alone"]),
    }


def confirm_sequence(bench: Bench, findings: Sequence[Finding]) -> dict[str, dict[str, Any]]:
    # What a switch did wrong can need everything sent before it, so the whole path runs again on fresh servers
    first = findings[0]
    default = Path(first.source).parent / "default_default"
    expected = {name: np.load(default / f"{name}.npy") for name in ("served", "alone")}
    hits: dict[str, list[list[str] | None]] = {finding.id: [] for finding in findings}
    for attempt in range(ATTEMPTS):
        print(f"confirm the whole sequence {attempt + 1}/{ATTEMPTS}: {first.path}", flush=True)
        try:
            with bench.open(bench.engine, first.config, first.files) as served:
                results = twice(bench, first, served, bench.probes)
        except EngineStartError:
            for finding in findings:
                hits[finding.id].append(None)
            continue
        for finding in findings:
            name = finding.oracle.partition("/")[2] or "served"
            against = bench.ref if finding.oracle == "R" else expected[name]
            wrong = _below(results[name].vectors, against, finding.tau)
            # The fault may pick other texts each time, so any text of this family counts, not only the first ones
            family = {bench.probes[bench.index[pid]].family for pid in finding.failing}
            rows = [p.id for p, bad in zip(bench.probes, wrong, strict=True) if bad and p.family in family]
            hits[finding.id].append(rows)
    out = {}
    for finding in findings:
        times = sum(bool(hit) for hit in hits[finding.id])
        counted: dict[str, int] = {}
        for hit in hits[finding.id]:
            for pid in hit or ():
                counted[pid] = counted.get(pid, 0) + 1
        out[finding.id] = {
            "state": "confirmed" if times >= NEEDED else "flaky" if times else "not seen again",
            "attempts": hits[finding.id],
            "steady": sorted(pid for pid, n in counted.items() if n >= NEEDED) or sorted(counted),
            "unit": "sequence",
        }
    return out


def shrink_sequence(bench: Bench, finding: Finding) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    def differs(items: list[Probe]) -> bool:
        with bench.open(bench.engine, finding.config, finding.files) as served:
            results = twice(bench, finding, served, items)
        both = results["served"].accepted & results["alone"].accepted
        rows = np.flatnonzero(both)
        cosines = row_cosines(results["alone"].vectors[rows], results["served"].vectors[rows])
        wrong = np.flatnonzero(cosines < finding.tau)
        print(f"sequence of {len(items)}: {len(wrong)} texts got two vectors", flush=True)
        if len(wrong):
            worst = rows[int(wrong[np.argmin(cosines[wrong])])]
            seen.update(
                texts=len(items), wrong=len(wrong), lowest=float(cosines[wrong].min()), worst=items[worst].text
            )
        return bool(len(wrong))

    try:
        kept, detail = ddmin(list(bench.probes), differs, budget=BUDGET)
    except ValueError as error:
        return {"unit": None, "reason": f"the same server gave no text two vectors: {error}"}
    layout = plan(kept, SEED)
    return {
        "unit": "sequence",
        "texts": [probe.text for probe in kept],
        "batches": layout["served"],
        "order": layout["alone"],
        "seen": seen,
        "detail": detail,
    }


SEND = """from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
URL, BODY, KEY = {url!r}, {body!r}, {key!r}
sequence = json.loads((HERE / "sequence.json").read_text("utf-8"))
texts, batches, order = sequence["texts"], sequence["batches"], sequence["order"]


def vectors(value):
    if isinstance(value, list) and value and all(isinstance(v, (int, float)) for v in value):
        return [value]
    items = value.values() if isinstance(value, dict) else value if isinstance(value, list) else []
    return [row for item in items for row in vectors(item)]


def send(chosen):
    data = json.dumps({{**BODY, KEY: chosen}}).encode("utf-8")
    request = urllib.request.Request(URL, data=data, headers={{"Content-Type": "application/json"}})
    try:
        with urllib.request.urlopen(request) as response:
            return vectors(json.load(response))
    except urllib.error.HTTPError:
        return None


first = {{}}
for batch in batches:
    rows = send([texts[i] for i in batch])
    # One refused text fails its whole batch, so the batch is sent again one by one
    rows = rows if rows is not None else [(send([texts[i]]) or [None])[0] for i in batch]
    first.update(zip(batch, rows))
second = {{i: (send([texts[i]]) or [None])[0] for i in order}}
(HERE / "two-vectors.json").write_text(json.dumps([[texts[i], first[i], second[i]] for i in order]), "utf-8")
"""

CHECK = """from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

rows = json.loads((Path(__file__).parent / "two-vectors.json").read_text("utf-8"))
found = []
for text, a, b in rows:
    if a and b:
        found.append((float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))), text))
wrong = sorted(pair for pair in found if pair[0] < {tau!r})
print(f"{{len(found)}} texts sent twice to one server, {{len(wrong)}} came back with another vector")
for cosine, text in wrong[:10]:
    print(f"cosine {{cosine:.4f}}  {{text[:80]!r}}")
print("SHOWN" if wrong else "NOT SHOWN")
sys.exit(0 if wrong else 1)
"""


def write(out: Path, server: Sequence[str], url: str, body: dict[str, Any], key: str, small: dict, tau: float) -> None:
    out.mkdir(parents=True, exist_ok=True)
    sequence = {name: small[name] for name in ("texts", "batches", "order")}
    (out / "sequence.json").write_text(json.dumps(sequence, ensure_ascii=False), encoding="utf-8")
    (out / "send.py").write_text(SEND.format(url=url, body=body, key=key), encoding="utf-8")
    (out / "check.py").write_text(CHECK.format(tau=tau), encoding="utf-8")
    lines = ["#!/usr/bin/env bash", "set -euo pipefail", 'cd "$(dirname "$0")"']
    lines += ['export CACHE="${CACHE:-$PWD/cache}" HF_HUB="${HF_HUB:-$HOME/.cache/huggingface/hub}"']
    lines += ["trap 'docker rm -f embedparity-repro > /dev/null 2>&1 || true' EXIT"]
    lines += ["docker rm -f embedparity-repro > /dev/null 2>&1 || true", *server, "python3 send.py"]
    (out / "repro.sh").write_text("\n".join(lines) + "\n", encoding="utf-8")

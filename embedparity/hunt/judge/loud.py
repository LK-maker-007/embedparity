from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from embedparity.core.guard import FINDING_KINDS
from embedparity.hunt.attack.inputs import Probe
from embedparity.hunt.judge.oracles import OracleResult


def mark(signature: str) -> str:
    return hashlib.sha256(signature.encode("utf-8")).hexdigest()[:8]


def losses(folder: Path) -> list[dict[str, Any]]:
    path = folder / "loud.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def loud_oracles(folder: Path, probes: Sequence[Probe]) -> dict[str, OracleResult]:
    by_text: dict[str, list[str]] = {}
    for probe in probes:
        by_text.setdefault(probe.text, []).append(probe.id)
    groups: dict[str, list[dict[str, Any]]] = {}
    for entry in losses(folder):
        # A refused request and a dropped connection on a server that still answers are records, not findings
        if entry["kind"] in FINDING_KINDS:
            groups.setdefault(entry["signature"], []).append(entry)
    out = {}
    for signature, entries in groups.items():
        failing = tuple(sorted({pid for e in entries for text in e["texts"] for pid in by_text.get(text, [])}))
        detail = {
            "signature": signature,
            "kinds": sorted({e["kind"] for e in entries}),
            "losses": len(entries),
            "logs": [e["log"] for e in entries if e.get("log")],
            "restart_seconds": [e.get("restart_seconds") for e in entries],
        }
        out[f"L/{mark(signature)}"] = OracleResult("L", failing, np.ones(len(failing)), detail, failing)
    return out

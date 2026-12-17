from __future__ import annotations

import json

from embedparity.core.machine import write_json
from embedparity.core.reference import fetch_snapshot
from embedparity.hunt.base import ROOT, hunt_pins, model
from embedparity.hunt.ledger import LEDGER, append, latest
from embedparity.hunt.triage import verify


def show(key: str | None = None, engine: str | None = None, where: str | None = None) -> None:
    for finding_id, line in latest(ROOT / LEDGER).items():
        if "engine" not in line:
            # A verdict signed here on a finding whose record is in a box's ledger
            continue
        wanted = (key or line["model"], engine or line["engine"], where or line["where"])
        if (line["model"], line["engine"], line["where"]) != wanted:
            continue
        small = line.get("shrink") or {}
        shown = {
            "id": finding_id,
            "state": line["state"],
            "what": f"{line['engine']} {line['model']} {line['oracle']} {line['path']} {line['family']}",
            "inputs": len(line["failing"]),
            "smallest": f"{small['characters']} characters" if small.get("unit") == "input" else small.get("unit"),
            "cause": (line.get("imitate") or {}).get("cause"),
            "separates": (line.get("localise") or {}).get("separates"),
            "reproduced": (line.get("reproduce") or {}).get("shown"),
            "harm": line.get("harm"),
            "verdict": line.get("verdict"),
        }
        print(json.dumps({k: v for k, v in shown.items() if v is not None}, ensure_ascii=False, default=float))


def run_verify(key: str, engine: str, where: str) -> None:
    ledger, entry = ROOT / LEDGER, model(hunt_pins(), key)
    config = json.loads((fetch_snapshot(entry["name"], entry["revision"]) / "config.json").read_text(encoding="utf-8"))
    architecture = (config.get("architectures") or [None])[0]
    for finding_id, line in latest(ledger).items():
        here = (line.get("model"), line.get("engine"), line.get("where")) == (key, engine, where)
        # A search made before words were sent apart matched exact phrases only, so it is made again
        searched = (line.get("verify") or {}).get("match") == verify.MATCH
        if not here or line.get("confirm", {}).get("state") != "confirmed" or searched:
            continue
        result = verify.verify(line, architecture, entry["name"])
        path = ROOT / "verify" / f"{finding_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, result)
        top = [
            {k: c[k] for k in ("number", "title", "state", "url", "score", "passage")}
            for c in result["candidates"][:5]
        ]
        append(
            ledger,
            finding_id,
            "searched",
            verify={"file": str(path), "match": result["match"], "terms": result["terms"], "nearest": top},
        )
        print(json.dumps({"finding": finding_id, "candidates": len(result["candidates"]), "nearest": top}), flush=True)

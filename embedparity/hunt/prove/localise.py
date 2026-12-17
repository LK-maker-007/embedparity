from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from embedparity.core.engines import EngineStartError
from embedparity.hunt.attack.client import ROUTES
from embedparity.hunt.attack.flags import Config
from embedparity.hunt.attack.paths import PathSpec
from embedparity.hunt.judge.oracles import ROUNDING_LIMIT
from embedparity.hunt.ledger import Finding
from embedparity.hunt.prove.bench import Bench, baseline, fails_alone, recheck, sample


def factors(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    judged = [row for row in rows if row["fails"] is not None]
    failed = [row for row in judged if row["fails"]]
    passed = [row for row in judged if not row["fails"]]
    if not failed or not passed:
        return []
    names = ("engine", "route", "setting", "files")
    return [
        f"{name}={failed[0][name]}"
        for name in names
        if all(row[name] == failed[0][name] for row in failed) and all(row[name] != failed[0][name] for row in passed)
    ]


def localise(bench: Bench, cases: Mapping[str, tuple[Finding, str]]) -> dict[str, dict[str, Any]]:
    rows: dict[str, list[dict[str, Any]]] = {finding_id: [] for finding_id in cases}
    specs = [(bench.engine, spec) for spec in bench.paths]
    specs += [(e, PathSpec("default", "default", Config(e), ROUTES[e][0])) for e in bench.others]
    for engine, spec in specs:
        setting = "default" if spec.config.changed is None else f"{spec.config.changed}={spec.config.value}"
        row = {"engine": engine, "route": spec.route.path, "setting": setting, "files": spec.files}
        print(f"localise: {engine} {spec.key}, {len(cases)} cases", flush=True)
        try:
            with bench.open(engine, spec.config, spec.files) as served:
                for finding_id, (finding, text) in cases.items():
                    # A path that rounds is asked for a fault, not for the rounding
                    tau = min(finding.tau, 1 - ROUNDING_LIMIT) if spec.axis == "precision" else finding.tau
                    here = {
                        "config": spec.config,
                        "route": spec.route.path,
                        "request": spec.request,
                        "files": spec.files,
                    }
                    moved = replace(finding, engine=engine, path=spec.key, failing=(), source="", tau=tau, **here)
                    rows[finding_id].append({**row, "fails": fails_alone(bench, moved, served, text)})
        except EngineStartError:
            for finding_id in cases:
                rows[finding_id].append({**row, "fails": None, "note": "the engine did not start"})
    return {finding_id: {"table": table, "separates": factors(table)} for finding_id, table in rows.items()}


def localise_setting(bench: Bench, finding: Finding) -> dict[str, Any]:
    table = []
    for files in sorted({spec.files for spec in bench.paths} | {finding.files}):
        here = Finding(**{**finding.__dict__, "files": files})
        default = baseline(bench, [here], files)
        with bench.open(bench.engine, here.config, files) as served:
            ignored = bool(recheck(bench, here, served, sample(bench, here), default))
        table.append({"engine": here.engine, "route": here.route, "setting": "", "files": files, "fails": ignored})
    return {"table": table, "separates": factors(table)}

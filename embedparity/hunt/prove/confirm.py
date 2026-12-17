from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from embedparity.core.engines import EngineStartError
from embedparity.hunt.ledger import Finding
from embedparity.hunt.prove.bench import ATTEMPTS, NEEDED, Bench, baseline, by_server, judge_together, recheck, sample


def needs_default(finding: Finding) -> bool:
    return finding.oracle.split("/")[0] in ("A-effect", "P")


def confirm(bench: Bench, findings: Sequence[Finding]) -> dict[str, dict[str, Any]]:
    # The trace search replays its own failures 3 times before it reports them
    replayed = {
        f.id: {"state": "confirmed", "attempts": [], "steady": list(f.failing)} for f in findings if f.oracle == "C"
    }
    findings = [finding for finding in findings if finding.oracle != "C"]
    hits: dict[str, list[list[str] | None]] = {finding.id: [] for finding in findings}
    for attempt in range(ATTEMPTS):
        compared = [finding for finding in findings if needs_default(finding)]
        defaults = {
            files: baseline(bench, [f for f in compared if f.files == files], files)
            for files in {finding.files for finding in compared if finding.oracle.startswith("A-")}
        }
        paths = [finding for finding in compared if finding.oracle.startswith("P")]
        if paths:
            defaults["path"] = baseline(bench, paths)
        for first, group in by_server(findings):
            print(f"confirm {attempt + 1}/{ATTEMPTS}: {first.path}, {len(group)} findings", flush=True)
            try:
                with bench.open(bench.engine, first.config, first.files) as served:
                    shared = judge_together(bench, group, served)
                    for finding in group:
                        default = defaults.get("path" if finding.oracle.startswith("P") else finding.files)
                        chosen = sample(bench, finding)
                        hits[finding.id].append(recheck(bench, finding, served, chosen, default, shared))
            except EngineStartError:
                for finding in group:
                    hits[finding.id].append(None)
    out: dict[str, dict[str, Any]] = dict(replayed)
    for finding in findings:
        times = sum(bool(hit) for hit in hits[finding.id])
        state = "confirmed" if times >= NEEDED else "flaky" if times else "not seen again"
        steady = [pid for pid in finding.failing if sum(pid in (hit or ()) for hit in hits[finding.id]) >= NEEDED]
        out[finding.id] = {"state": state, "attempts": hits[finding.id], "steady": steady}
    return out

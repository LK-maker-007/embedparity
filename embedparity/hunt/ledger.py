from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from embedparity.core.gate import TAU
from embedparity.hunt.attack.applied import NORMALIZE_OFF
from embedparity.hunt.attack.client import ROUTES
from embedparity.hunt.attack.flags import Config
from embedparity.hunt.base import ROOT

LEDGER = "ledger.jsonl"
DEFAULT = "default:default"
# Oracles judged against the reference; only these can be wrong because the reference is
AGAINST_REFERENCE = ("R", "T", "U", "D")
# These fail on other inputs each run: an engine compared with itself over time, and lengths off by rounding
UNSTEADY = ("E", "S3", "S4-8", "S4-32", "N")


@dataclass(frozen=True)
class Finding:
    engine: str
    model: str
    where: str
    oracle: str
    path: str
    family: str
    config: Config
    route: str
    request: dict[str, Any]
    files: str
    failing: tuple[str, ...]
    source: str
    kind: str = ""
    tau: float = TAU

    @property
    def id(self) -> str:
        parts = (self.engine, self.model, self.where, self.oracle, self.path, self.family)
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:12]


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _from_runs(folder: Path, base: dict[str, Any]) -> Iterator[Finding]:
    for path in sorted(folder.glob("*/run.json")):
        record = _json(path)
        config = Config(**{**record["config"], "args": tuple(record["config"]["args"])})
        name = DEFAULT if config.changed is None else f"setting:{config.changed}={config.value}"
        for oracle, failing in record.get("findings", {}).items():
            yield Finding(
                **base,
                oracle=oracle,
                path=name,
                family="",
                config=config,
                route=ROUTES[base["engine"]][0].path,
                request={},
                files="hub",
                failing=tuple(failing),
                source=str(path.parent / "passes"),
            )


def _from_paths(folder: Path, base: dict[str, Any]) -> Iterator[Finding]:
    if not (folder / "run.json").exists():
        return
    specs = {f"{spec['axis']}:{spec['name']}": spec for spec in _json(folder / "paths.json")["paths"]}
    record = _json(folder / "run.json")
    for name, failing in record["findings"].items():
        oracle, rest = name.split("/", 1)
        # Route names hold slashes themselves, so the longest path name that fits is the one meant
        key = max((k for k in specs if rest == k or rest.startswith(k + "/")), key=len)
        spec = specs[key]
        which = rest[len(key) :]
        config = Config(**{**spec["config"], "args": tuple(spec["config"]["args"])})
        yield Finding(
            **base,
            oracle=oracle + which,
            path=key,
            family="",
            config=config,
            route=spec["route"]["path"],
            request=spec["request"],
            files=spec["files"],
            failing=tuple(failing),
            source=str(folder / "".join(c if c.isalnum() or c in "._=-" else "_" for c in key)),
            kind="dtype" if oracle == "A-effect" else "",
            tau=record.get("oracles", {}).get(name, {}).get("detail", {}).get("tau", TAU),
        )


def _from_applied(folder: Path, base: dict[str, Any]) -> Iterator[Finding]:
    if not (folder / "run.json").exists():
        return
    record = _json(folder / "run.json")
    for name, failing in record["findings"].items():
        oracle, rest = name.split("/", 1)
        kind, setting = rest.split(":", 1)
        flag, value = setting.split("=", 1)
        request: dict[str, Any] = {}
        args: tuple[str, ...] = (flag, value) if flag.startswith("--") else ()
        if kind == "normalisation":
            request = NORMALIZE_OFF[base["engine"]]
        elif flag.startswith("options."):
            request = {"options": {flag.split(".", 1)[1]: int(value)}}
        files = "without-exports" if record.get("without_exports") else "hub"
        yield Finding(
            **base,
            oracle=oracle,
            path=f"setting:{setting}" + ("" if files == "hub" else f" {files}"),
            family="",
            config=Config(base["engine"], args, {}, flag, value),
            route=ROUTES[base["engine"]][0].path,
            request=request,
            files=files,
            failing=tuple(failing),
            source=str(folder),
            kind=kind,
        )


def _from_traces(folder: Path, base: dict[str, Any]) -> Iterator[Finding]:
    path = folder / "confirmed.json"
    entries = [entry for entry in _json(path) if entry["confirmed"]] if path.exists() else []
    if entries:
        failing = tuple(entry["trace"]["id"] for entry in entries)
        route = ROUTES[base["engine"]][0].path
        yield Finding(**base, oracle="C", path=DEFAULT, family="trace", config=Config(base["engine"]), route=route,
                      request={}, files="hub", failing=failing, source=str(folder))  # fmt: skip


def collect_round(
    folder: Path, key: str, engine: str, where: str, disputed: Collection[str]
) -> tuple[list[Finding], list[Finding]]:
    base = {"engine": engine, "model": key, "where": where}
    found = [
        Finding(
            **base,
            oracle=oracle,
            path=f"{DEFAULT} {folder.name}",
            family="mutant",
            config=Config(engine),
            route=ROUTES[engine][0].path,
            request={},
            files="hub",
            failing=tuple(failing),
            source=str(folder / "passes"),
        )
        for oracle, failing in _json(folder / "round.json").get("findings", {}).items()
    ]
    return _group(found, {}, disputed)


def collect(
    key: str, engine: str, where: str, families: Mapping[str, str], disputed: Collection[str], root: Path = ROOT
) -> tuple[list[Finding], list[Finding]]:
    base = {"engine": engine, "model": key, "where": where}
    found = [
        *_from_runs(root / "runs" / where / key / engine, base),
        *_from_paths(root / "paths" / where / key / engine, base),
        *_from_applied(root / "applied" / where / key / engine, base),
        *_from_applied(root / "applied" / where / key / f"{engine}-without-exports", base),
        *_from_traces(root / "traces" / where / key / engine, base),
    ]
    return _group(found, families, disputed)


def _group(
    found: Sequence[Finding], families: Mapping[str, str], disputed: Collection[str]
) -> tuple[list[Finding], list[Finding]]:
    by_default: dict[str, set[str]] = {}
    for finding in found:
        if finding.path == DEFAULT:
            by_default.setdefault(finding.oracle, set()).update(finding.failing)
    unusable: dict[str, set[str]] = {}
    kept: dict[str, Finding] = {}
    dismissed: dict[str, Finding] = {}
    for finding in found:
        failing = set(finding.failing)
        # Lengths depend on the type itself, so each type answers for its own
        own = finding.oracle.startswith(("A-", "P")) or (finding.oracle == "N" and finding.config.changed == "--dtype")
        if finding.path != DEFAULT and not own:
            # What the default path also shows is charged to the default path once (DESIGN-HUNT 14.11)
            shown = by_default.get(finding.oracle, set())
            failing = set() if shown and finding.oracle in UNSTEADY else failing - shown
        if finding.oracle.startswith("S7/") and finding.oracle != "S7/dimensions":
            # A row of the wrong width fails every pass, so it is charged to the first one that shows it
            charged = unusable.setdefault(finding.path, set())
            failing -= charged
            charged |= failing
        groups: dict[str, list[str]] = {}
        for pid in sorted(failing):
            # A path that leaves vectors off unit length does it to every kind of text
            groups.setdefault("" if finding.oracle == "N" else families.get(pid, finding.family), []).append(pid)
        for family, ids in groups.items():
            judged_by_reference = finding.oracle.split("/")[0] in AGAINST_REFERENCE
            for target, chosen in (
                (dismissed, [i for i in ids if judged_by_reference and i in disputed]),
                (kept, [i for i in ids if not (judged_by_reference and i in disputed)]),
            ):
                if not chosen:
                    continue
                one = replace(finding, family=family, failing=tuple(chosen))
                earlier = target.get(one.id)
                merged = sorted({*chosen, *(earlier.failing if earlier else ())})
                target[one.id] = replace(earlier or one, failing=tuple(merged))
    return list(kept.values()), list(dismissed.values())


def append(ledger: Path, finding_id: str, state: str, **evidence: Any) -> None:
    ledger.parent.mkdir(parents=True, exist_ok=True)
    line = {"id": finding_id, "state": state, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **evidence}
    with ledger.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(line, ensure_ascii=False, default=float) + "\n")


def latest(path: Path) -> dict[str, dict[str, Any]]:
    folded: dict[str, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            folded.setdefault(entry["id"], {}).update(entry)
    return folded

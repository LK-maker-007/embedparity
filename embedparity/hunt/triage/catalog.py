from __future__ import annotations

import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from embedparity.hunt.ledger import LEDGER, latest

FOLDERS = {
    "no report found": "no-report-found",
    "known": "known",
    "by design": "by-design",
    "false alarm": "false-alarm",
}
# DESIGN-HUNT 14.18.3: the maintainers' answer outranks the reader, and only theirs makes a finding new
UPSTREAM = {
    "confirmed": "confirmed-new",
    "reported": "reported",
    "duplicate": "known",
    "by design": "by-design",
    "not a bug": "false-alarm",
}
ORDER = (
    "confirmed-new",
    "reported",
    "no-report-found",
    "known",
    "by-design",
    "false-alarm",
    "disputed",
    "not-read",
    "not-confirmed",
    "dismissed",
)
SCRIPT_LIMIT = 1 << 20


def gather(roots: Sequence[Path]) -> dict[str, tuple[dict[str, Any], Path]]:
    # Ids are hashes of what failed where, so one id in two ledgers is one finding and its lines merge
    found: dict[str, tuple[dict[str, Any], Path]] = {}
    for root in roots:
        for finding_id, entry in latest(root / LEDGER).items():
            earlier, home = found.get(finding_id, ({}, root))
            found[finding_id] = ({**earlier, **entry}, home if "engine" in earlier else root)
    return found


def readings(entry: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    said = dict(entry.get("verdicts") or {})
    one = entry.get("verdict")
    # A verdict signed before two readers were asked for is one reader's word
    if one and str(one.get("reader")) not in said:
        said[str(one.get("reader"))] = one
    return said


def verdict_folder(entry: Mapping[str, Any]) -> str:
    answer = (entry.get("upstream") or {}).get("state")
    if answer in UPSTREAM:
        return UPSTREAM[answer]
    verdicts = {reading.get("verdict") for reading in readings(entry).values()}
    if len(verdicts) > 1:
        return "disputed"
    read = next(iter(verdicts), None)
    if read in FOLDERS:
        return FOLDERS[read]
    if entry.get("state") == "dismissed":
        return "dismissed"
    if (entry.get("confirm") or {}).get("state") in ("flaky", "not seen again"):
        return "not-confirmed"
    return "not-read"


def _script(entry: Mapping[str, Any], root: Path) -> Path | None:
    files = (entry.get("reproduce") or {}).get("files")
    if not files:
        return None
    # Each ledger names its scripts from its own results folder, so the box's are found under the copy pulled here
    parts = Path(files).parts
    return root.joinpath(*parts[2:]) if parts[:2] == ("results", "hunt") else Path(files)


def _harm(entry: Mapping[str, Any]) -> str:
    shown = []
    for result in entry.get("harm") or []:
        if "mean_change" in result:
            text = f"{result['task']} {result['mean_change']:+.4f} (p {result['p']:.3f})"
            dot = result.get("dot_product")
            alone = (dot or {}).get("lengths_alone")
            # A dot product's own cost, apart from rounding, is the change from the engine's cosine on the same vectors
            if alone:
                text += f", lengths alone by dot {alone['mean_change']:+.4f} (p {alone['p']:.3f})"
            elif dot:
                text += f", dot {dot['mean_change']:+.4f} (p {dot['p']:.3f})"
            shown.append(text)
        elif result:
            shown.append(str(next(iter(result.values()))))
    return "; ".join(shown) or "-"


def _row(name: str, folder: str, entry: Mapping[str, Any]) -> str:
    small = entry.get("shrink") or {}
    smallest = f"{small['characters']} characters" if small.get("unit") == "input" else small.get("unit") or "-"
    cause = (entry.get("imitate") or {}).get("cause")
    separates = (entry.get("localise") or {}).get("separates")
    shown = (entry.get("reproduce") or {}).get("shown")
    read = entry.get("verdict") or {}
    readers = ", ".join(sorted(readings(entry)))
    answer = entry.get("upstream")
    if answer:
        verdict = f"upstream {answer['state']}: {answer['link']}" + (
            f' "{answer["quote"]}"' if answer.get("quote") else ""
        )
    else:
        verdict = (f"{readers}: " if readers else "") + (
            read.get("link") or read.get("reason") or entry.get("reason") or "-"
        )
    cells = [
        f"[{name}]({folder}/{name}/)",
        f"{entry.get('engine')} {entry.get('model')} {entry.get('where')}",
        f"{entry.get('oracle')} on {entry.get('path')}" + (f", {entry['family']}" if entry.get("family") else ""),
        str(len(entry.get("failing") or ())),
        smallest,
        json.dumps(cause) if cause else ", ".join(separates or []) or "-",
        {True: "yes", False: "no"}.get(shown, "-"),
        _harm(entry),
        verdict.replace("|", "/"),
    ]
    return "| " + " | ".join(cells) + " |"


def build(roots: Sequence[Path], out: Path) -> dict[str, int]:
    found = gather(roots)
    if out.exists():
        shutil.rmtree(out)
    rows: dict[str, list[str]] = {folder: [] for folder in ORDER}
    for finding_id, (entry, root) in sorted(found.items()):
        if "engine" not in entry:
            raise ValueError(f"{finding_id}: a ledger line refers to a finding no ledger describes")
        folder = verdict_folder(entry)
        name = f"{entry['engine']}-{entry['model']}-{str(entry['oracle']).replace('/', '-')}-{finding_id}"
        place = out / folder / name
        place.mkdir(parents=True)
        text = json.dumps(entry, indent=1, sort_keys=True, ensure_ascii=False, default=float) + "\n"
        (place / "finding.json").write_text(text, encoding="utf-8")
        script = _script(entry, root)
        if script is not None and script.is_dir():
            for path in sorted(script.iterdir()):
                if path.is_file() and path.stat().st_size <= SCRIPT_LIMIT:
                    (place / "script").mkdir(exist_ok=True)
                    shutil.copyfile(path, place / "script" / path.name)
        rows[folder].append(_row(name, folder, entry))
    head = "| finding | where | what failed | inputs | smallest | cause or separating path | script | harm | verdict |"
    lines = ["# Findings", "", "Built from the hunter's ledgers by `python -m embedparity.hunt catalog`.", ""]
    for folder in ORDER:
        lines += [f"## {folder} ({len(rows[folder])})", "", head, "|" + "---|" * 9, *rows[folder], ""]
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8")
    # Tracker comments quote other people's paths; only this machine's own may not leave it
    home = str(Path.home())
    leaked = [str(p) for p in out.rglob("*") if p.is_file() and home in p.read_text("utf-8", "replace")]
    if leaked:
        raise ValueError(f"local paths in the catalog: {leaked}")
    return {folder: len(rows[folder]) for folder in ORDER}

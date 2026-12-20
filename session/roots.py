from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import shutil
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from session.hunt import Job, assign, load_plan  # noqa: E402

HUNT = Path("results") / "hunt"
INSIDE = Path("results") / "roots" / "laptop" / "results" / "hunt"
STAGES = ("runs", "paths", "applied", "traces", "prove", "harm")


def shipped(job: Job) -> tuple[list[Path], list[Path]]:
    # What a job reads, as paths under results/hunt: single files, and whole folders the box may rewrite
    key, engine = job.key, job.engine
    files = [
        Path("inputs") / f"{key}.json",
        Path("reference") / f"{key}.npz",
        Path("reference") / f"{key}.ids.json",
        Path("reference") / f"{key}.json",
        Path("flags") / f"laptop-{engine}.json",
        Path("runs") / "laptop" / key / engine / "default" / "run.json",
        Path("paths") / "laptop" / key / engine / "paths.json",
        *(p.relative_to(HUNT) for p in sorted((HUNT / "harm" / "reference").glob(f"{key}-*.npz"))),
    ]
    folders = [Path(stage) / "laptop" / key / engine for stage in STAGES] if job.command == "auto" else []
    return [f for f in files if (HUNT / f).exists()], [f for f in folders if (HUNT / f).exists()]


def build(jobs: list[Job], out: Path) -> Path | None:
    mine = [job for job in jobs if job.where == "laptop"]
    if not mine:
        return None
    ledger = (HUNT / "ledger.jsonl").read_bytes()
    entries: dict[Path, Path] = {Path("ledger.jsonl"): HUNT / "ledger.jsonl"}
    folders: list[str] = []
    for job in mine:
        files, whole = shipped(job)
        entries.update({f: HUNT / f for f in files})
        for folder in whole:
            folders.append(str(folder))
            entries.update({p.relative_to(HUNT): p for p in (HUNT / folder).rglob("*") if p.is_file()})
    origin = {
        "ledger_bytes": len(ledger),
        "ledger_sha256": hashlib.sha256(ledger).hexdigest(),
        "jobs": [job.name for job in mine],
        "folders": sorted(folders),
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"roots-{hashlib.sha256(json.dumps(origin, sort_keys=True).encode()).hexdigest()[:12]}.tar.gz"
    # Fixed order, owner and times, and gzip with no timestamp, so the same inputs give the same sha256
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for rel in sorted(entries):
            info = archive.gettarinfo(str(entries[rel]), arcname=str(INSIDE / rel))
            info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
            with entries[rel].open("rb") as handle:
                archive.addfile(info, handle)
        data = json.dumps(origin, indent=1, sort_keys=True).encode()
        info = tarfile.TarInfo(str(INSIDE.parent.parent / "origin.json"))
        info.size, info.mtime = len(data), 0
        archive.addfile(info, io.BytesIO(data))
    path.write_bytes(gzip.compress(raw.getvalue(), mtime=0))
    return path


def merge(pulled: Path) -> dict[str, int]:
    root = pulled / "roots" / "laptop"
    origin = json.loads((root / "origin.json").read_text(encoding="utf-8"))
    theirs = (root / "results" / "hunt" / "ledger.jsonl").read_bytes()
    ours = (HUNT / "ledger.jsonl").read_bytes()
    size = origin["ledger_bytes"]
    for name, ledger in (("pulled", theirs), ("local", ours)):
        if hashlib.sha256(ledger[:size]).hexdigest() != origin["ledger_sha256"]:
            raise SystemExit(f"the {name} ledger does not start with the one sent to the box")
    added = theirs[size:]
    record = HUNT / "merged.jsonl"
    seen = [json.loads(line) for line in record.read_text(encoding="utf-8").splitlines()] if record.exists() else []
    if any(entry["pulled"] == str(pulled) for entry in seen):
        raise SystemExit(f"{pulled} was merged already")
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    aside = HUNT / f"superseded-{stamp}"
    moved = copied = 0
    source = root / "results" / "hunt"
    keep = {Path("ledger.jsonl"), *(p.relative_to(source) for p in (source / "cover").rglob("*"))}
    # A folder the box ran a stage in is the box's now: files it moved aside or rewrote leave the laptop's copy
    for folder in origin["folders"]:
        for path in sorted((HUNT / folder).rglob("*")):
            rel = path.relative_to(HUNT)
            if path.is_file() and not (source / rel).is_file():
                (aside / rel).parent.mkdir(parents=True, exist_ok=True)
                path.rename(aside / rel)
                moved += 1
    for path in sorted(p for p in source.rglob("*") if p.is_file()):
        rel = path.relative_to(source)
        target = HUNT / rel
        if rel in keep or (target.exists() and target.read_bytes() == path.read_bytes()):
            continue
        if target.exists():
            (aside / rel).parent.mkdir(parents=True, exist_ok=True)
            target.rename(aside / rel)
            moved += 1
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        copied += 1
    with (HUNT / "ledger.jsonl").open("ab") as handle:
        handle.write(added)
    summary = {"lines": added.count(b"\n"), "copied": copied, "moved aside": moved}
    with record.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"pulled": str(pulled), "utc": stamp, **summary}) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    making = commands.add_parser("build")
    making.add_argument("--plan", type=Path, required=True)
    making.add_argument("--boxes", type=int, required=True)
    making.add_argument("--box", type=int, required=True)
    making.add_argument("--out", type=Path, required=True)
    joining = commands.add_parser("merge")
    joining.add_argument("pulled", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        mine = assign(load_plan(args.plan), args.boxes)[args.box]
        path = build(mine["cpu"], args.out)
        print(path if path is None else f"{path} {hashlib.sha256(path.read_bytes()).hexdigest()}", flush=True)
    else:
        print(json.dumps(merge(args.pulled)), flush=True)


if __name__ == "__main__":
    main()

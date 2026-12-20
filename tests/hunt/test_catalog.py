from __future__ import annotations

import filecmp
import json
from pathlib import Path

import pytest

from embedparity.hunt.ledger import LEDGER, append, latest
from embedparity.hunt.triage import catalog

BASE = {"engine": "tei", "model": "m", "where": "laptop", "oracle": "R", "path": "default:default", "family": "edge"}


def ledgers(tmp_path: Path) -> tuple[Path, Path]:
    laptop, box = tmp_path / "laptop" / "results" / "hunt", tmp_path / "box" / "results" / "hunt"
    script = box / "prove" / "box" / "m" / "sglang" / "repro" / "c1"
    script.mkdir(parents=True)
    (script / "repro.sh").write_text("docker run")
    (script / "reply-0.json").write_text("x" * (catalog.SCRIPT_LIMIT + 1))
    append(laptop / LEDGER, "a1", "found", **BASE, failing=["x", "y"])
    append(laptop / LEDGER, "a1", "confirmed", confirm={"state": "confirmed"})
    append(laptop / LEDGER, "a2", "found", **BASE, failing=["z"])
    append(laptop / LEDGER, "a2", "not seen again", confirm={"state": "not seen again"})
    append(laptop / LEDGER, "a3-rounding", "dismissed", **BASE, reason="rounding")
    sglang = {**BASE, "engine": "sglang", "where": "box", "oracle": "P/alone"}
    append(box / LEDGER, "c1", "found", **sglang, failing=["w"])
    files = "results/hunt/prove/box/m/sglang/repro/c1"
    append(box / LEDGER, "c1", "proven", reproduce={"shown": True, "files": files})
    return laptop, box


def test_every_finding_is_kept_once_and_sorted_by_its_verdict(tmp_path: Path) -> None:
    laptop, box = ledgers(tmp_path)
    counts = catalog.build([laptop, box], tmp_path / "findings")
    assert counts == {**dict.fromkeys(catalog.ORDER, 0), "not-read": 2, "not-confirmed": 1, "dismissed": 1}
    names = {p.name for p in (tmp_path / "findings").glob("*/*")}
    assert names == {"tei-m-R-a1", "tei-m-R-a2", "tei-m-R-a3-rounding", "sglang-m-P-alone-c1"}
    copied = tmp_path / "findings" / "not-read" / "sglang-m-P-alone-c1" / "script"
    # The box's own script travels with it; a reply too large to keep stays in the raw results
    assert [p.name for p in copied.iterdir()] == ["repro.sh"]
    entry = json.loads((copied.parent / "finding.json").read_text())
    assert entry["reproduce"]["shown"] is True and entry["failing"] == ["w"]
    # One reader's verdict, signed later on the laptop, files the box's finding under it
    first = {"verdict": "known", "reader": "r", "reason": "x", "link": "L"}
    append(laptop / LEDGER, "c1", "read", verdict=first)
    catalog.build([laptop, box], tmp_path / "again")
    moved = tmp_path / "again" / "known" / "sglang-m-P-alone-c1"
    assert moved.is_dir() and not (tmp_path / "again" / "not-read" / "sglang-m-P-alone-c1").exists()
    assert "| r: L |" in (tmp_path / "again" / "README.md").read_text()
    # Two readers who differ make it disputed
    other = {**first, "reader": "s", "verdict": "no report found"}
    append(laptop / LEDGER, "c1", "read", verdict=other, verdicts={"r": first, "s": other})
    catalog.build([laptop, box], tmp_path / "split")
    assert (tmp_path / "split" / "disputed" / "sglang-m-P-alone-c1").is_dir()


def test_only_the_maintainers_answer_makes_a_finding_new(tmp_path: Path) -> None:
    laptop, box = ledgers(tmp_path)
    read = {"verdict": "no report found", "reader": "r", "reason": "x", "link": None}
    append(laptop / LEDGER, "a1", "read", verdict=read)
    catalog.build([laptop, box], tmp_path / "read")
    assert (tmp_path / "read" / "no-report-found" / "tei-m-R-a1").is_dir()
    steps = [
        ("reported", None, "reported"),
        ("confirmed", "Thanks, this is a bug.", "confirmed-new"),
        ("duplicate", "Same as #12.", "known"),
    ]
    for state, quote, folder in steps:
        append(laptop / LEDGER, "a1", "upstream", upstream={"state": state, "link": "https://x/1", "quote": quote})
        catalog.build([laptop, box], tmp_path / state)
        assert (tmp_path / state / folder / "tei-m-R-a1").is_dir(), state
    shown = (tmp_path / "duplicate" / "README.md").read_text()
    assert '| upstream duplicate: https://x/1 "Same as #12." |' in shown


def test_the_upstream_command_needs_the_maintainers_words(tmp_path: Path, monkeypatch) -> None:
    from embedparity.hunt import __main__ as hunt_main

    monkeypatch.setattr(hunt_main, "ROOT", tmp_path)
    append(tmp_path / LEDGER, "a1", "found", **BASE, failing=["x"])
    with pytest.raises(SystemExit, match="needs --quote"):
        hunt_main.main(["upstream", "a1", "confirmed", "--link", "https://x/1"])
    with pytest.raises(SystemExit, match="not in the ledger"):
        hunt_main.main(["upstream", "zz", "reported", "--link", "https://x/1"])
    hunt_main.main(["upstream", "a1", "reported", "--link", "https://x/1"])
    hunt_main.main(["upstream", "a1", "confirmed", "--link", "https://x/1", "--quote", "Confirmed."])
    assert catalog.verdict_folder(latest(tmp_path / LEDGER)["a1"]) == "confirmed-new"


def test_the_same_ledgers_give_the_same_files(tmp_path: Path) -> None:
    roots = ledgers(tmp_path)
    catalog.build(roots, tmp_path / "one")
    catalog.build(roots, tmp_path / "two")
    compared = filecmp.dircmp(tmp_path / "one", tmp_path / "two")
    assert not compared.diff_files and not compared.left_only and not compared.right_only
    assert all(not sub.diff_files for sub in compared.subdirs.values())


def test_a_local_path_or_a_line_without_its_finding_stops_the_build(tmp_path: Path) -> None:
    laptop, box = ledgers(tmp_path)
    append(laptop / LEDGER, "a5", "found", **BASE, failing=["/home/someone-else/quoted"])
    catalog.build([laptop, box], tmp_path / "quoted")
    append(laptop / LEDGER, "a4", "found", **BASE, failing=[f"{Path.home()}/x"])
    with pytest.raises(ValueError, match="local paths"):
        catalog.build([laptop, box], tmp_path / "out")
    append(laptop / LEDGER, "zz", "read", verdict={"verdict": "known"})
    with pytest.raises(ValueError, match="no ledger describes"):
        catalog.build([laptop, box], tmp_path / "out2")

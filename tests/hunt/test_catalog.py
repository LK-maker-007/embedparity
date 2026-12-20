from __future__ import annotations

import filecmp
import json
from pathlib import Path

import pytest

from embedparity.hunt.ledger import LEDGER, append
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
    # One reader's verdict signed later on the laptop moves the box's finding, but not yet to its verdict
    first = {"verdict": "known", "reader": "r", "reason": "x", "link": "L"}
    append(laptop / LEDGER, "c1", "read", verdict=first)
    catalog.build([laptop, box], tmp_path / "again")
    assert (tmp_path / "again" / "one-reader" / "sglang-m-P-alone-c1").is_dir()
    assert "| r: L |" in (tmp_path / "again" / "README.md").read_text()
    # A second reader who agrees makes it final; one who does not makes it disputed
    second = {**first, "reader": "s"}
    append(laptop / LEDGER, "c1", "read", verdict=second, verdicts={"r": first, "s": second})
    catalog.build([laptop, box], tmp_path / "agreed")
    moved = tmp_path / "agreed" / "known" / "sglang-m-P-alone-c1"
    assert moved.is_dir() and not (tmp_path / "agreed" / "not-read" / "sglang-m-P-alone-c1").exists()
    assert "| r, s: L |" in (tmp_path / "agreed" / "README.md").read_text()
    other = {**second, "verdict": "no report found"}
    append(laptop / LEDGER, "c1", "read", verdict=other, verdicts={"r": first, "s": other})
    catalog.build([laptop, box], tmp_path / "split")
    assert (tmp_path / "split" / "disputed" / "sglang-m-P-alone-c1").is_dir()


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

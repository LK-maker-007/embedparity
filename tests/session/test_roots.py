from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path

import pytest

import session.roots as roots
from session.hunt import Job


def laptop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    hunt = tmp_path / "results" / "hunt"
    files = {
        "ledger.jsonl": '{"id": "x", "state": "found"}\n',
        "inputs/m.json": "{}",
        "reference/m.npz": "npz",
        "reference/m.ids.json": "[]",
        "reference/m.json": "{}",
        "flags/laptop-tei.json": "{}",
        "runs/laptop/m/tei/default/run.json": '{"status": "ok"}',
        "runs/laptop/m/tei/default/passes/served.npy": "big",
        "paths/laptop/m/tei/paths.json": "{}",
        "harm/reference/m-SciFact.npz": "cache",
        "runs/laptop/other/tei/default/run.json": "{}",
        "inputs/d.json": "{}",
        "runs/laptop/d/tei/default/run.json": '{"status": "ok"}',
        "paths/laptop/d/tei/half/served.npy": "half made",
    }
    for name, text in files.items():
        (hunt / name).parent.mkdir(parents=True, exist_ok=True)
        (hunt / name).write_text(text, encoding="utf-8")
    return hunt


def test_a_harm_job_takes_its_files_and_a_continued_hunt_its_whole_folders(tmp_path, monkeypatch) -> None:
    laptop(tmp_path, monkeypatch)
    jobs = [
        Job("harm", "m", "tei", "laptop", 60),
        Job("auto", "d", "tei", "laptop", 90),
        Job("auto", "g", "tei", "box-cpu", 1),
    ]
    path = roots.build(jobs, tmp_path / "out")
    with tarfile.open(path) as archive:
        names = sorted(archive.getnames())
        origin = json.load(archive.extractfile("results/roots/laptop/origin.json"))
    inside = "results/roots/laptop/results/hunt/"
    assert f"{inside}runs/laptop/m/tei/default/run.json" in names
    assert f"{inside}runs/laptop/m/tei/default/passes/served.npy" not in names
    assert f"{inside}harm/reference/m-SciFact.npz" in names and f"{inside}paths/laptop/d/tei/half/served.npy" in names
    assert not any("other" in name for name in names)
    assert origin["folders"] == ["paths/laptop/d/tei", "runs/laptop/d/tei"] and len(origin["jobs"]) == 2
    first = hashlib.sha256(path.read_bytes()).hexdigest()
    assert hashlib.sha256(roots.build(jobs, tmp_path / "out").read_bytes()).hexdigest() == first
    assert roots.build([jobs[2]], tmp_path / "out") is None


def test_a_merge_appends_only_the_box_s_lines_and_takes_its_folders(tmp_path, monkeypatch) -> None:
    hunt = laptop(tmp_path, monkeypatch)
    path = roots.build([Job("auto", "d", "tei", "laptop", 90)], tmp_path / "out")
    pulled = tmp_path / "pulled" / "results"
    pulled.mkdir(parents=True)
    with tarfile.open(path) as archive:
        archive.extractall(pulled.parent, filter="data")
    box = pulled / "roots" / "laptop" / "results" / "hunt"
    with (box / "ledger.jsonl").open("a", encoding="utf-8") as handle:
        handle.write('{"id": "y", "state": "found"}\n')
    # The box moved the half-made folder aside and wrote the stage again
    (box / "interrupted/s/paths/laptop/d/tei/half").mkdir(parents=True)
    (box / "paths/laptop/d/tei/half/served.npy").rename(box / "interrupted/s/paths/laptop/d/tei/half/served.npy")
    (box / "paths/laptop/d/tei/paths.json").write_text('{"done": true}', encoding="utf-8")
    (box / "harm/laptop/d/tei/x").mkdir(parents=True)
    (box / "harm/laptop/d/tei/x/harm.json").write_text("{}", encoding="utf-8")
    summary = roots.merge(pulled)
    ledger = (hunt / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["id"] for line in ledger] == ["x", "y"] and summary["lines"] == 1
    assert (hunt / "paths/laptop/d/tei/paths.json").read_text() == '{"done": true}'
    assert not (hunt / "paths/laptop/d/tei/half/served.npy").exists()
    assert (hunt / "interrupted/s/paths/laptop/d/tei/half/served.npy").read_text() == "half made"
    assert (hunt / "harm/laptop/d/tei/x/harm.json").exists() and summary["moved aside"] == 1
    with pytest.raises(SystemExit, match="merged already"):
        roots.merge(pulled)


def test_a_merge_refuses_a_ledger_that_does_not_start_with_what_was_sent(tmp_path, monkeypatch) -> None:
    hunt = laptop(tmp_path, monkeypatch)
    path = roots.build([Job("harm", "m", "tei", "laptop", 60)], tmp_path / "out")
    pulled = tmp_path / "pulled" / "results"
    pulled.mkdir(parents=True)
    with tarfile.open(path) as archive:
        archive.extractall(pulled.parent, filter="data")
    (hunt / "ledger.jsonl").write_text('{"id": "changed"}\n', encoding="utf-8")
    with pytest.raises(SystemExit, match="local ledger does not start"):
        roots.merge(pulled)

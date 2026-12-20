from __future__ import annotations

import pytest

from embedparity.hunt.commands import report
from embedparity.hunt.ledger import LEDGER, append
from embedparity.hunt.triage import tracker as triage
from embedparity.hunt.triage import verify
from embedparity.hunt.triage.tracker import search


def test_search_terms_come_from_the_finding_and_from_no_list_of_ours():
    entry = {
        "engine": "tei",
        "oracle": "R",
        "config": {"changed": None},
        "request": {},
        "imitate": {"cause": {"hidden_act": ["gelu", "gelu_pytorch_tanh"]}},
        "localise": {"separates": ["files=without-exports", "--dtype=float16"]},
        "shrink": {"unit": "input", "text": "</s>"},
    }
    assert verify.terms(entry, "XLMRobertaModel", "intfloat/multilingual-e5-large") == [
        "multilingual-e5-large",
        "XLMRobertaModel",
        "hidden_act",
        "gelu",
        "gelu_pytorch_tanh",
        "files",
        "dtype",
        "</s>",
    ]


def test_a_lost_server_is_searched_by_its_own_error_line_and_a_long_input_is_not_searched():
    entry = {
        "engine": "sglang",
        "oracle": "L/1a2b3c4d",
        "config": {"changed": "--enable-prefix-caching"},
        "request": {"truncate_prompt_tokens": -1},
        "confirm": {"signature": "AssertionError: assert torch.equal(positions, expected_pos)"},
        "shrink": {"unit": "request", "text": "x" * 40},
    }
    assert verify.terms(entry, None, "BAAI/bge-m3") == [
        "bge-m3",
        "enable-prefix-caching",
        "AssertionError assert torch.equal positions expected_pos",
        "truncate_prompt_tokens",
    ]


def test_search_runs_every_query_on_issues_and_prs_and_dedupes(monkeypatch):
    monkeypatch.setattr(triage, "PAUSE_S", 0.0)
    calls = []

    def fake(args):
        calls.append(list(args))
        return [{"number": 7, "title": "t", "state": "OPEN", "createdAt": "2026-01-01", "url": "u"}]

    found = search("org/repo", ["a", "b"], run=fake)
    assert [c[1] for c in calls] == ["issues", "prs", "issues", "prs"]
    assert all("--repo" in c and "org/repo" in c for c in calls)
    assert [(c.kind, c.number, c.query) for c in found] == [("issues", 7, "a"), ("prs", 7, "a")]


def test_each_word_is_its_own_argument_because_gh_quotes_phrases(monkeypatch):
    monkeypatch.setattr(triage, "PAUSE_S", 0.0)
    calls = []
    search("org/repo", ["pooling ignored cls"], run=lambda args: calls.append(list(args)) or [])
    assert [call[:6] for call in calls] == [
        ["search", kind, "pooling", "ignored", "cls", "--repo"] for kind in ("issues", "prs")
    ]


def test_a_search_made_as_phrases_is_made_again(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "ROOT", tmp_path)
    monkeypatch.setattr(report, "hunt_pins", lambda: {"models": [{"key": "m", "name": "org/m", "revision": "r"}]})
    monkeypatch.setattr(report, "fetch_snapshot", lambda name, revision: tmp_path)
    (tmp_path / "config.json").write_text("{}")
    asked = []

    def verified(line, architecture, name):
        asked.append(line["id"])
        return {"match": report.verify.MATCH, "terms": [], "candidates": []}

    monkeypatch.setattr(report.verify, "verify", verified)
    for finding in ("a", "b"):
        where = {"model": "m", "engine": "tei", "where": "laptop", "confirm": {"state": "confirmed"}}
        append(tmp_path / LEDGER, finding, "confirmed", **where)
    append(tmp_path / LEDGER, "a", "searched", verify={"file": "x", "terms": [], "nearest": []})
    append(tmp_path / LEDGER, "b", "searched", verify={"file": "x", "match": report.verify.MATCH})
    report.run_verify("m", "tei", "laptop")
    report.run_verify("m", "tei", "laptop")
    assert asked == ["a"]


def test_a_verdict_on_a_box_finding_does_not_break_the_summary(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(report, "ROOT", tmp_path)
    found = {"model": "m", "engine": "tei", "where": "laptop", "oracle": "R", "path": "default:default"}
    append(tmp_path / LEDGER, "here", "found", **found, family="edge", failing=["edge-1"])
    append(tmp_path / LEDGER, "boxed", "read", verdict={"verdict": "known", "reader": "first reader"})
    report.show("m", "tei", "laptop")
    shown = capsys.readouterr().out.splitlines()
    assert len(shown) == 1 and '"id": "here"' in shown[0]


def test_a_dropped_connection_is_tried_again_and_never_read_as_no_report(monkeypatch):
    monkeypatch.setattr(triage, "RETRY_AFTER_S", (0, 0))
    replies = [(1, ""), (0, "[]"), (1, ""), (1, ""), (1, "")]

    def run(command, capture_output, text):
        code, out = replies.pop(0)
        return triage.subprocess.CompletedProcess(command, code, out, "error connecting")

    monkeypatch.setattr(triage.subprocess, "run", run)
    assert triage._gh(["x"]) == []
    with pytest.raises(RuntimeError, match="error connecting"):
        triage._gh(["x"])
    assert replies == []

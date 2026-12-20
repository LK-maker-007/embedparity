from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import mteb
import numpy as np
import pytest
from datasets import Dataset
from scipy.stats import binomtest

from embedparity.core import guard
from embedparity.core.engines import InputsRejected
from embedparity.hunt.commands.prove import for_finding
from embedparity.hunt.prove import scan
from tests.conftest import unit_rows


def task_stub(name: str, documents: int | None, langs, subsets: list[str], kind: str = "Retrieval"):
    stats = {"test": {"documents_statistics": {"num_texts": documents}}} if documents is not None else {}
    meta = SimpleNamespace(type=kind, name=name, descriptive_stats=stats, eval_splits=["test"], eval_langs=langs)
    return SimpleNamespace(metadata=meta, hf_subsets=subsets)


@pytest.mark.parametrize(("k", "n"), [(0, 500), (5, 100), (37, 37), (250, 500)])
def test_wilson_matches_scipy(k: int, n: int) -> None:
    expected = binomtest(k, n).proportion_ci(method="wilson")
    low, high = scan.wilson(k, n)
    assert low == pytest.approx(expected.low, abs=1e-12) and high == pytest.approx(expected.high, abs=1e-12)
    assert scan.wilson(0, 0) == (0.0, 1.0)


def test_choose_takes_the_highest_rate_that_can_be_scored_in_time() -> None:
    sizes = {"big": 100_000, "a": 2_000, "b": 1_000, "none": 10}
    # big fires most but cannot be scored at 10 texts a second; a and b tie, and b is smaller
    rates = {"big": 0.9, "a": 0.2, "b": 0.2, "none": 0.0}
    assert scan.choose(rates, sizes, 10.0) == ("b", "the highest rate that fits")
    assert scan.choose(rates, sizes, 1000.0)[0] == "big"
    assert scan.choose(rates, sizes, 0.1)[1].startswith("not measured: too slow")
    assert scan.choose({"none": 0.0}, sizes, 10.0)[1].startswith("nothing fires")


def test_each_oracle_counts_the_texts_it_would_fail() -> None:
    texts = ["a", "b", "c", "d"]
    ref = dict(zip(texts, unit_rows(np.random.default_rng(0), 4), strict=True))
    served = {**ref, "b": unit_rows(np.random.default_rng(9), 1)[0], "c": 2.0 * ref["c"]}
    sent = scan.Sent({t: served[t] for t in ("a", "b", "c")}, ("d",), 1.0, None)
    # d was lost, so it is judged by L only
    assert scan.affected("R", texts, sent, ref, 0.9999, set()) == (1, 3)
    assert scan.affected("N", texts, sent, ref, 0.9999, set()) == (1, 3)
    assert scan.affected("L/1a2b", texts, sent, ref, 0.9999, {"d"}) == (1, 4)
    wide = scan.Sent({t: np.append(ref[t], 0.0) for t in ("a", "b")}, (), 1.0, None)
    assert scan.affected("S1", ["a", "b"], wide, ref, 0.9999, set()) == (2, 2)
    assert scan.affected("R", ["d"], sent, ref, 0.9999, set()) == (0, 0)
    # A normalisation setting is judged by length: c is twice as long, and cosine sees nothing on it
    assert scan.affected("lengths", texts, sent, ref, 0.9999, set()) == (1, 3)
    raw = {t: 3.0 * ref[t] for t in texts}
    assert scan.affected("lengths", texts, sent, raw, 0.9999, set()) == (3, 3)
    assert scan.affected("R", ["a", "c"], sent, raw, 0.9999, set()) == (0, 2)


def test_a_rejected_batch_is_lost_and_an_unstable_server_ends_the_scan() -> None:
    def encode(texts):
        if "bad" in texts:
            raise InputsRejected([{"index": 0, "status": 500, "body": "x"}])
        if "fatal" in texts:
            raise guard.ServerUnstable("three losses in a row")
        return unit_rows(np.random.default_rng(len(texts)), len(texts))

    chosen = [f"t{i}" for i in range(40)] + ["bad"] + [f"u{i}" for i in range(31)] + ["fatal", "after"]
    sent = scan.send(chosen, encode)
    assert len(sent.served) == 32 and "t31" in sent.served and "t32" not in sent.served
    assert {"t32", "bad", "u30", "fatal", "after"} <= set(sent.lost)
    assert sent.unstable == "three losses in a row"


def test_eligible_keeps_small_tasks_in_the_models_languages(monkeypatch) -> None:
    benchmarks = {
        "MTEB(eng, v2)": [
            task_stub("Small", 1_000, ["eng-Latn"], ["default"]),
            task_stub("Large", 100_000, ["eng-Latn"], ["default"]),
            task_stub("Unknown", None, ["eng-Latn"], ["default"]),
            task_stub("Pairs", 10, ["eng-Latn"], ["default"], kind="STS"),
        ],
        "MTEB(Multilingual, v2)": [
            task_stub("Small", 1_000, ["eng-Latn"], ["default"]),
            task_stub("Mixed", 5_000, {"en": ["eng-Latn"], "fr": ["fra-Latn"]}, ["en", "fr"]),
            task_stub("French", 5_000, {"fr": ["fra-Latn"]}, ["fr"]),
            task_stub("Cross", 5_000, {"ar-en": ["ara-Arab", "eng-Latn"]}, ["ar-en"]),
        ],
    }
    monkeypatch.setattr(mteb, "get_benchmark", lambda name: SimpleNamespace(tasks=benchmarks[name]))
    plans, dropped = scan.eligible(["eng-Latn"])
    assert plans == [scan.Plan("Small", ("default",)), scan.Plan("Mixed", ("en",))]
    assert dropped["Large"].startswith("100000 documents") and dropped["Unknown"].startswith("no document count")
    assert dropped["French"] == dropped["Cross"] == "no subset is wholly in the model's languages"
    # A model MTEB lists no languages for is scanned on every subset
    assert scan.Plan("Mixed", ("en", "fr")) in scan.eligible(None)[0]


def two_subset_task():
    corpus = Dataset.from_dict({"id": [f"d{i}" for i in range(6)], "title": ["T", "", "", "", "", ""]})
    corpus = corpus.add_column("text", ["alpha", "beta", "gamma", "delta", "alpha", "zeta"])
    queries = Dataset.from_dict({"id": ["q1", "q2", "q3"], "text": ["one", "two", "one"]})
    part = {"corpus": corpus, "queries": queries, "relevant_docs": {}, "top_ranked": None}
    task = SimpleNamespace(hf_subsets=["en", "fr"], eval_splits=["test"], load_data=lambda: None)
    task.dataset = {"en": {"test": part}, "fr": {"test": part}}
    return task


def test_texts_are_drawn_once_with_the_models_prompts(monkeypatch) -> None:
    asked = []
    monkeypatch.setattr(mteb, "get_task", lambda name, **kwargs: asked.append(kwargs) or two_subset_task())
    prefix = {"query": "query: ", "document": "passage: "}
    plan = scan.Plan("Mixed", ("en", "fr"))
    first, total = scan.texts(plan, prefix, (2, 3))
    again, _ = scan.texts(plan, prefix, (2, 3))
    assert asked[0] == {"hf_subsets": ["en", "fr"]} and first == again
    # Two distinct queries and six distinct documents: a title joined to its text makes "T alpha" differ from "alpha"
    assert total == 8 and "passage: T alpha" in [*first, *scan.texts(plan, prefix, (9, 9))[0]]
    assert sum(t.startswith("query: ") for t in first) == 2 and sum(t.startswith("passage: ") for t in first) == 3


def test_a_scan_rates_each_finding_and_picks_its_task(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(mteb, "get_task", lambda name, **kwargs: two_subset_task())
    rows = {}

    def reference(texts):
        return np.stack([rows.setdefault(t, unit_rows(np.random.default_rng(len(rows)), 1)[0]) for t in texts])

    def engine(texts):
        # The engine breaks every text that holds the letter a, and nothing else
        return np.stack([np.roll(row, 1) if "a" in t else row for t, row in zip(texts, reference(texts), strict=True)])

    plans = [scan.Plan("Mixed", ("en", "fr"))]
    findings = {"r1": ("R", 0.9999), "n1": ("N", 0.9999)}
    survey = scan.scan(findings, plans, {}, reference, engine, "http://nowhere", (9, 9), tmp_path)
    row = survey["tasks"]["Mixed"]
    hit = [t for t in [*scan.texts(plans[0], {}, (9, 9))[0]] if "a" in t]
    assert row["findings"]["r1"]["affected"] == len(hit) and row["findings"]["n1"]["affected"] == 0
    assert survey["chosen"]["r1"]["task"] == "Mixed" and survey["chosen"]["n1"]["task"] is None
    assert (tmp_path / "Mixed.npz").exists()


def test_a_finding_gets_the_score_of_its_own_task_and_a_lost_server_none() -> None:
    payload = {
        "results": [{"task": "SciFact"}],
        "scan": {
            "tasks": {"A": {"findings": {"f": {"rate": 0.5}, "l": {"rate": 0.1}}}},
            "chosen": {"f": {"task": "A", "why": "w"}, "l": {"task": "A", "why": "w"}},
        },
        "scored": {"A": {"task": "A"}},
    }
    results, found = for_finding(payload, "f", "R")
    assert results == [{"task": "SciFact"}, {"task": "A"}] and found["rates"] == {"A": {"rate": 0.5}}
    assert for_finding(payload, "l", "L/9f")[0] == []


class StubTwin:
    plain = {"pooling_mode": "mean", "max_length": 128, "dtype": "float32", "Normalize": "kept"}

    def unnormalised(self, settings):
        return {**settings, "Normalize": "dropped"}

    def encode_texts(self, settings, texts):
        self.seen = settings
        return np.zeros((len(texts), 2))


@pytest.mark.parametrize(
    ("kind", "value", "changed"),
    [
        ("pooling", "last-token", {"pooling_mode": "lasttoken"}),
        ("pooling", "CLS", {"pooling_mode": "cls"}),
        ("normalisation", "off", {"Normalize": "dropped"}),
        ("context", "64", {"max_length": 64}),
        ("dtype", "half", {"dtype": "float16"}),
    ],
)
def test_an_ignored_setting_is_measured_against_the_reference_that_applies_it(kind, value, changed) -> None:
    from embedparity.hunt.prove import harm

    twin = StubTwin()
    reference, label = harm.setting_reference(twin, kind, value)
    reference(["a", "b"])
    assert twin.seen == {**StubTwin.plain, **changed} and label == f"{kind}={value}"


@pytest.mark.parametrize(
    ("kind", "value", "why"),
    [
        ("pooling", "splade", "no pooling mode"),
        ("context", "auto", "not a token count"),
        ("dtype", "int8", "no floating"),
    ],
)
def test_a_setting_with_no_reference_is_not_measured_and_says_why(kind, value, why) -> None:
    from embedparity.hunt.prove import harm

    reference, label = harm.setting_reference(StubTwin(), kind, value)
    assert reference is None and why in label


def test_a_setting_finding_keeps_its_own_scan_and_score() -> None:
    survey = {"tasks": {"A": {"findings": {"s": {"rate": 1.0}}}}, "chosen": {"s": {"task": "A", "why": "w"}}}
    payload = {"results": [{"task": "SciFact"}], "settings": {"s": {"scan": survey, "results": [{"task": "A"}]}}}
    results, found = for_finding(payload, "s", "A-effect")
    assert results == [{"task": "A"}] and found["chosen"]["task"] == "A"
    payload["settings"]["t"] = {"not_measured": "why"}
    assert for_finding(payload, "t", "A-effect") == ([{"not_measured": "why"}], {})


def test_a_label_gets_its_reason_and_starts_no_server(monkeypatch, tmp_path: Path) -> None:
    from embedparity.hunt.commands import prove
    from embedparity.hunt.ledger import LEDGER, append, latest

    monkeypatch.setattr(prove, "ROOT", tmp_path)
    monkeypatch.setattr(prove, "Session", lambda *args: pytest.fail("a label needs no server"))
    base = {"model": "m", "engine": "tei", "where": "box", "config": {"engine": "tei", "args": []}, "files": "hub"}
    append(tmp_path / LEDGER, "lab", "found", **base, oracle="A-reported")
    append(tmp_path / LEDGER, "lab", "confirmed", confirm={"state": "confirmed"})
    prove.run_harm("m", "tei", "box", "cpu", [])
    assert latest(tmp_path / LEDGER)["lab"]["harm"] == [{"not_measured": prove.LABEL_REASON}]


def test_stage_one_scores_the_default_server_once_and_records_a_refusal(monkeypatch, tmp_path: Path) -> None:
    from embedparity.hunt.commands import prove

    monkeypatch.setattr(prove, "ROOT", tmp_path)
    monkeypatch.setattr(prove, "run_dir", lambda key, engine, where, index: (tmp_path, "default config"))
    monkeypatch.setattr(prove, "pair_tau", lambda key, engine, where: 0.999)
    monkeypatch.setattr(prove.harm, "prompts", lambda name, snapshot: {"query": "q: ", "document": ""})
    monkeypatch.setattr(prove.harm, "engine_encode", lambda engine, served, snapshot, request=None: "served encode")
    opened, measured = [], []

    @contextmanager
    def open_server(engine, config, files):
        opened.append((engine, config, files))
        yield SimpleNamespace(base_url="http://x")

    session = SimpleNamespace(entry={"name": "org/m"}, snapshot=tmp_path, bench=SimpleNamespace(encode="ref encode"))
    session.open = open_server
    monkeypatch.setattr(prove, "Session", lambda *args: session)

    def measure(task, reference, engine, prefix, out, cache, tau):
        measured.append((task, reference, engine, cache.name, tau))
        return {"task": task, "reference": 0.7, "served": 0.69, "p": 0.2}

    monkeypatch.setattr(prove.harm, "measure", measure)
    prove.run_measure("m", "tei", "box", "cuda")
    prove.run_measure("m", "tei", "box", "cuda")
    saved = json.loads((tmp_path / "default" / "box" / "m" / "tei" / "score.json").read_text())
    assert opened == [("tei", "default config", "hub")]
    assert measured == [("SciFact", "ref encode", "served encode", "m-SciFact.npz", 0.999)]
    assert saved["served"] == 0.69 and saved["prompts"]["query"] == "q: " and "code" in saved

    def refuse(*args):
        raise InputsRejected([{"index": 3, "status": 413}])

    monkeypatch.setattr(prove.harm, "measure", refuse)
    prove.run_measure("m2", "llamacpp", "box", "cuda")
    saved = json.loads((tmp_path / "default" / "box" / "m2" / "llamacpp" / "score.json").read_text())
    assert saved["not_measured"] == str(InputsRejected([{"index": 3, "status": 413}])) and "served" not in saved


def test_a_setting_is_scanned_with_its_own_request_and_normalisation_by_length(monkeypatch, tmp_path: Path) -> None:
    from embedparity.hunt.commands import prove

    @contextmanager
    def open_server(engine, config, files):
        yield SimpleNamespace(base_url="http://x")

    entry = {"name": "org/m"}
    session = SimpleNamespace(
        key="m", engine="tei", where="laptop", entry=entry, snapshot=tmp_path, twin="twin", open=open_server
    )
    encoders, scans = [], []

    def engine_encode(engine, served, snapshot, request=None):
        encoders.append(request)
        return f"served with {request}"

    monkeypatch.setattr(prove.harm, "engine_encode", engine_encode)
    monkeypatch.setattr(prove.harm, "setting_reference", lambda twin, kind, value: (f"ref {kind}", f"{kind}={value}"))
    monkeypatch.setattr(prove.scan, "eligible", lambda languages: ([scan.Plan("T", ("default",))], {}))
    monkeypatch.setattr(prove.scan, "languages", lambda name: None)

    def fake_scan(findings, plans, prefix, reference, engine, base_url, wanted, caches):
        scans.append((findings, reference, engine, wanted))
        return {"chosen": {finding_id: {"task": None, "why": "nothing fires"} for finding_id in findings}}

    monkeypatch.setattr(prove.scan, "scan", fake_scan)
    judged = {"n": ("A-effect", 0.9999), "p": ("A-effect", 0.9999)}
    settings = {"n": ("normalisation", "off", {"normalize": False}), "p": ("pooling", "cls", {})}
    payload = prove.measure_harm(session, "config", "hub", {}, tmp_path / "out", [], judged, settings)
    assert encoders == [None, {"normalize": False}, {}]
    normalise = ({"n": ("lengths", 0.9999)}, "ref normalisation", "served with {'normalize': False}", (100, 100))
    assert scans[0] == normalise
    assert scans[1] == ({"p": ("R", 0.9999)}, "ref pooling", "served with {}", (100, 100))
    assert payload["settings"]["n"]["results"] == [] and payload["results"] == []

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest

from embedparity.core.encoders import CachedEncoder, RecordedCall, ReplayEncoder
from embedparity.core.scoring import bootstrap_interval, compare, holm, score, sign_flip_p
from tests.conftest import unit_rows

SCIFACT_KEYS = [
    ("query", "alpha y"),
    ("query", "beta"),
    ("query", "gamma"),
    ("document", "alpha"),
    ("document", "claim beta"),
    ("document", "gamma x"),
    ("document", "delta"),
]


def brute_force_p(delta: np.ndarray) -> float:
    nonzero = delta[delta != 0]
    observed = nonzero.sum()
    totals = [np.dot(signs, np.abs(nonzero)) for signs in itertools.product((1.0, -1.0), repeat=nonzero.size)]
    return sum(total <= observed + 1e-12 for total in totals) / len(totals)


def scifact_vectors(seed: int) -> dict[tuple[str, str], np.ndarray]:
    rows = unit_rows(np.random.default_rng(seed), len(SCIFACT_KEYS))
    return dict(zip(SCIFACT_KEYS, rows, strict=True))


def test_four_losses_among_300_queries() -> None:
    delta = np.array([-0.05] * 4 + [0.0] * 296)

    assert sign_flip_p(delta, seed=0) == 0.0625


def test_no_change_gives_one() -> None:
    assert sign_flip_p(np.zeros(300), seed=0) == 1.0


def test_exact_branch_matches_enumeration() -> None:
    delta = np.array([-0.3, 0.1, -0.05, 0.2, -0.12, 0.0, -0.07, 0.04, -0.2, 0.0])

    assert sign_flip_p(delta, seed=0) == pytest.approx(brute_force_p(delta), abs=1e-15)


def test_monte_carlo_branch_uses_add_one_formula() -> None:
    delta = np.full(25, -0.01)

    p = sign_flip_p(delta, seed=0, n_flips=1000)

    assert p == 1 / 1001, "no random sign pattern reaches an all-loss sum, so p is (1 + 0) / (1 + B)"
    assert sign_flip_p(delta, seed=0, n_flips=1000) == p


def test_bootstrap_interval_of_a_constant_is_the_constant() -> None:
    low, high = bootstrap_interval(np.full(50, -0.02), seed=0)

    assert low == pytest.approx(-0.02) and high == pytest.approx(-0.02)


def test_bootstrap_interval_is_seeded() -> None:
    delta = np.random.default_rng(1).normal(size=300)

    assert bootstrap_interval(delta, seed=0) == bootstrap_interval(delta, seed=0)
    assert bootstrap_interval(delta, seed=0) != bootstrap_interval(delta, seed=1)


def test_holm_matches_a_hand_computed_family() -> None:
    pvalues = {"a": 0.01, "b": 0.04, "c": 0.03}

    assert holm(pvalues, m=3) == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    assert holm(pvalues, m=5) == pytest.approx({"a": 0.05, "c": 0.12, "b": 0.12})


def test_holm_counts_absent_members_as_one() -> None:
    assert holm({"a": 0.01}, m=16) == pytest.approx({"a": 0.16})


def test_holm_rejects_a_family_smaller_than_its_pvalues() -> None:
    with pytest.raises(ValueError, match="smaller"):
        holm({"a": 0.01, "b": 0.02}, m=1)


def test_identity_gives_zero_delta(tiny_scifact, tmp_path: Path) -> None:
    vectors = scifact_vectors(seed=0)

    ref = score(CachedEncoder(vectors, "embedparity/test-ref"), "SciFact", tmp_path / "ref")
    cand_encoder = CachedEncoder(vectors, "embedparity/test-cand")
    cand = score(cand_encoder, "SciFact", tmp_path / "cand")
    comparison = compare(ref, cand)

    assert cand_encoder.calls == 2, "one call for the queries, one for the corpus chunk"
    assert set(ref.per_query) == {"q1", "q2", "q3"}
    assert comparison.query_ids == ("q1", "q2", "q3")
    assert np.all(comparison.delta == 0.0)
    assert sign_flip_p(comparison.delta, seed=0) == 1.0
    assert ref.predictions_path.exists()


def test_positive_control_moves_the_affected_queries(tiny_scifact, tmp_path: Path) -> None:
    vectors = scifact_vectors(seed=0)
    replaced = dict(vectors)
    replacement = unit_rows(np.random.default_rng(7), 2)
    replaced[("document", "alpha")] = replacement[0]
    replaced[("query", "beta")] = replacement[1]

    ref = score(CachedEncoder(vectors, "embedparity/test-ref"), "SciFact", tmp_path / "ref")
    cand = score(CachedEncoder(replaced, "embedparity/test-cand"), "SciFact", tmp_path / "cand")
    comparison = compare(ref, cand)

    assert np.count_nonzero(comparison.delta) > 0
    assert sign_flip_p(comparison.delta, seed=0) == pytest.approx(brute_force_p(comparison.delta), abs=1e-15)


def test_score_refuses_an_existing_directory(tiny_scifact, tmp_path: Path) -> None:
    out_dir = tmp_path / "ref"
    out_dir.mkdir()

    with pytest.raises(FileExistsError):
        score(CachedEncoder(scifact_vectors(seed=0), "embedparity/test"), "SciFact", out_dir)


def test_score_raises_on_an_unseen_key(tiny_scifact, tmp_path: Path) -> None:
    vectors = scifact_vectors(seed=0)
    del vectors[("query", "gamma")]

    with pytest.raises(KeyError, match="gamma"):
        score(CachedEncoder(vectors, "embedparity/test"), "SciFact", tmp_path / "ref")


def test_sts_scores_through_cache_and_replay_agree(tiny_sts12, tmp_path: Path) -> None:
    split = tiny_sts12.dataset["test"]
    texts = sorted(set(split["sentence1"]) | set(split["sentence2"]))
    rows = dict(zip(texts, unit_rows(np.random.default_rng(3), len(texts)), strict=True))
    calls = [
        RecordedCall("STS12", None, None, tuple(column), np.stack([rows[text] for text in column]))
        for column in (split["sentence1"], split["sentence2"])
    ]

    cached = score(CachedEncoder({(None, t): v for t, v in rows.items()}, "embedparity/c"), "STS12", tmp_path / "c")
    replay = ReplayEncoder(calls, "embedparity/r")
    replayed = score(replay, "STS12", tmp_path / "r")
    replay.assert_consumed()

    assert cached.per_query is None
    assert cached.main_score == replayed.main_score


def test_compare_rejects_mismatched_scores(tiny_scifact, tmp_path: Path) -> None:
    ref = score(CachedEncoder(scifact_vectors(seed=0), "embedparity/test"), "SciFact", tmp_path / "ref")
    shorter = type(ref)(ref.task_name, ref.main_score, {"q1": 1.0}, ref.predictions_path)
    missing = type(ref)(ref.task_name, ref.main_score, None, ref.predictions_path)

    with pytest.raises(ValueError, match="Query sets differ"):
        compare(ref, shorter)
    with pytest.raises(ValueError, match="Per-query"):
        compare(ref, missing)


def test_every_split_and_subset_is_scored_by_the_tasks_own_measure(monkeypatch, tmp_path: Path) -> None:
    import mteb
    from datasets import Dataset

    task = mteb.get_task("StatcanDialogueDatasetRetrieval")
    corpus = Dataset.from_dict({"id": ["d1", "d2", "d3"], "title": ["", "", ""], "text": ["alpha", "beta", "gamma"]})
    queries = Dataset.from_dict({"id": ["q1", "q2"], "text": ["alpha y", "beta"]})
    split = {"corpus": corpus, "queries": queries, "relevant_docs": {"q1": {"d1": 1}, "q2": {"d3": 1}}}
    task.dataset = {
        subset: {name: {**split, "top_ranked": None} for name in ("dev", "test")} for subset in task.hf_subsets
    }
    task.data_loaded = True
    asked = []
    monkeypatch.setattr(mteb, "get_task", lambda name, **kwargs: asked.append(kwargs) or task)
    keys = [
        ("query", "alpha y"),
        ("query", "beta"),
        ("document", "alpha"),
        ("document", "beta"),
        ("document", "gamma"),
    ]
    vectors = dict(zip(keys, unit_rows(np.random.default_rng(1), len(keys)), strict=True))
    vectors[("query", "alpha y")] = vectors[("document", "alpha")]
    vectors[("query", "beta")] = vectors[("document", "beta")]

    got = score(
        CachedEncoder(vectors, "embedparity/test"), "StatcanDialogueDatasetRetrieval", tmp_path / "s", ["english"]
    )

    assert asked == [{"hf_subsets": ["english"]}]
    pairs = [f"{split}/{subset}" for split in ("dev", "test") for subset in task.hf_subsets]
    assert set(got.per_query) == {f"{pair}/{qid}" for pair in pairs for qid in ("q1", "q2")}
    # Recall at 10 of three documents finds every relevant one; nDCG would not be 1 for q2, whose match ranks low
    assert all(value == 1.0 for value in got.per_query.values()) and got.main_score == 1.0

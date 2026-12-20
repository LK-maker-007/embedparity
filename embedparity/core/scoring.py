from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import mteb
import numpy as np
import pytrec_eval
from mteb.abstasks.retrieval import AbsTaskRetrieval

if TYPE_CHECKING:
    from embedparity.core.encoders import CachedEncoder, ReplayEncoder

MAIN_SCORE_TOLERANCE = 5e-6
EXACT_SIGN_FLIP_LIMIT = 20
_CHUNK_ROWS = 4096
# The main scores of the retrieval tasks harm uses, as pytrec_eval measures and reports them
METRICS = {
    "ndcg_at_10": ("ndcg_cut.10", "ndcg_cut_10"),
    "ndcg_at_1": ("ndcg_cut.1", "ndcg_cut_1"),
    "recall_at_10": ("recall.10", "recall_10"),
}


@dataclass(frozen=True)
class TaskScore:
    task_name: str
    main_score: float
    per_query: dict[str, float] | None
    predictions_path: Path


@dataclass(frozen=True)
class Comparison:
    query_ids: tuple[str, ...]
    delta: np.ndarray
    mean_delta: float


def per_query_metric(
    results: Mapping[str, Mapping[str, float]], qrels: Mapping[str, Mapping[str, int]], main: str = "ndcg_at_10"
) -> dict[str, float]:
    if main not in METRICS:
        raise ValueError(f"No per-query measure for the main score {main}")
    measure, key = METRICS[main]
    # The same pytrec_eval call MTEB makes, so the mean reproduces its main score before rounding
    evaluator = pytrec_eval.RelevanceEvaluator({qid: dict(docs) for qid, docs in qrels.items()}, {measure})
    scores = evaluator.evaluate({qid: dict(docs) for qid, docs in results.items()})
    return {qid: values[key] for qid, values in scores.items()}


def score(
    encoder: CachedEncoder | ReplayEncoder, task_name: str, out_dir: Path, hf_subsets: Sequence[str] | None = None
) -> TaskScore:
    if out_dir.exists():
        raise FileExistsError(f"Refusing to reuse {out_dir}")
    task = mteb.get_task(task_name) if hf_subsets is None else mteb.get_task(task_name, hf_subsets=list(hf_subsets))
    # Loaded here, not inside evaluate, so MTEB keeps the filtered relevant documents afterwards
    task.load_data()
    calls_before = encoder.calls
    out_dir.mkdir(parents=True)
    started_ns = time.time_ns()
    result = mteb.evaluate(
        encoder,
        task,
        cache=None,
        prediction_folder=out_dir,
        encode_kwargs={"batch_size": 32},
        co2_tracker=False,
    )
    if encoder.calls == calls_before:
        raise RuntimeError(f"{task_name} finished without calling encode")
    if len(result.task_results) != 1:
        raise RuntimeError(f"Expected one task result for {task_name}, got {len(result.task_results)}")
    pairs = [
        (split, str(entry["hf_subset"]), float(entry["main_score"]))
        for split, entries in sorted(result.task_results[0].scores.items())
        for entry in entries
    ]
    if not pairs:
        raise RuntimeError(f"{task_name} returned no scores")
    # Over several splits or subsets the task's score is their mean, as MTEB averages subsets
    main_score = float(np.mean([main for _, _, main in pairs]))

    predictions_path = out_dir / f"{task_name}_predictions.json"
    if not predictions_path.exists() or predictions_path.stat().st_mtime_ns < started_ns:
        raise RuntimeError(f"No predictions written by this run at {predictions_path}")

    per_query = None
    if isinstance(task, AbsTaskRetrieval):
        saved = json.loads(predictions_path.read_text(encoding="utf-8"))
        per_query = {}
        for split, subset, main in pairs:
            qrels = task.dataset[subset][split]["relevant_docs"]
            got = per_query_metric(saved[subset][split], qrels, task.metadata.main_score)
            mean = sum(got.values()) / len(got)
            if abs(mean - main) > MAIN_SCORE_TOLERANCE:
                raise RuntimeError(
                    f"Per-query {task.metadata.main_score} mean {mean} differs from MTEB's main score {main} "
                    f"for {task_name} {subset} {split}"
                )
            prefix = f"{split}/{subset}/" if len(pairs) > 1 else ""
            per_query.update({prefix + qid: value for qid, value in got.items()})
    return TaskScore(task_name, main_score, per_query, predictions_path)


def compare(ref: TaskScore, cand: TaskScore) -> Comparison:
    if ref.per_query is None or cand.per_query is None:
        raise ValueError(f"Per-query scores are needed to compare {ref.task_name} and {cand.task_name}")
    if set(ref.per_query) != set(cand.per_query):
        raise ValueError(f"Query sets differ: {len(ref.per_query)} reference, {len(cand.per_query)} candidate")
    query_ids = tuple(sorted(ref.per_query))
    delta = np.array([cand.per_query[qid] - ref.per_query[qid] for qid in query_ids], dtype=np.float64)
    return Comparison(query_ids, delta, float(delta.mean()))


def sign_flip_p(delta: np.ndarray, seed: int, n_flips: int = 100_000) -> float:
    delta = np.asarray(delta, dtype=np.float64)
    nonzero = delta[delta != 0.0]
    if nonzero.size == 0:
        return 1.0
    magnitudes = np.abs(nonzero)
    observed = float(nonzero.sum())
    tolerance = 1e-12 * max(1.0, float(magnitudes.sum()))

    if nonzero.size <= EXACT_SIGN_FLIP_LIMIT:
        total = 2**nonzero.size
        count = 0
        for start in range(0, total, _CHUNK_ROWS):
            codes = np.arange(start, min(start + _CHUNK_ROWS, total), dtype=np.int64)
            signs = 1.0 - 2.0 * ((codes[:, None] >> np.arange(nonzero.size)) & 1)
            count += int(np.count_nonzero(signs @ magnitudes <= observed + tolerance))
        return count / total

    rng = np.random.default_rng(seed)
    count = 0
    remaining = n_flips
    while remaining:
        rows = min(remaining, _CHUNK_ROWS)
        signs = rng.integers(0, 2, size=(rows, nonzero.size)) * 2.0 - 1.0
        count += int(np.count_nonzero(signs @ magnitudes <= observed + tolerance))
        remaining -= rows
    return (1 + count) / (1 + n_flips)


def bootstrap_interval(delta: np.ndarray, seed: int, n_resamples: int = 10_000) -> tuple[float, float]:
    delta = np.asarray(delta, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = delta[rng.integers(0, delta.size, size=(n_resamples, delta.size))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def holm(pvalues: Mapping[str, float], m: int) -> dict[str, float]:
    if m < len(pvalues):
        raise ValueError(f"The family size m={m} is smaller than the {len(pvalues)} p-values given")
    adjusted = {}
    running = 0.0
    for rank, (name, p) in enumerate(sorted(pvalues.items(), key=lambda item: (item[1], item[0]))):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[name] = running
    return adjusted

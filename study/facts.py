from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

# `python study/facts.py` puts study/ first on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from embedparity.v1.calibrate import REPRODUCTION_TOLERANCE  # noqa: E402


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cover", type=Path, required=True)
    parser.add_argument("--pooling-harm", type=Path, required=True)
    parser.add_argument("--long-word", type=Path, nargs=2, required=True, metavar=("LLAMACPP_RUN", "OLLAMA_RUN"))
    parser.add_argument("--cache-finding", type=Path, required=True)
    parser.add_argument("--limit-finding", type=Path, required=True)
    parser.add_argument("--special-finding", type=Path, required=True)
    parser.add_argument("--bfloat16-finding", type=Path, required=True)
    parser.add_argument("--reproduction", type=Path, nargs="+", required=True, metavar="EARLIER_RUN")
    parser.add_argument("--hunt-scores", type=Path, nargs="+", required=True, metavar="SCORE")
    args = parser.parse_args()
    cover = load(args.cover)
    [setting] = load(args.pooling_harm)["settings"].values()
    [scored] = setting["results"]
    llamacpp, ollama = (load(path)["oracles"]["R/default:default"]["detail"]["min"] for path in args.long_word)
    unchanged = load(args.cache_finding)["imitate"]["tried"][0]
    # The first try of the cause search is the reference as it is, so its lowest cosine is the engine's own
    if unchanged["change"] != {}:
        raise ValueError(f"{args.cache_finding}: the first try changed {unchanged['change']}")
    limit = load(args.limit_finding)
    [cut, read] = limit["imitate"]["cause"]["limit"]
    scifact = next(h for h in limit["harm"] if h["task"] == "SciFact")
    special = load(args.special_finding)
    # The proof script prints the cosine of the shrunk text; the finding keeps that output as text
    [shown] = re.findall(r"cosine: \[([-0-9.e]+)\]", special["reproduce"]["detail"])
    earlier = next(h for h in load(args.bfloat16_finding)["harm"] if h["task"] == "SciFact")
    reproduced, missed = {}, {}
    for path in args.reproduction:
        run = load(path)
        reference = run["scores"]["reference/SciFact"]
        published = run["reproduction"]["published"]["SciFact"]["published"]
        reproduced[run["model"]] = reference
        if abs(reference - published) > REPRODUCTION_TOLERANCE:
            # The earlier run diagnosed only the scores it missed, by rerunning the reference with one thing changed
            variants = run["reproduction"]["diagnosis"]["SciFact"]["variants"]
            missed[run["model"]] = {
                "gap": reference - published,
                "bfloat16_gap": variants["bf16"]["score"] - published,
                "bfloat16_closer": abs(variants["bf16"]["score"] - published) < abs(reference - published),
            }
    # The hunter's reference for a model the earlier run also scored, from its default runs
    hunted: dict[str, list[float]] = {}
    for score in map(load, args.hunt_scores):
        hunted.setdefault(score["model"], []).append(score["reference"])
    both = sorted(set(reproduced) & set(hunted))
    facts = {
        "coverage": {
            "share": cover["covered"],
            "dense_downloads": cover["dense_downloads"],
            "gpu_mib": int(cover["gpu_bytes"]) // 2**20,
        },
        "pooling_ignored": {
            "task": scored["task"],
            "asked": scored["reference"],
            "served": scored["served"],
            "p": scored["p"],
            "queries": scored["queries"],
        },
        "long_word_cosine": {"llamacpp": llamacpp, "ollama": ollama},
        "cache_lowest_cosine": unchanged["lowest_cosine"],
        "length_limit": {"sentence_transformers": cut, "llamacpp": read, "scifact_change": scifact["mean_change"]},
        "special_token": {
            "text": special["shrink"]["text"],
            "cosine": float(shown),
            "separates": special["localise"]["separates"],
        },
        "bfloat16_earlier_run": {"scifact_change": earlier["mean_change"], "p": earlier["p"]},
        "reproduction": {
            "tolerance": REPRODUCTION_TOLERANCE,
            "models": len(reproduced),
            "within": len(reproduced) - len(missed),
            "missed": missed,
            "both_harnesses": len(both),
            "largest_gap_between_harnesses": max(abs(reproduced[m] - r) for m in both for r in hunted[m]),
        },
    }
    # As the paper prints them: a reader searching the data finds the rounded figure too
    facts["printed"] = {
        "coverage_share": float(f"{cover['covered']:.4f}"),
        "length_change": float(f"{scifact['mean_change']:.4f}"),
        "pooling_p": float(f"{scored['p']:.2f}"),
        "special_cosine": float(f"{float(shown):.4f}"),
        "bfloat16_earlier_change": float(f"{earlier['mean_change']:.4f}"),
        "bfloat16_earlier_p": float(f"{earlier['p']:.2f}"),
        # The text says above or below, so it prints the gap's size
        "reproduction_gaps": {model: float(f"{abs(entry['gap']):.4f}") for model, entry in missed.items()},
    }
    print(json.dumps(facts, indent=1))


if __name__ == "__main__":
    main()

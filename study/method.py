from __future__ import annotations

import json
import sys
from pathlib import Path

# `python study/method.py` puts study/ first on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from embedparity.core.gate import TAU  # noqa: E402
from embedparity.hunt import models  # noqa: E402
from embedparity.hunt.base import LAPTOP_LIMITS  # noqa: E402
from embedparity.hunt.judge.oracles import NOISE_MARGIN, ROUNDING_LIMIT  # noqa: E402
from embedparity.hunt.prove import scan  # noqa: E402


def cores(cpuset: str) -> int:
    first, last = cpuset.split("-")
    return int(last) - int(first) + 1


def main() -> None:
    # The settings the paper states, read from the code that applies them, so the two cannot disagree
    method = {
        "listed_models": models.LISTED,
        "covered_target": models.COVERED,
        "tau": TAU,
        "rounding_factor": NOISE_MARGIN,
        "rounding_cap": ROUNDING_LIMIT,
        "box_sample": {"queries": scan.BOX_SAMPLE[0], "documents": scan.BOX_SAMPLE[1]},
        "cpu_sample": {"queries": scan.SMALL_SAMPLE[0], "documents": scan.SMALL_SAMPLE[1]},
        "corpus_cap": scan.CAP_DOCUMENTS,
        "score_minutes": scan.SCORE_SECONDS / 60,
        "laptop_cores": cores(LAPTOP_LIMITS[LAPTOP_LIMITS.index("--cpuset-cpus") + 1]),
    }
    print(json.dumps(method, indent=1))


if __name__ == "__main__":
    main()

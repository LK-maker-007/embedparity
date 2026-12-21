from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

# `python study/stage2.py` puts study/ first on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from embedparity.core.scoring import holm  # noqa: E402

ENGINES = ("tei", "vllm", "sglang", "ollama", "llamacpp")
HEADERS = {"tei": "TEI", "vllm": "vLLM", "sglang": "SGLang", "ollama": "Ollama", "llamacpp": "llama.cpp"}
# The catalog's verdict folders, from strongest to weakest; a finding is new only once maintainers confirm it
VERDICTS = (
    "confirmed-new",
    "reported",
    "no-report-found",
    "known",
    "by-design",
    "false-alarm",
    "disputed",
    "not-read",
    "not-confirmed",
    "dismissed",
)


def findings(catalog: Path) -> list[dict[str, Any]]:
    out = []
    for path in sorted(catalog.glob("*/*/finding.json")):
        entry = json.loads(path.read_text(encoding="utf-8"))
        shown = bool((entry.get("reproduce") or {}).get("shown"))
        harm = []
        for scored in entry.get("harm") or []:
            if not isinstance(scored, dict):
                continue
            # A score by dot product, and the part of it the lengths alone explain, are tests of their own
            dot = scored.get("dot_product") or {}
            kinds = {"cosine": scored, "dot product": dot, "lengths alone": dot.get("lengths_alone") or {}}
            for kind, test in kinds.items():
                if test.get("p") is not None:
                    change = test.get("mean_change")
                    harm.append({"task": scored.get("task"), "kind": kind, "change": change, "p": test["p"]})
        out.append(
            {
                "folder": path.parts[-3],
                "id": entry["id"],
                "engine": entry["engine"],
                "model": entry["model"],
                "where": entry["where"],
                "oracle": entry["oracle"],
                "proven": shown,
                "cause": (entry.get("imitate") or {}).get("cause"),
                "harm": harm,
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog", type=Path)
    parser.add_argument("--tex", type=Path)
    parser.add_argument("--macros", type=Path)
    args = parser.parse_args()
    rows = findings(args.catalog)
    counted = Counter((row["engine"], row["folder"]) for row in rows)
    shown = [v for v in VERDICTS if any(row["folder"] == v for row in rows)]
    # Every harm test of every finding is one family; tests that share a served run are not independent
    tests = {f"{row['id']}/{i}": h["p"] for row in rows for i, h in enumerate(row["harm"])}
    adjusted = holm(tests, len(tests))
    lowest = min(((h["p"], row, h) for row in rows for h in row["harm"]), key=lambda t: t[0], default=None)
    at = None
    if lowest:
        _, row, test = lowest
        at = f"{row['engine']} {row['model']} {test['task']} {test['kind']}"
    summary = {
        "harm_tests": len(tests),
        "harm_min_p": lowest[0] if lowest else None,
        "harm_min_at": at,
        "harm_below_after_holm": sum(p < 0.05 for p in adjusted.values()),
        "findings": len(rows),
        "proven": sum(row["proven"] for row in rows),
        "by_verdict": {v: sum(row["folder"] == v for row in rows) for v in VERDICTS},
        "by_engine": {e: sum(row["engine"] == e for row in rows) for e in ENGINES},
        "explained": sum(row["cause"] is not None for row in rows),
    }
    table = {
        engine: {
            **{v: counted[engine, v] for v in shown},
            "all": sum(row["engine"] == engine for row in rows),
            "proven": sum(row["proven"] for row in rows if row["engine"] == engine),
        }
        for engine in ENGINES
    }
    # Only the quantities the paper prints: a results file of raw rows lets a typed number match by chance
    print(json.dumps({"summary": summary, "table": table}, indent=1, default=str))
    if args.macros:
        macros = {
            "HuntFindings": summary["findings"],
            "HuntProven": summary["proven"],
            "HuntExplained": summary["explained"],
            "HuntNoReport": summary["by_verdict"]["no-report-found"],
            "HuntKnown": summary["by_verdict"]["known"],
            "HuntNotRead": summary["by_verdict"]["not-read"],
            "HuntHarmTests": summary["harm_tests"],
            "HuntHarmMinP": f"{summary['harm_min_p']:.2g}" if tests else "?",
            "HuntHarmHolmBelow": summary["harm_below_after_holm"],
        }
        args.macros.write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()), encoding="utf-8")
    if args.tex:
        lines = [r"\begin{tabular}{l" + "r" * (len(shown) + 2) + "}", r"\toprule"]
        # A finding read but left without a verdict is shown as such, not as unread
        labels = {"not-read": "no verdict"}
        header = " & ".join(labels.get(v, v.replace("-", " ")) for v in shown)
        lines.append("engine & " + header + r" & all & proven \\")
        lines.append(r"\midrule")
        for engine in ENGINES:
            cells = [str(table[engine][v]) for v in shown]
            lines.append(
                f"{HEADERS[engine]} & "
                + " & ".join(cells)
                + f" & {table[engine]['all']} & {table[engine]['proven']}"
                + r" \\"
            )
        lines += [r"\bottomrule", r"\end{tabular}"]
        args.tex.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

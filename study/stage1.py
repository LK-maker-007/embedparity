from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

# `python study/stage1.py` puts study/ first on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from embedparity.core.scoring import holm  # noqa: E402

ENGINES = ("tei", "vllm", "sglang", "ollama", "llamacpp")
# The largest change in SciFact nDCG@10 the paper counts as matching the reference
WITHIN = 0.003
HEADERS = {"tei": "TEI", "vllm": "vLLM", "sglang": "SGLang", "ollama": "Ollama", "llamacpp": "llama.cpp"}
# Covered picks first, in the order of the coverage rule, then the earlier study's other models
MODELS = (
    ("minilm-l6", "all-MiniLM-L6-v2"),
    ("bge-m3", "bge-m3"),
    ("mpnet", "all-mpnet-base-v2"),
    ("gte-ml", "gte-multilingual-base"),
    ("granite-r2", "granite-emb.-small-en-r2"),
    ("nomic-embed-text-v1-5", "nomic-embed-text-v1.5"),
    ("qwen3-06b", "Qwen3-Embedding-0.6B"),
    ("gte-large-en-v1-5", "gte-large-en-v1.5"),
    ("bge-small", "bge-small-en-v1.5"),
    ("bge-base", "bge-base-en-v1.5"),
    ("bge-large", "bge-large-en-v1.5"),
    ("me5-small", "multilingual-e5-small"),
    ("me5-large", "multilingual-e5-large"),
    ("pmpnet", "para.-multiling.-mpnet-base-v2"),
    ("arctic-l2", "arctic-embed-l-v2.0"),
)


def phase3_cells(report: Path) -> dict[tuple[str, str], dict[str, Any]]:
    cells = json.loads(report.read_text(encoding="utf-8"))["cells"]
    out = {}
    for cell in cells.values() if isinstance(cells, dict) else cells:
        key, engine = Path(cell["path"]).parts[-3:-1]
        # The earlier study ran llama.cpp v1.1.1; the hunt's pin is v1.2.0, so that column comes from the hunt alone
        if engine == "llamacpp":
            continue
        ok = cell["status"] == "ok"
        out[key, engine] = {
            "source": "phase3",
            # A server that answered and then dropped requests crashed under load; one that never started refused
            "status": "served" if ok else ("crashed" if cell.get("error") == "InputsRejected" else "refused"),
            "detail": None if ok else root_cause(str(cell.get("detail") or ""), cell.get("error") or cell["status"]),
            "change": cell.get("l2_mean_delta") if ok else None,
            "interval": cell.get("l2_interval") if ok else None,
            "p": cell.get("l2_p") if ok else None,
            "below_tau": cell.get("d_case") if ok else None,
            "texts": cell.get("n") if ok else None,
            "run": cell["path"],
        }
    return out


def hunt_cells(roots: list[Path]) -> dict[tuple[str, str], dict[str, Any]]:
    out = {}
    for root in roots:
        for run in sorted(root.glob("hunt/runs/box/*/*/default/run.json")):
            key, engine = run.parts[-4], run.parts[-3]
            record = json.loads(run.read_text(encoding="utf-8"))
            score = root / "hunt" / "default" / "box" / key / engine / "score.json"
            scored = json.loads(score.read_text(encoding="utf-8")) if score.exists() else {}
            status = record["status"]
            if status == "ok" and "served" in scored:
                cell = {
                    "status": "served",
                    "detail": None,
                    "change": scored["mean_change"],
                    "interval": scored["interval"],
                    "p": scored["p"],
                    "below_tau": scored["wrong_texts"],
                    "texts": scored["texts"],
                }
            elif status == "ok":
                cell = {"status": "pending", "detail": scored.get("not_measured")}
            else:
                lost = re.search(r"(\d+) losses in a row", str(record.get("detail") or ""))
                fallback = f"the server died or hung {lost.group(1)} times in a row" if lost else status
                why = root_cause(str(record.get("detail") or ""), fallback)
                cell = {"status": "refused" if status == "config rejected" else "crashed", "detail": why}
            out[key, engine] = {"source": "hunt", "run": str(run), "tau": record.get("tau"), **cell}
    return out


def root_cause(detail: str, fallback: str) -> str:
    # A server's last error lines are its shutdown; the first one that names an exception is the cause
    lines = [line.strip() for line in detail.splitlines() if re.search(r"\w+(Error|Exception)\b.*:|^ERROR:", line)]
    lines = [line for line in lines if not re.search(r"CancelledError|SystemExit|root cause above", line)]
    return lines[0] if lines else fallback


def shorten(detail: str, limit: int = 110) -> str:
    found = re.search(r"(?:\w+\.)*(\w+(?:Error|Exception)\b.*)", detail)
    text = found.group(1) if found else detail
    # Paths, process ids, timestamps and errno say where the engine failed, not what failed
    text = re.sub(r"\s*\(/[^)]*\)|\s+at /\S+?(?=:\s)|\[Errno \d+\]\s*|['\"]?\}+$", "", text)
    end = text.find(". ")
    if 0 < end < limit:
        text = text[: end + 1]
    if len(text) <= limit:
        return text
    return text[: text.rfind(" ", 0, limit)].rstrip(" ,;:") + "..."


def latex(text: str) -> str:
    table = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_"}
    table |= {"{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    table |= {"<": r"\textless{}", ">": r"\textgreater{}"}
    return "".join(table.get(c, c) for c in text)


def render(cell: dict[str, Any] | None, footnotes: dict[str, str]) -> str:
    if cell is None:
        return r"\textemdash"
    if cell["status"] == "served":
        mark = "" if cell["source"] == "hunt" else r"$^\dagger$"
        return f"${cell['change']:+.4f}${mark}"
    if cell["status"] == "pending":
        return "pending"
    label = footnotes.setdefault(shorten(cell.get("detail") or cell["status"]), chr(ord("a") + len(footnotes)))
    return f"{cell['status']}$^{{{label}}}$"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase3", type=Path, required=True)
    parser.add_argument("--hunt", type=Path, nargs="+", required=True)
    parser.add_argument("--pins", type=Path, required=True)
    parser.add_argument("--tex", type=Path)
    parser.add_argument("--macros", type=Path)
    args = parser.parse_args()
    earlier, hunted = phase3_cells(args.phase3), hunt_cells(args.hunt)
    cells = {**earlier, **{k: v for k, v in hunted.items() if v["status"] != "pending" or k not in earlier}}
    # Cells both harnesses served are the check that the two agree
    both = [
        {"model": k[0], "engine": k[1], "phase3": earlier[k]["change"], "hunt": hunted[k]["change"]}
        for k in sorted(set(earlier) & set(hunted))
        if earlier[k]["status"] == hunted[k]["status"] == "served"
    ]
    rows = [
        {"model": key, "engine": engine, **cells[key, engine]}
        for key, _ in MODELS
        for engine in ENGINES
        if (key, engine) in cells
    ]
    served = [row for row in rows if row["status"] == "served"]
    adjusted = holm({f"{r['model']}/{r['engine']}": r["p"] for r in served}, len(served))
    for row in served:
        row["p_holm"] = adjusted[f"{row['model']}/{row['engine']}"]
    summary = {
        "cells": len(rows),
        "served": len(served),
        "refused": sum(row["status"] not in ("served", "pending") for row in rows),
        "pending": sum(row["status"] == "pending" for row in rows),
        "threshold": WITHIN,
        "served_within": sum(abs(row["change"]) <= WITHIN for row in served),
        "largest": sorted(
            ({k: r[k] for k in ("model", "engine", "change", "p", "p_holm")} for r in served),
            key=lambda r: -abs(r["change"]),
        )[:5],
    }
    published = {
        m["key"]: m["published"]["SciFact"]
        for m in json.loads(args.pins.read_text(encoding="utf-8"))["models"]
        if "SciFact" in (m.get("published") or {})
    }
    named = {}
    for row in rows:
        cell = {k: row.get(k) for k in ("status", "change", "p", "p_holm", "below_tau", "texts")}
        if row["status"] == "served":
            # As the paper prints them: a reader searching the data finds the rounded figure too
            cell["printed"] = {
                "change": float(f"{row['change']:+.4f}"),
                "p": float(f"{row['p']:.3f}"),
                "p_holm": float(f"{row['p_holm']:.2f}"),
            }
        if row["status"] == "served" and row["model"] in published:
            # The loss as printed (a positive number) and as a share of the model's published score
            cell |= {"loss": -row["change"], "published": published[row["model"]]}
            cell["share_lost"] = -row["change"] / published[row["model"]]
        named[f"{row['model']}/{row['engine']}"] = cell
    gap = max((abs(b["phase3"] - b["hunt"]) for b in both), default=0.0)
    harnesses = {"cells": len(both), "largest_gap": gap}
    # Only the quantities the paper prints, each under its cell's name
    print(json.dumps({"summary": summary, "cells": named, "both_harnesses": harnesses}, indent=1))
    if args.macros:
        # The paper's text reads its numbers from here, so a rerun changes text and table together
        top = {f"{r['model']}/{r['engine']}": r for r in summary["largest"]}

        def change(name: str) -> str:
            return f"${top[name]['change']:+.4f}$" if name in top else "?"

        macros = {
            "StageCells": summary["cells"],
            "StageServed": summary["served"],
            "StageRefused": summary["refused"],
            "StagePending": summary["pending"],
            "StageWithin": summary["served_within"],
            "StageBgeLargeSglang": change("bge-large/sglang"),
            "StageBgeBaseSglang": change("bge-base/sglang"),
            "StageMinilmLlamacpp": change("minilm-l6/llamacpp"),
            "StageQwenSglang": change("qwen3-06b/sglang"),
            "StageGraniteVllm": change("granite-r2/vllm"),
            "StageQwenSglangP": f"{top['qwen3-06b/sglang']['p']:.3f}" if "qwen3-06b/sglang" in top else "?",
            "StageQwenSglangHolm": f"{top['qwen3-06b/sglang']['p_holm']:.2f}" if "qwen3-06b/sglang" in top else "?",
            "StageHolmBelow": sum(r["p_holm"] < 0.05 for r in served),
            "StageBoth": len(both),
            "StageHarnessGap": f"{gap:.4f}",
        }
        args.macros.write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()), encoding="utf-8")
    if args.tex:
        footnotes: dict[str, str] = {}
        lines = [
            r"\begin{tabular}{l" + "r" * len(ENGINES) + "}",
            r"\toprule",
            "model & " + " & ".join(HEADERS[e] for e in ENGINES) + r" \\",
            r"\midrule",
        ]
        for key, name in MODELS:
            lines.append(f"{name} & " + " & ".join(render(cells.get((key, e)), footnotes) for e in ENGINES) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        notes = "; ".join(f"$^{label}$ {latex(detail)}" for detail, label in footnotes.items())
        args.tex.write_text("\n".join(lines) + "\n\n\\smallskip\\footnotesize " + notes + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

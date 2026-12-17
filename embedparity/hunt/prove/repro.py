from __future__ import annotations

import json
import shlex
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from embedparity.core import engines
from embedparity.core.engines import HEALTH

CHECK = """from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

NAME, REVISION, KIND, TAU = {name!r}, {revision!r}, {kind!r}, {tau!r}
ASKED, POSITION = {asked!r}, {position!r}
HERE = Path(__file__).parent


def vectors(value):
    if isinstance(value, list) and value and all(isinstance(v, (int, float)) for v in value):
        return [value]
    items = value.values() if isinstance(value, dict) else value if isinstance(value, list) else []
    return [row for item in items for row in vectors(item)]


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


reply = json.loads((HERE / "reply-0.json").read_text("utf-8"))
if isinstance(reply, dict) and reply.get("error"):
    sys.exit(f"NOT SHOWN: the engine refused the request: {{reply['error']}}")
# An engine can answer 200 with an empty vector; that is a row of width 0, not a missing one
served = vectors(reply) or [[]]
if KIND in ("reference", "length"):
    from sentence_transformers import SentenceTransformer

    local = os.environ.get("MODEL")
    model = SentenceTransformer(local or NAME, revision=None if local else REVISION, trust_remote_code={trust!r})
    expected = model.encode(json.loads((HERE / "texts.json").read_text("utf-8")), prompt="")
    expected = [row[:ASKED] for row in expected] if ASKED else expected
    values = [cosine(a, b) if len(a) == len(b) else 0.0 for a, b in zip(served, expected)]
    print("width served:", len(served[0]), "expected:", len(expected[0]))
    print("engine against sentence-transformers, cosine:", values)
    if KIND == "length":
        lengths = [(float(np.linalg.norm(a)), float(np.linalg.norm(b))) for a, b in zip(served, expected)]
        shown = max(min(abs(a - 1), abs(a - b)) for a, b in lengths) > 1e-4
        print("vector length, engine and sentence-transformers:", lengths)
    else:
        shown = min(values) < TAU
else:
    other = vectors(json.loads((HERE / "reply-1.json").read_text("utf-8")))
    rows = list(zip(served, other)) if KIND == "setting" else [(served[POSITION], other[0])]
    values = [cosine(a, b) for a, b in rows]
    norms = [abs(np.linalg.norm(a) - np.linalg.norm(b)) for a, b in rows]
    if KIND == "setting":
        shown = min(values) >= TAU and max(norms) <= 1e-4
        print("with and without the setting, cosine:", values, "difference in length:", norms)
    else:
        shown = values[0] < TAU
        print("the same text in a batch and alone, cosine:", values[0])
print("SHOWN" if shown else "NOT SHOWN")
sys.exit(0 if shown else 1)
"""


def _quoted(arg: str) -> str:
    for folder, name in ((engines.DATA, "CACHE"), (Path.home() / ".cache" / "huggingface" / "hub", "HF_HUB")):
        if str(folder) in arg:
            return f'"{arg.replace(str(folder), "$" + name)}"'
    return shlex.quote(arg)


def server_lines(engine: str, launched: Sequence[Sequence[str]], url: str, pull: str | None) -> list[str]:
    # llama.cpp is started twice, the first time only to read its context; the last start is the one served
    servers = [command for command in launched if "-d" in command]
    steps = [command for command in launched if "-d" not in command] + servers[-1:]
    lines = []
    for command in steps:
        args = list(command)
        if "--name" in args:
            args[args.index("--name") + 1] = "embedparity-repro"
        lines.append("docker " + " ".join(_quoted(arg) for arg in args))
    lines.append(f"until curl -sf {url}{HEALTH[engine]} > /dev/null; do sleep 2; done")
    if pull is not None:
        lines.append(f"curl -s {url}/api/pull -d {shlex.quote(json.dumps({'model': pull}))}")
    return lines


def write(
    out: Path,
    kind: str,
    steps: Sequence[tuple[list[str], str, list[dict[str, Any]]]],
    texts: Sequence[str],
    entry: dict[str, Any],
    tau: float,
    trust: bool,
    asked: int | None = None,
    position: int = 0,
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    lines = ["#!/usr/bin/env bash", "set -euo pipefail", 'cd "$(dirname "$0")"']
    lines += ['export CACHE="${CACHE:-$PWD/cache}" HF_HUB="${HF_HUB:-$HOME/.cache/huggingface/hub}"']
    lines += ["trap 'docker rm -f embedparity-repro > /dev/null 2>&1 || true' EXIT"]
    number = 0
    for server, url, bodies in steps:
        lines += ["docker rm -f embedparity-repro > /dev/null 2>&1 || true", *server]
        for body in bodies:
            (out / f"request-{number}.json").write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
            header = "-H 'Content-Type: application/json'"
            lines.append(f"curl -s {url} {header} -d @request-{number}.json > reply-{number}.json")
            number += 1
    (out / "repro.sh").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "texts.json").write_text(json.dumps(list(texts), ensure_ascii=False), encoding="utf-8")
    check = CHECK.format(
        name=entry["name"],
        revision=entry["revision"],
        kind=kind,
        tau=tau,
        trust=trust,
        asked=asked,
        position=position,
    )
    (out / "check.py").write_text(check, encoding="utf-8")


def run(out: Path, check: Sequence[str], env: dict[str, str]) -> dict[str, Any]:
    serve = subprocess.run(["bash", str(out / "repro.sh")], capture_output=True, text=True, env=env)
    (out / "repro.log").write_text(serve.stdout + serve.stderr, encoding="utf-8")
    if serve.returncode != 0:
        return {"shown": False, "detail": f"repro.sh ended with {serve.returncode}"}
    done = subprocess.run(list(check), capture_output=True, text=True, env=env)
    (out / "check.log").write_text(done.stdout + done.stderr, encoding="utf-8")
    return {"shown": done.returncode == 0, "detail": done.stdout}

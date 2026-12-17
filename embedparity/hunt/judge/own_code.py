from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from embedparity.core.tei import DOCKER_CONTEXT

GUEST = Path(__file__).with_name("own_reference.py")
TORCH = "2.4.1"
CPU_INDEX = " --index-url https://download.pytorch.org/whl/cpu"
# The oldest transformers the container's sentence-transformers accepts; older models run on it
OLDEST = (4, 41, 2)


@dataclass(frozen=True)
class OwnReference:
    ref: np.ndarray
    floor: np.ndarray
    ids: list[list[int]]
    limit: int
    packages: dict[str, Any]


def ships_code(snapshot: Path) -> bool:
    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    return "AutoModel" in (config.get("auto_map") or {})


def transformers_version(snapshot: Path) -> str:
    written = json.loads((snapshot / "config.json").read_text(encoding="utf-8")).get("transformers_version", "")
    parts = [int(part) for part in written.split(".")[:3] if part.isdigit()]
    return written if len(parts) == 3 and tuple(parts) >= OLDEST else ".".join(map(str, OLDEST))


def dockerfile(version: str, gpu: bool) -> str:
    return (
        "FROM docker.io/library/python:3.11-slim\n"
        f"RUN pip install --no-cache-dir torch=={TORCH}{'' if gpu else CPU_INDEX}\n"
        f"RUN pip install --no-cache-dir transformers=={version} 'sentence-transformers<6' einops\n"
    )


def image(version: str, gpu: bool) -> str:
    tag = f"embedparity-own-code:{version}-{'gpu' if gpu else 'cpu'}"
    docker = ["docker", "--context", DOCKER_CONTEXT]
    if subprocess.run([*docker, "image", "inspect", tag], capture_output=True).returncode != 0:
        subprocess.run([*docker, "build", "-t", tag, "-"], input=dockerfile(version, gpu).encode("utf-8"), check=True)
    return tag


def container(
    model_dir: Path, work: Path, limits: Sequence[str], gpu: bool, env: Mapping[str, str], extra: Sequence[str] = ()
) -> list[str]:
    mounts = ["-v", f"{model_dir.resolve()}:/model:ro", "-v", f"{work.resolve()}:/work", *extra]
    # The model's code is someone else's: no network, no write access outside /work, not root
    variables = {"HOME": "/tmp", "HF_HUB_OFFLINE": "1", **env}
    user = ["--user", f"{os.getuid()}:{os.getgid()}"]
    flags = [*user, *(arg for name, value in variables.items() for arg in ("-e", f"{name}={value}"))]
    tag = image(transformers_version(model_dir), gpu)
    start = ["docker", "--context", DOCKER_CONTEXT, "run", "--rm", "--network", "none"]
    return [*start, *limits, *flags, *mounts, tag]


def encode(model_dir: Path, texts: Sequence[str], work: Path, limits: Sequence[str], gpu: bool) -> OwnReference:
    work.mkdir(parents=True, exist_ok=True)
    (work / "texts.json").write_text(json.dumps(list(texts)), encoding="utf-8")
    command = container(model_dir, work, limits, gpu, {}, ["-v", f"{GUEST}:/own_reference.py:ro"])
    subprocess.run([*command, "python", "/own_reference.py"], check=True)
    saved = json.loads((work / "ids.json").read_text(encoding="utf-8"))
    return OwnReference(
        np.load(work / "ref.npy"),
        np.load(work / "floor.npy"),
        saved["ids"],
        int(saved["limit"]),
        json.loads((work / "packages.json").read_text(encoding="utf-8")),
    )

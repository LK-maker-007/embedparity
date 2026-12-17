from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

import session.hunt as hunt
from session.run import Session

ROOT = Path(__file__).parents[2]


def test_pairs_run_in_order_stop_at_the_cap_and_report_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    session, ran, codes = Session(0.0, 1.0, 3.0), [], iter([0, 1])
    spent = iter([0.0, 0.0, 1.0, 1.0, 1.0, 2.5, 2.5, 2.5])
    monkeypatch.setattr(session, "spent", lambda: next(spent))

    def step(session_, name, args, env, module):
        ran.append((name, args[0], module))
        return next(codes)

    monkeypatch.setattr(hunt, "run_step", step)
    outcomes = hunt.run_pairs(session, [("m", "sglang"), ("m", "vllm"), ("n", "sglang")])
    assert ran == [("hunt-m-sglang", "auto", "embedparity.hunt"), ("hunt-m-vllm", "auto", "embedparity.hunt")]
    assert outcomes["m/sglang"] == "done" and outcomes["m/vllm"] == "exit 1"
    assert outcomes["n/sglang"].startswith("not started")


@pytest.mark.parametrize("layout", ["engines", "where"])
def test_images_of_several_engines_are_read_from_either_pin_file(layout: str, tmp_path: Path) -> None:
    images = {name: {"images": {"serve": f"{name}@sha256:1"}} for name in ("sglang", "vllm", "tei")}
    pins = {"engines": images} if layout == "engines" else {"where": {"box": images}}
    (tmp_path / "pins.json").write_text(json.dumps(pins))
    docker = tmp_path / "docker"
    docker.write_text(
        '#!/bin/bash\necho "$@" >> "$(dirname "$0")/calls"\n[ "$1" = pull ] || echo "[\\"${@: -1}\\"]"\n'
    )
    docker.chmod(0o755)
    command = ["bash", str(ROOT / "session" / "engine_images.sh"), str(tmp_path / "pins.json"), "sglang,vllm"]
    done = subprocess.run(command, capture_output=True, text=True, env={"PATH": f"{tmp_path}:/usr/bin:/bin"})
    assert done.returncode == 0, done.stdout + done.stderr
    pulled = [line for line in (tmp_path / "calls").read_text().splitlines() if line.startswith("pull")]
    assert pulled == ["pull sglang@sha256:1", "pull vllm@sha256:1"]

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from embedparity.core.guard import signature
from embedparity.hunt.attack.flags import Config
from embedparity.hunt.attack.inputs import Probe
from embedparity.hunt.judge.loud import loud_oracles, mark
from embedparity.hunt.ledger import Finding
from embedparity.hunt.prove import loud as prove_loud
from embedparity.hunt.prove import repro

DIED = "AssertionError: assert torch.equal(positions, expected_pos)"


def write(folder: Path, entries: list[dict]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "loud.jsonl").write_text("".join(json.dumps(e) + "\n" for e in entries))


def loss(kind: str, texts: list[str], sign: str = DIED) -> dict:
    return {"kind": kind, "texts": texts, "signature": sign, "limit": 60.0, "log": f"loud/{kind}.log"}


def test_each_way_a_server_was_lost_is_one_finding_and_records_are_not(tmp_path: Path) -> None:
    probes = [Probe(f"p{i}", "natural", t, {}) for i, t in enumerate(["a", "b", "c", "d"])]
    write(
        tmp_path,
        [
            loss("died", ["a", "b"]),
            loss("died", ["c"]),
            loss("errored", ["d"], "ValueError: bad"),
            loss("dropped", ["a"], "TimeoutError"),
            loss("hung", ["not a probe"], "hang"),
        ],
    )
    found = loud_oracles(tmp_path, probes)
    assert set(found) == {f"L/{mark(DIED)}", f"L/{mark('ValueError: bad')}", f"L/{mark('hang')}"}
    died = found[f"L/{mark(DIED)}"]
    assert died.failing == ("p0", "p1", "p2") and died.detail["losses"] == 2 and died.detail["kinds"] == ["died"]
    assert found[f"L/{mark('hang')}"].failing == ()
    assert loud_oracles(tmp_path / "none", probes) == {}


def finding(source: Path, sign: str = DIED) -> Finding:
    return Finding(
        "sglang", "m", "box", f"L/{mark(sign)}", "default:default", "", Config("sglang"), "/v1/embeddings", {},
        "hub", ("p0",), str(source),
    )  # fmt: skip


def test_a_finding_reads_its_own_lost_requests_from_a_run_or_a_path(tmp_path: Path) -> None:
    write(tmp_path / "run", [loss("died", ["a"]), loss("errored", ["b"], "other")])
    assert [e["texts"] for e in prove_loud.lost_requests(finding(tmp_path / "run" / "passes"))] == [["a"]]
    write(tmp_path / "path", [loss("died", ["c"])])
    assert [e["texts"] for e in prove_loud.lost_requests(finding(tmp_path / "path"))] == [["c"]]


def test_a_lost_server_is_confirmed_on_fresh_servers_and_shrunk_to_the_texts_that_lose_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(tmp_path, [loss("died", ["a", "b", "killer", "c"])])
    tried = []

    def lost_again(bench, found, texts, sign, limit):
        tried.append(list(texts))
        return sign == DIED and "killer" in texts

    monkeypatch.setattr(prove_loud, "lost_again", lost_again)
    confirmed = prove_loud.confirm_loud(None, finding(tmp_path))
    assert confirmed["state"] == "confirmed" and confirmed["attempts"] == [True, True, True]
    assert confirmed["kind"] == "died" and confirmed["limit"] == 60.0
    small = prove_loud.shrink_loud(None, finding(tmp_path), confirmed)
    assert small["unit"] == "request" and small["texts"] == ["killer"] and small["signature"] == DIED
    assert len(tried) <= 3 + prove_loud.SHRINK_STARTS
    monkeypatch.setattr(prove_loud, "lost_again", lambda *args: False)
    assert prove_loud.confirm_loud(None, finding(tmp_path))["state"] == "not seen again"
    nothing = finding(tmp_path / "other" / "passes")
    assert prove_loud.confirm_loud(None, nothing)["detail"] == "no lost request is on disk"


@pytest.mark.parametrize(
    ("state", "status", "health", "log", "expected"),
    [
        ({"Running": False, "ExitCode": 1}, "000", "000", f"INFO\n{DIED}\n", "SHOWN"),
        ({"Running": False}, "000", "000", "INFO\nValueError: other\n", "NOT SHOWN"),
        ({"Running": True}, "200", "200", f"{DIED}\n", "NOT SHOWN"),
        (None, "000", "000", f"{DIED}\n", "SHOWN"),
    ],
)
def test_the_script_names_the_way_the_server_was_lost_by_the_guards_own_reading_of_its_log(
    tmp_path: Path, state: dict | None, status: str, health: str, log: str, expected: str
) -> None:
    body = {"model": "m", "input": ["killer"]}
    repro.write_loud(tmp_path, ["docker run x"], "http://h:1/v1/embeddings", "http://h:1/health", body, "died", DIED)
    script = (tmp_path / "repro.sh").read_text()
    assert "--max-time 600" in script and "docker inspect" in script and "docker logs" in script
    assert json.loads((tmp_path / "request-0.json").read_text()) == body
    (tmp_path / "state.json").write_text("" if state is None else json.dumps(state))
    (tmp_path / "status.txt").write_text(status)
    (tmp_path / "health.txt").write_text(health)
    (tmp_path / "server.log").write_text(log)
    done = subprocess.run([sys.executable, str(tmp_path / "check.py")], capture_output=True, text=True)
    assert done.stdout.strip().splitlines()[-1] == expected, done.stdout + done.stderr
    assert (done.returncode == 0) is (expected == "SHOWN")
    assert signature(log, None) in done.stdout

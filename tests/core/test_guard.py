from __future__ import annotations

import json
from pathlib import Path

import pytest

from embedparity.core import guard


class Box:
    def __init__(self, running: bool = True, healthy: bool = True) -> None:
        self.running, self.answers, self.restarted = running, healthy, 0
        self.log = "INFO start\nWARNING slow\nAssertionError: assert torch.equal(positions, expected_pos) at 0x7f3a\n"

    def server(self, out: Path) -> guard.Server:
        def restart() -> None:
            self.restarted += 1
            self.running = True

        return guard.Server(
            "c", out, restart, lambda: {"Running": self.running}, lambda: self.log, lambda: self.answers
        )


def watched(tmp_path: Path, box: Box) -> str:
    url = f"http://127.0.0.1:{len(guard.SERVERS) + 9000}"
    guard.register(url, box.server(tmp_path))
    return url


def lines(tmp_path: Path) -> list[dict]:
    return [json.loads(line) for line in (tmp_path / "loud.jsonl").read_text().splitlines()]


def test_a_signature_keeps_the_words_and_drops_what_changes_between_runs() -> None:
    log = "ok\nRuntimeError: shape '[2, 514]' at /opt/x/y.py:93 ptr 0xdeadbeef took 12.5 s\nINFO done\n"
    assert guard.signature(log, None) == "RuntimeError: shape '…' at /…:# ptr # took # s"
    assert guard.signature("INFO only\n", '{"error":"out of range 7"}') == "{'…':'…'}"
    assert guard.signature("", None) == "no error line"


def test_a_server_not_watched_is_asked_as_before(tmp_path: Path) -> None:
    asked = []
    assert guard.guarded("http://nowhere:1", ["a"], lambda limit: asked.append(limit) or (500, "x"), 7.0) == (500, "x")
    assert asked == [7.0] and not (tmp_path / "loud.jsonl").exists()


def test_a_server_that_dies_is_logged_first_then_started_again(tmp_path: Path) -> None:
    box = Box()
    url = watched(tmp_path, box)

    def dies(limit: float):
        box.running = False
        raise ConnectionError("reset")

    with pytest.raises(ConnectionError):
        guard.guarded(url, ["a", "b"], dies, 600.0)
    [entry] = lines(tmp_path)
    assert entry["kind"] == "died" and entry["texts"] == ["a", "b"] and box.restarted == 1
    assert entry["signature"] == "AssertionError: assert torch.equal(positions, expected_pos) at #"
    assert Path(entry["log"]).read_text() == box.log and entry["restart_seconds"] is not None
    assert guard.SERVERS[url].generation == 1


def test_an_error_status_on_a_running_server_is_kept_without_a_restart(tmp_path: Path) -> None:
    box = Box()
    url = watched(tmp_path, box)
    assert guard.guarded(url, ["a"], lambda limit: (500, "boom"), 600.0) == (500, "boom")
    assert guard.guarded(url, ["a"], lambda limit: (422, "too long"), 600.0) == (422, "too long")
    assert [entry["kind"] for entry in lines(tmp_path)] == ["errored"] and box.restarted == 0


@pytest.mark.parametrize(("healthy", "kind", "restarts"), [(False, "hung", 1), (True, "dropped", 0)])
def test_no_answer_is_a_hang_only_when_the_server_stops_answering_its_health_check(
    tmp_path: Path, healthy: bool, kind: str, restarts: int
) -> None:
    box = Box(healthy=healthy)
    url = watched(tmp_path, box)

    def silent(limit: float):
        raise TimeoutError("timed out")

    with pytest.raises(TimeoutError):
        guard.guarded(url, ["a"], silent, 600.0)
    [entry] = lines(tmp_path)
    assert entry["kind"] == kind and box.restarted == restarts and ("log" in entry) is (kind == "hung")


def test_three_losses_in_a_row_stop_the_server_and_an_answer_between_resets_the_count(tmp_path: Path) -> None:
    box = Box()
    url = watched(tmp_path, box)

    def dies(limit: float):
        box.running = False
        raise ConnectionError("reset")

    for _ in range(2):
        with pytest.raises(ConnectionError):
            guard.guarded(url, ["a"], dies, 600.0)
    guard.guarded(url, ["b"], lambda limit: (200, "[]"), 600.0)
    for _ in range(2):
        with pytest.raises(ConnectionError):
            guard.guarded(url, ["a"], dies, 600.0)
    with pytest.raises(guard.ServerUnstable, match="3 losses in a row"):
        guard.guarded(url, ["a"], dies, 600.0)
    assert box.restarted == 4 and len(lines(tmp_path)) == 5
    assert issubclass(guard.ServerUnstable, guard.EngineStartError)


def test_the_limit_is_measured_per_server_once_it_has_answered_twenty_times(tmp_path: Path) -> None:
    server = Box().server(tmp_path)
    assert server.limit() == guard.FIRST_LIMIT_S
    for _ in range(19):
        server.answered(0.5)
    assert server.limit() == guard.FIRST_LIMIT_S
    server.answered(0.5)
    assert server.limit() == guard.MIN_LIMIT_S
    for _ in range(100):
        server.answered(10.0)
    assert server.limit() == pytest.approx(200.0)
    server.fixed = 33.0
    assert server.limit() == 33.0


def test_a_server_kept_down_for_a_proof_is_not_started_again(tmp_path: Path) -> None:
    box = Box()
    url = watched(tmp_path, box)
    guard.SERVERS[url].restarts = False

    def dies(limit: float):
        box.running = False
        raise ConnectionError("reset")

    with pytest.raises(ConnectionError):
        guard.guarded(url, ["a"], dies, 600.0)
    [entry] = lines(tmp_path)
    assert entry["kind"] == "died" and box.restarted == 0 and entry["restart_seconds"] is None

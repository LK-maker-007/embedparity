from __future__ import annotations

import base64
import hashlib
import json
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
from transformers import AutoTokenizer

from embedparity.hunt.attack import passes
from embedparity.hunt.attack.inputs import Probe
from embedparity.hunt.attack.mutate import OPERATORS, next_round, run_rounds
from embedparity.hunt.attack.passes import NOT_SENT, Send, Target, run_all, sender
from embedparity.hunt.judge.evaluate import evaluate, findings

WIDTH = 8
FAULTS = (
    "clean",
    "batch",
    "order",
    "random",
    "concurrent",
    "history",
    "duplicate",
    "zero",
    "norm",
    "reference",
    "reject",
    "dims-prefix",
    "dims-ignored",
    "dims-rejected",
    "json-rounding",
    "width",
)


def base(text: str) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "little")
    row = np.random.default_rng(seed).standard_normal(WIDTH)
    return row / np.linalg.norm(row)


def nudge(row: np.ndarray, salt: str) -> np.ndarray:
    moved = row + 0.2 * base(salt)
    return moved / np.linalg.norm(moved)


class FakeServer:
    def __init__(self, fault: str) -> None:
        self.fault = fault
        self.lock = threading.Lock()
        self.in_flight = 0
        self.last = ""
        self.calls = 0
        self.poisoned = False
        self.kept: set[str] = set()

    def rows(self, texts: list[str], busy: bool) -> list[list[float]]:
        out = []
        with self.lock:
            self.calls += 1
            calls, last = self.calls, self.last
            self.last = texts[-1]
        seen: set[str] = set()
        for position, text in enumerate(texts):
            row = base(text)
            if self.fault == "batch" and len(texts) > 1:
                row = nudge(row, "|".join(texts))
            elif self.fault == "order" and len(texts) > 1:
                row = nudge(row, f"position {position}")
            elif self.fault == "random":
                row = nudge(row, f"call {calls}")
            elif self.fault == "concurrent" and busy:
                row = nudge(row, "busy")
            elif self.fault == "history" and len(texts) == 1 and last[:20] == text[:20] and last != text:
                row = nudge(row, "history")
            elif self.fault == "duplicate" and text in seen:
                row = nudge(row, "duplicate")
            elif self.fault == "cancel" and self.poisoned:
                # State left behind by a client that hung up leaks into the next request
                row = nudge(row, "cancel")
                self.poisoned = False
            elif self.fault == "width":
                row = np.append(row, 0.0)
            elif self.fault == "tab" and "\t" in text:
                row = nudge(row, "tab")
            elif self.fault == "long-word" and any(len(word) > 100 for word in text.split()):
                row = nudge(row, "long word")
            elif self.fault == "reject" and text == "edge zero":
                raise ValueError("rejected")
            elif self.fault == "zero" and text == "edge zero":
                row = np.zeros(WIDTH)
            elif self.fault == "norm" and text.startswith("natural 3"):
                row = 2.0 * row
            elif self.fault == "evicted" and len(texts) == 1 and text in self.kept and len(self.kept) >= 24:
                # A cache that outgrew its room hands back another entry for a text it has seen
                row = nudge(row, "evicted")
            elif self.fault == "length":
                row = 1.003 * row
            elif self.fault == "reference" and text.startswith("natural 5"):
                row = nudge(row, "reference")
            seen.add(text)
            self.kept.add(text)
            out.append(row.tolist())
        return out

    def cut(self, rows: list[list[float]], asked: int) -> list[list[float]]:
        if self.fault == "dims-rejected":
            raise ValueError("dimensions not supported")
        if self.fault == "dims-ignored":
            return rows
        if self.fault == "dims-prefix":
            return [row[-asked:] for row in rows]
        return [row[:asked] for row in rows]

    def openai(self, rows: list[list[float]], encoding: str) -> dict:
        data = []
        for index, row in enumerate(rows):
            single = np.asarray(row, dtype="<f4")
            if encoding == "base64":
                embedding: object = base64.b64encode(single.tobytes()).decode("ascii")
            elif self.fault == "json-rounding":
                embedding = [round(float(v), 3) for v in single]
            else:
                embedding = [float(v) for v in single]
            data.append({"index": index, "embedding": embedding})
        return {"data": data}


@contextmanager
def serve(fault: str) -> Iterator[str]:
    fake = FakeServer(fault)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            openai = self.path == "/v1/embeddings"
            # Only the raw-socket cancel omits the header urllib always sends
            cancelled = self.headers.get("User-Agent") is None
            texts = payload["input"] if openai else payload["inputs"]
            with fake.lock:
                fake.in_flight += 1
            # A real engine takes milliseconds per request, so requests released together overlap
            time.sleep(0.005)
            with fake.lock:
                busy = fake.in_flight > 1
            try:
                rows = fake.rows(texts, busy)
                if cancelled and fake.fault == "cancel":
                    fake.poisoned = True
                if fake.fault == "route" and openai:
                    rows = [nudge(np.asarray(row), "route").tolist() for row in rows]
                if payload.get("dimensions"):
                    rows = fake.cut(rows, payload["dimensions"])
                reply = fake.openai(rows, payload.get("encoding_format", "float")) if openai else rows
                body = json.dumps(reply).encode("utf-8")
                code = 200
            except ValueError:
                body, code = b'{"error": "rejected"}', 400
            finally:
                with fake.lock:
                    fake.in_flight -= 1
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args) -> None:
            pass

    class Server(ThreadingHTTPServer):
        # The default listen backlog of 5 drops the 33 connections a concurrency round opens at once
        request_queue_size = 128

    server = Server(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def probes() -> list[Probe]:
    out = [Probe(f"natural-{i:02d}", "natural", f"natural {i} words of a sentence") for i in range(40)]
    out.append(Probe("edge-zero", "edge", "edge zero"))
    for group in range(4):
        for member in range(4):
            text = f"shared prefix {group:02d} tail {member}"
            out.append(Probe(f"prefix-{group}-{member}", "prefix", text, {"group": group}))
    return out


def api_senders(url: str) -> dict[str, Send]:
    return {
        "dimensions": sender(Target("tei", url, "tei", "fake", {"dimensions": WIDTH // 2})),
        "float": sender(Target("tei", url, "openai", "fake", {"encoding_format": "float"})),
        "base64": sender(Target("tei", url, "openai", "fake", {"encoding_format": "base64"})),
    }


@pytest.mark.parametrize("fault", FAULTS)
def test_each_planted_fault_trips_its_oracle_and_no_other(fault: str, tmp_path: Path) -> None:
    items = probes()
    ref = np.stack([base(p.text) for p in items])
    with serve(fault) as url:
        results = run_all(sender(Target("tei", url, "tei", "fake")), items, tmp_path / fault, api=api_senders(url))
    oracles = evaluate(results, items, ref, ref, WIDTH)
    fired = findings(oracles)
    expected = {
        "clean": set(),
        "batch": {"R", "S1", "S2", "D"},
        "order": {"R", "S1", "S2", "S6", "D"},
        "random": {"R", "S1", "S2", "S3", "S4-8", "S4-32", "S5", "D", "E"},
        "concurrent": {"S4-8", "S4-32"},
        "history": {"S5"},
        "duplicate": {"S6"},
        "zero": {"S7/served", "S7/alone", "S7/shuffled", "S7/permuted", "S7/repeat", "S7/duplicate-first"}
        | {"S7/duplicate-second", "S7/concurrent-8", "S7/concurrent-32"},
        "norm": {"N"},
        "reference": {"R", "D"},
        "reject": set(),
        "dims-prefix": {"D"},
        "dims-ignored": {"D", "S7/dimensions"},
        "dims-rejected": set(),
        "json-rounding": {"E"},
        "width": {f"S7/{name}" for name in ("served", "alone", "shuffled", "permuted", "repeat", "prefix")}
        | {f"S7/{name}" for name in ("duplicate-first", "duplicate-second", "concurrent-8", "concurrent-32")}
        | {"S7/e-float", "S7/e-base64", "S7/e-float-again"},
    }[fault]
    assert set(fired) == expected, fired
    # Under the width fault every E row fails S7 first, so E has nothing usable to compare
    assert bool(oracles["E"].checked) == (fault != "width")
    assert len(oracles["D"].checked) == (0 if fault == "dims-rejected" else 40)
    if fault == "width":
        assert oracles["R"].detail == {"not_applicable": "served width 9, reference width 8"}
    if fault == "dims-rejected":
        assert oracles["D"].detail == {"not_applicable": "the engine rejected the field"}
    if fault == "reject":
        # Only the rejected input is lost: every other input is still measured in every pass
        for name, result in results.items():
            rejected = [items[i].id for i in np.flatnonzero(~result.accepted & (result.status != NOT_SENT))]
            # The prefix, D and E passes send other families only, so the rejected edge input is never in them
            sends_edge = name not in ("prefix", "dimensions", "e-float", "e-base64", "e-float-again")
            assert rejected == (["edge-zero"] if sends_edge else []), (name, rejected)


def test_mutation_finds_a_fault_no_fixed_input_reaches(tiny_model_dir: Path, tmp_path: Path) -> None:
    items = probes()
    tokenizer = AutoTokenizer.from_pretrained(str(tiny_model_dir))
    natural = [p.text for p in items if p.family == "natural"]

    def reference(texts):
        rows = np.stack([base(t) for t in texts])
        return rows, rows

    with serve("tab") as url:
        send = sender(Target("tei", url, "tei", "fake"))
        first = run_all(send, items, tmp_path / "main")
        oracles = evaluate(
            first, items, np.stack([base(p.text) for p in items]), np.stack([base(p.text) for p in items]), WIDTH
        )
        assert findings(oracles) == {}
        history = run_rounds(send, items, oracles, reference, WIDTH, tokenizer, natural, tmp_path / "rounds", rounds=1)
    found = history[0]["failing"]
    saved = json.loads((tmp_path / "rounds" / "round-1" / "mutants.json").read_text(encoding="utf-8"))
    mutants = {p["id"]: p["text"] for p in saved}
    assert found and all("\t" in mutants[pid] for pid in found)
    # Every tab mutant was caught, not only some
    assert sorted(found) == sorted(pid for pid, text in mutants.items() if "\t" in text)


def test_load_is_sampled_on_the_main_set_and_skipped_for_mutants(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(passes, "UNDER_LOAD", 10)
    with serve("clean") as url:
        send = sender(Target("tei", url, "tei", "fake"))
        main = run_all(send, probes(), tmp_path / "main")
        mutants = run_all(send, probes(), tmp_path / "mutants", load=False)
    assert int(main["concurrent-32"].accepted.sum()) == 10
    assert not any(name.startswith("concurrent") for name in mutants)
    ref = np.stack([base(p.text) for p in probes()])
    # Inputs that were not sent under load are left out of the check, not counted as failures
    assert len(evaluate(main, probes(), ref, ref, WIDTH)["S4-32"].checked) == 10
    assert "S4-32" not in evaluate(mutants, probes(), ref, ref, WIDTH)


def test_mutants_are_deterministic_and_named_by_parent(tiny_model_dir: Path) -> None:
    items = probes()
    tokenizer = AutoTokenizer.from_pretrained(str(tiny_model_dir))
    natural = [p.text for p in items]
    one = next_round(items[:3], 1, 0, tokenizer, natural)
    two = next_round(items[:3], 1, 0, tokenizer, natural)
    assert [(p.id, p.text) for p in one] == [(p.id, p.text) for p in two]
    assert {p.meta["operator"] for p in one} <= set(OPERATORS)
    assert all(p.id.split("~")[0] == p.meta["parent"] for p in one)
    assert len({p.text for p in one}) == len(one)


def test_a_failing_load_worker_fails_the_pass_instead_of_hanging() -> None:
    from embedparity.hunt.attack.client import Reply
    from embedparity.hunt.attack.passes import concurrent

    main = threading.current_thread()

    def send(texts):
        if threading.current_thread() is not main:
            raise RuntimeError("background request failed")
        return Reply(200, np.ones((1, WIDTH)), None, None, 0.0)

    outcome: list[BaseException] = []

    def target() -> None:
        try:
            concurrent("c", send, probes(), [0, 1, 2], 2, 0)
        except BaseException as error:
            outcome.append(error)

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(timeout=30)
    assert not worker.is_alive()
    # The main request fails too here, so either error may end the pass; it must end it, not hang
    assert outcome and isinstance(outcome[0], RuntimeError | threading.BrokenBarrierError)


def test_a_failing_load_worker_surfaces_its_error() -> None:
    from embedparity.hunt.attack.client import Reply
    from embedparity.hunt.attack.passes import concurrent

    main = threading.current_thread()

    def send(texts):
        if threading.current_thread() is not main:
            raise ValueError("background request failed")
        return Reply(200, np.ones((1, WIDTH)), None, None, 0.0)

    with pytest.raises(RuntimeError, match="a load worker failed") as caught:
        concurrent("c", send, probes(), [0, 1, 2], 2, 0)
    assert isinstance(caught.value.__cause__, ValueError | RuntimeError)

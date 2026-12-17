from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from embedparity.hunt.attack import client
from embedparity.hunt.attack.applied import effect, flatten, match, reported_check
from embedparity.hunt.attack.client import ROUTES, Route, embed_route
from embedparity.hunt.attack.flags import Config, parse_help
from embedparity.hunt.attack.passes import alone, plan
from embedparity.hunt.attack.paths import (
    PathSpec,
    compare_paths,
    copy_without_exports,
    discover,
    route_sender,
    run_path,
)
from embedparity.hunt.attack.traces import judge, mutate, search, seed_traces
from tests.hunt.test_flags import LLAMA
from tests.hunt.test_planted import base, nudge, probes, serve


def canned(monkeypatch: pytest.MonkeyPatch, replies: list[tuple[int, object]]) -> list[dict]:
    sent: list[dict] = []

    def fake_http(method, url, body, timeout=None):
        sent.append({"url": url, "body": body})
        status, payload = replies.pop(0)
        return status, json.dumps(payload)

    monkeypatch.setattr(client, "_http", fake_http)
    return sent


def test_each_route_reads_its_own_reply_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    row = [0.6, 0.8]
    cases = [
        (Route("tei", "/embed"), [row, row]),
        (Route("tei", "/v1/embeddings"), {"data": [{"index": 1, "embedding": row}, {"index": 0, "embedding": row}]}),
        (Route("llamacpp", "/embeddings"), [{"index": 0, "embedding": [row]}, {"index": 1, "embedding": [row]}]),
        (Route("ollama", "/api/embed"), {"embeddings": [row, row], "prompt_eval_count": 7}),
    ]
    for route, payload in cases:
        canned(monkeypatch, [(200, payload)])
        reply = embed_route("http://x", route, "m", ["a", "b"])
        assert reply.status == 200 and reply.vectors.tolist() == [row, row], route


def test_a_nested_native_reply_with_token_rows_is_malformed(monkeypatch: pytest.MonkeyPatch) -> None:
    canned(monkeypatch, [(200, [{"index": 0, "embedding": [[1.0, 0.0], [0.0, 1.0]]}])])
    assert embed_route("http://x", Route("llamacpp", "/embeddings"), "m", ["a"]).status == -1


def test_a_route_without_batches_is_sent_one_by_one_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = canned(monkeypatch, [(200, {"embedding": [1.0, 0.0]}), (200, {"embedding": [0.0, 1.0]})])
    reply = embed_route("http://x", Route("ollama", "/api/embeddings", batch=False), "m", ["a", "b"])
    assert [s["body"]["prompt"] for s in sent] == ["a", "b"]
    assert reply.vectors.tolist() == [[1.0, 0.0], [0.0, 1.0]]


def test_discover_builds_routes_switches_and_files_by_rule() -> None:
    flags, _ = parse_help("llamacpp", LLAMA)
    specs = discover("llamacpp", flags, ["onnx/model.onnx", "config.json"])
    keys = [s.key for s in specs]
    assert keys[0] == "default:default"
    assert "route:/embeddings" in keys and "route:/embedding" in keys
    assert "switch:--cache-prompt=off" in keys
    # Only TEI's serve takes a local model folder, so llama.cpp gets no files path
    assert not any(s.axis == "files" for s in specs)
    tei = discover("tei", [], ["onnx/model.onnx"])
    assert [s.key for s in tei if s.axis == "files"] == ["files:without onnx"]


def test_paths_skip_settings_no_embedding_model_has_and_dtypes_under_two_names() -> None:
    help_text = """
  --dtype {auto,half,float16,bfloat16,float,float32}
                        Data type for the model weights. (default: auto)
  --mamba-ssm-dtype {float32,bfloat16}
                        Data type of the Mamba state cache.
  --disable-radix-cache
                        Disable RadixAttention for prefix caching.
  --enable-mamba-cache-stochastic-rounding
                        Stochastic rounding of the cache.
  --enable-kv-cache-sharding
                        Shard the cache over GPUs.
"""
    flags, _ = parse_help("sglang", help_text)
    assert [s.key for s in discover("sglang", flags, [])] == [
        "default:default",
        "route:/encode",
        "precision:--dtype=float16",
        "precision:--dtype=bfloat16",
        "precision:--dtype=float32",
        "switch:--disable-radix-cache=on",
    ]


def test_the_model_copy_follows_links_and_leaves_exports_out(tmp_path: Path) -> None:
    blobs, snapshot = tmp_path / "blobs", tmp_path / "snapshot"
    (snapshot / "onnx").mkdir(parents=True)
    blobs.mkdir()
    (blobs / "weights").write_bytes(b"w")
    (snapshot / "model.safetensors").symlink_to(blobs / "weights")
    (snapshot / "onnx" / "model.onnx").write_bytes(b"o")
    copy = copy_without_exports(snapshot, tmp_path / "copy")
    assert not (copy / "model.safetensors").is_symlink() and (copy / "model.safetensors").read_bytes() == b"w"
    assert not (copy / "onnx").exists()


def test_reported_settings_are_matched_by_name_and_compared() -> None:
    info = {
        "info": {"model_dtype": "float32", "model_type": {"embedding": {"pooling": "mean"}}, "auto_truncate": True}
    }
    assert match("--pooling", list(flatten(info))) == "info.model_type.embedding.pooling"
    assert match("--dtype", list(flatten(info))) == "info.model_dtype"
    assert reported_check(Config("tei", ("--pooling", "mean"), {}, "--pooling", "mean"), info).failing == ()
    assert reported_check(Config("tei", ("--pooling", "cls"), {}, "--pooling", "cls"), info).failing == ("--pooling",)
    assert reported_check(Config("tei", ("--x",), {}, "--auto-truncate", "on"), info).failing == ()
    unreported = reported_check(Config("tei", ("--y", "1"), {}, "--y", "1"), info)
    assert unreported.failing == () and unreported.detail == {"not_reported": "--y"}


def test_effect_fails_a_setting_that_changes_nothing() -> None:
    rows = np.stack([base(f"text {i}") for i in range(10)])
    moved = np.stack([nudge(r, "x") for r in rows])
    ids = [str(i) for i in range(10)]
    assert effect("pooling", "--pooling", rows, rows.copy(), ids).failing == ("--pooling",)
    assert effect("pooling", "--pooling", rows, moved, ids).failing == ()
    assert effect("normalisation", "normalize", rows, 2 * rows, ids).failing == ()
    assert effect("dtype", "--dtype", rows, rows.copy(), ids, rows.copy()).failing == ("--dtype",)
    for kind in ("pooling", "dtype"):
        wider = effect(kind, "--x", rows, np.hstack([rows, rows]), ids, rows.copy())
        assert wider.failing == () and wider.detail["moved"] == len(ids)
    unstable = effect("dtype", "--dtype", rows, rows.copy(), ids, moved)
    assert unstable.detail == {"not_applicable": "the default is not bit-stable"}


@pytest.mark.parametrize("fault", ["clean", "route"])
def test_a_route_that_disagrees_is_a_path_finding(fault: str, tmp_path: Path) -> None:
    items = probes()
    ref = np.stack([base(p.text) for p in items])
    specs = [PathSpec("default", "default", Config("tei"), ROUTES["tei"][0])]
    specs.append(PathSpec("route", "/v1/embeddings", Config("tei"), ROUTES["tei"][1]))
    results = {}
    with serve(fault) as url:
        for spec in specs:
            send = route_sender(url, spec.route, "fake", {})
            results[spec.key] = run_path(send, items, tmp_path / spec.name.strip("/"), 0, spec.axis == "default")
    found = {k for k, v in compare_paths(results, specs, items, ref, ref).items() if v.failing}
    route = {"R/route:/v1/embeddings", "P/route:/v1/embeddings/served", "P/route:/v1/embeddings/alone"}
    assert found == (route if fault == "route" else set())


def test_a_switch_that_changes_vectors_is_a_path_finding(tmp_path: Path) -> None:
    items = probes()
    ref = np.stack([base(p.text) for p in items])
    default = PathSpec("default", "default", Config("tei"), ROUTES["tei"][0])
    switch = PathSpec("switch", "--x=on", Config("tei", ("--x",), {}, "--x", "on"), ROUTES["tei"][0])
    results = {}
    # The switched server is planted to change some vectors, as a broken cache switch would
    for spec, fault in ((default, "clean"), (switch, "reference")):
        with serve(fault) as url:
            send = route_sender(url, spec.route, "fake", {})
            results[spec.key] = run_path(send, items, tmp_path / spec.axis, 0, spec.axis == "default")
    found = {k for k, v in compare_paths(results, [default, switch], items, ref, ref).items() if v.failing}
    assert found == {"R/switch:--x=on", "P/switch:--x=on/served", "P/switch:--x=on/alone"}


def test_traces_are_deterministic_and_mutants_stay_in_bounds() -> None:
    items = probes()
    one, two = seed_traces(items, 5, 0), seed_traces(items, 5, 0)
    assert one == two
    rng = np.random.default_rng(0)
    for index in range(30):
        child = mutate(one[index % 5], one[(index + 1) % 5], rng, items, f"m{index}")
        assert 2 <= len(child.events) <= 40
        assert all(0 <= e.at_ms <= 500 for e in child.events)


def test_judge_fails_a_request_that_differs_from_its_solo_vector() -> None:
    items = probes()
    solo = np.stack([base(p.text) for p in items])
    trace = seed_traces(items, 1, 0)[0]
    sends = [i for i, e in enumerate(trace.events) if e.kind == "send"]
    replies = {i: client.Reply(200, solo[[trace.events[i].probe]], None, None, 0.0) for i in sends}
    assert judge(trace, replies, solo, items).failing == ()
    first = sends[0]
    replies[first] = client.Reply(200, nudge(solo[trace.events[first].probe], "x")[None, :], None, None, 0.0)
    assert len(judge(trace, replies, solo, items).failing) == 1


@pytest.mark.parametrize("fault", ["clean", "cancel"])
def test_trace_search_finds_state_left_by_a_cancelled_request(fault: str, tmp_path: Path) -> None:
    items = probes()
    with serve(fault) as url:
        send = route_sender(url, ROUTES["tei"][0], "fake", {})
        solo = alone("alone", send, items, plan(items, 0)["alone"])
        result = search(url, ROUTES["tei"][0], "fake", items, solo.vectors, tmp_path, {}, seeds=12, rounds=0)
    assert result["traces"] == 12
    assert (result["confirmed"] > 0) == (fault == "cancel"), result


def test_single_requests_of_different_widths_are_malformed_not_a_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    canned(monkeypatch, [(200, {"embedding": [1.0, 0.0]}), (200, {"embedding": []})])
    reply = embed_route("http://x", Route("ollama", "/api/embeddings", batch=False), "m", ["a", "b"])
    assert reply.status == -1 and "widths [0, 2]" in reply.body

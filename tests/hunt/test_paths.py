from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
import torch

from embedparity.core.gate import TAU
from embedparity.hunt import base as hunt_base
from embedparity.hunt.attack import client
from embedparity.hunt.attack.applied import effect, flatten, match, reported_check
from embedparity.hunt.attack.client import ROUTES, Route, embed_route
from embedparity.hunt.attack.flags import Config, Flag, parse_help
from embedparity.hunt.attack.inputs import Probe
from embedparity.hunt.attack.passes import PassResult, alone, plan
from embedparity.hunt.attack.paths import (
    PathSpec,
    compare_paths,
    copy_without_exports,
    discover,
    route_sender,
    run_path,
)
from embedparity.hunt.attack.traces import judge, mutate, search, seed_traces
from embedparity.hunt.commands.attack import default_tau
from embedparity.hunt.judge.evaluate import evaluate
from tests.hunt.test_fake_server import base, nudge, probes, serve
from tests.hunt.test_flags import LLAMA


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
    advice = {"a": {"safe_disable_radix_cache": False}, "b": {"disable_radix_cache": True}}
    assert match("--disable-radix-cache", list(flatten(advice))) == "b.disable_radix_cache"
    types = {"config": {"dtype": "torch.bfloat16"}}
    assert reported_check(Config("vllm", (), {}, "--dtype", "bfloat16"), types).failing == ()
    assert reported_check(Config("vllm", (), {}, "--dtype", "float16"), types).failing == ("--dtype",)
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
    # The switched fake server changes some vectors, as a broken cache switch would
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


def rounded(rows: np.ndarray, loss: float) -> np.ndarray:
    noise = np.random.default_rng(0).standard_normal(rows.shape)
    noise -= (noise * rows).sum(axis=1, keepdims=True) * rows
    return rows + np.sqrt(2 * loss) * noise / np.linalg.norm(noise, axis=1, keepdims=True)


def judged(served: np.ndarray, ref: np.ndarray, axis: str) -> dict:
    items = [Probe(str(i), "natural", str(i)) for i in range(len(ref))]
    spec = PathSpec(axis, "--dtype=bfloat16", Config("sglang", ("--dtype", "bfloat16")), ROUTES["sglang"][0])
    result = PassResult("served", served, np.full(len(ref), 200), np.full(len(ref), -1), 0.0)
    return compare_paths({spec.key: {"served": result}}, [spec], items, ref, ref)


def test_a_16_bit_path_is_not_charged_for_rounding_but_is_for_a_fault() -> None:
    ref = np.random.default_rng(1).standard_normal((200, 64))
    ref /= np.linalg.norm(ref, axis=1, keepdims=True)
    served = rounded(ref, 9e-5)
    served[7], served[8] = rounded(ref[7:8], 5e-3)[0], rounded(ref[8:9], 2e-4)[0]
    name = "precision:--dtype=bfloat16"
    result = judged(served, ref, "precision")[f"R/{name}"]
    assert result.failing == ("7",) and 0.999 < result.detail["tau"] < 0.9995
    # The same rows on a path at the reference's precision are held to tau itself
    strict = judged(served, ref, "switch")["R/switch:--dtype=bfloat16"]
    assert set(strict.failing) == {"7", "8"} and strict.detail["tau"] == TAU
    # A path that is wrong everywhere cannot call its own error rounding
    assert len(judged(rounded(ref, 5e-2), ref, "precision")[f"R/{name}"].failing) == 200
    # Cosine hides a wrong length; the norm check does not
    stretched = ref * np.random.default_rng(2).uniform(0.997, 1.003, (200, 1))
    assert len(judged(stretched, ref, "precision")[f"N/{name}"].failing) > 150


def test_the_default_is_served_at_the_engines_own_type_and_every_other_type_is_a_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    flag = Flag("sglang", "--dtype", "choice", ("auto", "float16", "bfloat16", "float32"), "auto", "data type")
    keys = [spec.key for spec in discover("sglang", [flag], [])]
    assert [k for k in keys if k.startswith("precision")] == [
        "precision:--dtype=float16",
        "precision:--dtype=bfloat16",
        "precision:--dtype=float32",
    ]
    sent = []

    @contextmanager
    def serve_(engine, pins, key, name, revision, snapshot, out, port, extra, env, model_dir=None):
        sent.append(extra)
        yield None

    monkeypatch.setattr(hunt_base, "serve", serve_)
    monkeypatch.setattr(hunt_base, "fetch_snapshot", lambda name, revision: tmp_path)
    pins = {"where": {"box": {"sglang": {}}}}
    entry = {"key": "m", "name": "org/m", "revision": "r"}
    for config in (Config("sglang"), Config("sglang", ("--dtype", "bfloat16"))):
        with hunt_base.served_engine(pins, entry, "sglang", "box", tmp_path, config):
            pass
    assert "--dtype" not in sent[0] and sent[1][-2:] == ("--dtype", "bfloat16")


def served_at(vectors: np.ndarray, accepted: np.ndarray | None = None) -> PassResult:
    ok = np.ones(len(vectors), dtype=bool) if accepted is None else accepted
    return PassResult("served", vectors, np.where(ok, 200, 0), np.full(len(vectors), -1), 0.0)


def test_the_pair_tolerance_is_measured_from_how_far_the_engines_own_type_rounds() -> None:
    ref = np.random.default_rng(0).standard_normal((300, 384))
    assert default_tau(served_at(ref.astype(np.float32).astype(np.float64)), ref) == TAU
    # Rounding the output alone loses far less than tau's margin, so it keeps tau
    for dtype in ("float16", "bfloat16"):
        rounded = torch.from_numpy(ref).to(getattr(torch, dtype)).double().numpy()
        assert default_tau(served_at(rounded), ref) == TAU, dtype
    # Rounding through the whole computation loses more; a median loss m gives 1 - 10 m, at most 0.01 below 1
    noise = np.random.default_rng(1).standard_normal(ref.shape)
    for loss, expected in ((3e-4, 0.997), (5e-3, 0.99)):
        drift = noise - (noise * ref).sum(axis=1, keepdims=True) * ref / (ref * ref).sum(axis=1, keepdims=True)
        drift /= np.linalg.norm(drift, axis=1, keepdims=True)
        angle = np.arccos(1 - loss)
        served = np.cos(angle) * ref / np.linalg.norm(ref, axis=1, keepdims=True) + np.sin(angle) * drift
        assert default_tau(served_at(served), ref) == pytest.approx(expected, abs=1e-9), loss
    assert default_tau(served_at(np.zeros((300, 16))), ref) == TAU
    rejected = np.zeros(300, dtype=bool)
    assert default_tau(served_at(ref, rejected), ref) == TAU


def test_every_check_of_a_pair_reads_its_tolerance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert hunt_base.pair_tau("m", "sglang", "box") == TAU
    run = tmp_path / hunt_base.ROOT / "runs" / "box" / "m" / "sglang" / "default" / "run.json"
    run.parent.mkdir(parents=True)
    run.write_text(json.dumps({"status": "ok"}), encoding="utf-8")
    assert hunt_base.pair_tau("m", "sglang", "box") == TAU
    run.write_text(json.dumps({"status": "ok", "tau": 0.998}), encoding="utf-8")
    assert hunt_base.pair_tau("m", "sglang", "box") == 0.998
    items = [Probe(f"p{i}", "natural", f"t{i}", {}) for i in range(3)]
    ref = np.eye(3, 4)
    near = ref.copy()
    near[0] = [np.sqrt(0.9985), np.sqrt(0.0015), 0, 0]
    results = {name: served_at(near) for name in ("served", "alone", "shuffled")}
    strict = evaluate(results, items, ref, ref, 4)
    loose = evaluate(results, items, ref, ref, 4, tau=0.998)
    assert strict["R"].failing == ("p0",) and loose["R"].failing == ()
    assert loose["R"].detail["tau"] == 0.998 and loose["S1"].detail["tau"] == 0.998


def test_two_lanes_copying_one_model_at_once_both_get_the_whole_copy(tmp_path: Path) -> None:
    source = tmp_path / "snapshot"
    source.mkdir()
    for index in range(200):
        (source / f"part-{index}.bin").write_bytes(bytes(range(256)) * 64)
    dest, got = tmp_path / "copy", []

    def copy() -> None:
        # What each caller finds the moment it returns
        made = copy_without_exports(source, dest)
        got.append((made, len(list(made.iterdir()))))

    threads = [threading.Thread(target=copy) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert got == [(dest, 200)] * 4 and sorted(p.name for p in tmp_path.iterdir()) == ["copy", "snapshot"]
    assert sorted(p.name for p in dest.iterdir()) == sorted(p.name for p in source.iterdir())

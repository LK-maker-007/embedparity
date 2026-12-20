from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import pytest

from embedparity.core import engines

PINS = {
    "engines": {
        "tei": {"images": {"serve": "tei@sha256:1"}},
        "vllm": {"images": {"serve": "vllm@sha256:2"}},
        "sglang": {"images": {"serve": "sglang@sha256:3"}},
        "ollama": {
            "images": {"serve": "ollama@sha256:4"},
            "library": {"m": {"name": "lib", "model_layer": "sha256:" + "a" * 64}},
        },
        "llamacpp": {"images": {"serve": "llama@sha256:5", "convert": "full@sha256:6"}},
    }
}


@pytest.fixture
def recorded(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[tuple[str, list[str], list[str]]]:
    calls: list[tuple[str, list[str], list[str]]] = []

    @contextmanager
    def fake_container(engine, image, args, port, log_path, *, docker_args=()):
        calls.append((engine, list(args), list(docker_args)))
        yield "http://127.0.0.1:1", "name"

    def fake_json(url: str, *args):
        if url.endswith("/v1/models"):
            return {"data": [{"meta": {"n_ctx_train": 512}}]}
        if url.endswith("/props"):
            return {"default_generation_settings": {"n_ctx": 512}}
        return {}

    monkeypatch.setattr(engines, "DATA", tmp_path / "engines")
    monkeypatch.setattr(engines, "container", fake_container)
    monkeypatch.setattr(engines, "_get_json", fake_json)
    monkeypatch.setattr(engines, "_docker", lambda *args: "")
    monkeypatch.setattr(engines, "_pull_ollama", lambda url, name: {"status": "success"})
    monkeypatch.setattr(engines, "_sha256", lambda path: "a" * 64)
    blob = tmp_path / "engines" / "ollama" / "models" / "blobs" / ("sha256-" + "a" * 64)
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"")
    (tmp_path / "engines" / "llamacpp").mkdir(parents=True)
    return calls


def serve_once(engine: str, tmp_path: Path, **kwargs) -> None:
    snapshot = tmp_path / "hub" / "models--org--m" / "snapshots" / "rev"
    with engines.serve(engine, PINS, "m", "org/m", "rev", snapshot, tmp_path / "out", 1, **kwargs):
        pass


@pytest.mark.parametrize("engine", engines.ENGINES)
def test_the_default_setting_is_the_phase3_command(engine: str, recorded, tmp_path: Path) -> None:
    serve_once(engine, tmp_path)
    data = tmp_path / "engines"
    hf = f"{(data / 'hf').as_posix()}:/root/.cache/huggingface"
    expected = {
        "tei": [("tei", ["--model-id", "org/m", "--revision", "rev"], ["-v", f"{data / 'tei'}:/data"])],
        "vllm": [("vllm", ["org/m", "--revision", "rev"], ["--ipc=host", "-v", hf])],
        "sglang": [
            (
                "sglang",
                ["python3", "-m", "sglang.launch_server", "--model-path", "org/m", "--revision", "rev"]
                + ["--is-embedding", "--allow-auto-truncate", "--host", "0.0.0.0", "--port", "30000"],
                ["--ipc=host", "--shm-size", "32g", "-v", hf],
            )
        ],
        "ollama": [("ollama", [], ["-v", f"{data / 'ollama'}:/root/.ollama"])],
        "llamacpp": [
            ("llamacpp", ["-m", "/models/m.gguf", "--embedding", "--host", "0.0.0.0", "--port", "8080"], None),
            (
                "llamacpp",
                ["-m", "/models/m.gguf", "--embedding", "--host", "0.0.0.0", "--port", "8080"]
                + ["-ub", "512", "-b", "512"],
                None,
            ),
        ],
    }[engine]
    mounts = ["-v", f"{data / 'llamacpp'}:/models:ro"]
    assert [(e, a, mounts if d is None else d) for e, a, d in expected] == recorded


@pytest.mark.parametrize("engine", engines.ENGINES)
def test_a_setting_appends_its_flags_and_environment(engine: str, recorded, tmp_path: Path) -> None:
    serve_once(engine, tmp_path, extra_args=("--flag", "4"), env={"NAME": "on"})
    _, args, docker_args = recorded[-1]
    assert args[-2:] == ["--flag", "4"]
    assert docker_args[-2:] == ["-e", "NAME=on"]


def test_a_local_model_copy_replaces_the_hub_id_for_tei(recorded, tmp_path: Path) -> None:
    serve_once("tei", tmp_path, model_dir=tmp_path / "copy")
    _, args, docker_args = recorded[-1]
    assert args == ["--model-id", "/model"]
    assert docker_args == ["-v", f"{tmp_path / 'engines' / 'tei'}:/data", "-v", f"{tmp_path / 'copy'}:/model:ro"]


def test_a_given_gguf_is_served_without_conversion(recorded, tmp_path: Path) -> None:
    blob = tmp_path / "blobs" / ("sha256-" + "a" * 64)
    serve_once("llamacpp", tmp_path, gguf=blob)
    base = ["-m", f"/models/{blob.name}", "--embedding", "--host", "0.0.0.0", "--port", "8080"]
    mounts = ["-v", f"{blob.parent}:/models:ro"]
    assert recorded == [("llamacpp", base, mounts), ("llamacpp", [*base, "-ub", "512", "-b", "512"], mounts)]


@pytest.mark.parametrize("engine", ["vllm", "sglang", "ollama", "llamacpp"])
def test_a_local_model_copy_is_refused_where_it_is_not_built(engine: str, recorded, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="model_dir"):
        serve_once(engine, tmp_path, model_dir=tmp_path / "copy")


def test_each_lane_keeps_the_files_an_engine_writes_per_model_apart(recorded, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("EMBEDPARITY_LANE", "cpu")
    serve_once("tei", tmp_path)
    serve_once("llamacpp", tmp_path)
    data = tmp_path / "engines"
    assert recorded[0][2] == ["-v", f"{data / 'tei' / 'cpu'}:/data"]
    assert recorded[-1][2] == ["-v", f"{data / 'llamacpp' / 'cpu'}:/models:ro"]

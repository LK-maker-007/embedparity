from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from embedparity.core.gate import TAU
from embedparity.hunt.attack.flags import Config
from embedparity.hunt.judge.oracles import OracleResult, row_cosines

NORM_MOVE = 1e-4
# DESIGN-HUNT 14.2, read at each pin: the request fields that turn normalisation off (TEI types.rs:442-444,
# llama.cpp server-context.cpp:6877-6881) and the request option that limits Ollama's context
NORMALIZE_OFF: dict[str, dict[str, Any]] = {"tei": {"normalize": False}, "llamacpp": {"embd_normalize": -1}}
CONTEXT_OPTION = {"ollama": "num_ctx"}
_TRUE, _FALSE = {"on", "true", "1", "yes"}, {"off", "false", "0", "no"}


def flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, inner in value.items():
            out.update(flatten(inner, f"{prefix}{key}."))
        return out
    if isinstance(value, list) and value and all(isinstance(item, Mapping) for item in value):
        # vLLM lists its served models; the first is the one this server was started with
        return flatten(value[0], prefix)
    return {prefix.rstrip("."): value}


def match(name: str, keys: Sequence[str]) -> str | None:
    want = name.lstrip("-").replace("-", "_").lower()
    last = {key: key.split(".")[-1].lower() for key in keys}
    # SGLang also reports safe_disable_radix_cache, its advice, beside the setting itself, so the exact name wins
    exact = next((key for key in keys if last[key] == want), None)
    return exact or next((key for key in keys if last[key].endswith("_" + want)), None)


def _same(requested: str, reported: Any) -> bool:
    # vLLM reports a type as torch names it
    text = str(reported).lower().removeprefix("torch.")
    asked = requested.lower()
    if asked in _TRUE | _FALSE and text in _TRUE | _FALSE:
        return (asked in _TRUE) == (text in _TRUE)
    try:
        return float(asked) == float(text)
    except ValueError:
        return asked == text


def reported_value(config: Config, reported: Mapping[str, Any]) -> tuple[str | None, Any]:
    flat = flatten(reported)
    key = match(config.changed, list(flat)) if config.changed else None
    return key, (flat[key] if key is not None else None)


def reported_check(config: Config, reported: Mapping[str, Any]) -> OracleResult:
    if config.changed is None or config.value is None:
        return OracleResult("A-reported", (), np.zeros(0), {"not_applicable": "the default setting"})
    key, value = reported_value(config, reported)
    if key is None:
        # A setting the engine does not report is recorded, never failed
        return OracleResult("A-reported", (), np.zeros(0), {"not_reported": config.changed})
    same = _same(config.value, value)
    detail = {"key": key, "requested": config.value, "reported": value}
    failing = () if same else (config.changed,)
    return OracleResult("A-reported", failing, np.asarray([0.0 if same else 1.0]), detail, (config.changed,))


def effect(
    kind: str,
    setting: str,
    default: np.ndarray,
    changed: np.ndarray,
    ids: Sequence[str],
    default_repeat: np.ndarray | None = None,
) -> OracleResult:
    if default.shape[1] != changed.shape[1]:
        # Vectors of another width have changed, whatever the setting was meant to do
        moved = np.ones(len(ids), dtype=bool)
    elif kind in ("pooling", "context"):
        moved = row_cosines(default, changed) < TAU
    elif kind == "normalisation":
        before, after = np.linalg.norm(default, axis=1), np.linalg.norm(changed, axis=1)
        moved = np.abs(after - before) > NORM_MOVE * before
    elif kind == "dtype":
        if default_repeat is None or not (default.view(np.uint64) == default_repeat.view(np.uint64)).all():
            return OracleResult("A-effect", (), np.zeros(0), {"not_applicable": "the default is not bit-stable"})
        moved = ~(default.view(np.uint64) == changed.view(np.uint64)).all(axis=1)
    else:
        raise ValueError(f"Unknown setting class {kind!r}")
    share = float(np.mean(moved)) if len(ids) else 0.0
    # The setting took no effect when fewer than half of the rows it must change moved (DESIGN-HUNT 14.9)
    failing = (setting,) if len(ids) and share < 0.5 else ()
    detail = {"kind": kind, "rows": len(ids), "moved": int(np.count_nonzero(moved)), "share": share}
    return OracleResult("A-effect", failing, moved.astype(np.float64), detail, tuple(ids))

from __future__ import annotations

import copy
import inspect
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sentence_transformers.sentence_transformer.modules import Dense, Normalize, Pooling
from transformers import AutoTokenizer

from embedparity.core.gate import TAU
from embedparity.core.reference import load_reference_model
from embedparity.hunt.judge.oracles import row_cosines

POOLINGS = ("cls", "mean", "lasttoken")
SWAP = {"gelu": "gelu_pytorch_tanh", "gelu_pytorch_tanh": "gelu", "gelu_new": "gelu"}
NORM_TOL = 1e-4
OWN_POSITIONS = "the model's own"
LENGTH_TYPES = ("float32", "float16", "bfloat16")
Settings = dict[str, Any]


def _frame(content: Sequence[int], full: Sequence[int]) -> tuple[list[int], list[int]]:
    for start in range(len(full) - len(content) + 1):
        if list(full[start : start + len(content)]) == list(content):
            return list(full[:start]), list(full[start + len(content) :])
    raise ValueError("The reference ids do not contain the tokenizer's own ids for the same text")


class FixedDirection(ValueError):
    pass


class Twin:
    def __init__(self, snapshot: Path, text: str, ids: Sequence[int], device: str = "cpu") -> None:
        self.snapshot, self.device = snapshot, device
        self.tokenizer = AutoTokenizer.from_pretrained(str(snapshot))
        self.prefix, self.suffix = _frame(self.content(text), ids)
        self.base = load_reference_model(snapshot, device=device, text_only=False)
        self.changed: tuple[tuple[str, str | None], Any] | None = None
        self.readable: dict[str, bool] = {}
        pooling = next(module for module in self.base if isinstance(module, Pooling))
        modes = pooling.pooling_mode
        mode = modes if isinstance(modes, str) else "+".join(modes)
        if mode not in POOLINGS:
            raise ValueError(f"{snapshot} pools by {mode!r}; the twin knows {POOLINGS}")
        self.config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
        self.numberings = self._numberings()
        self.own_first = next((f for f in self.numberings.values() if f is not None and self._counts_from(f)), 0)
        self.plain: Settings = {
            "direction": self._direction(self.base),
            "pooling": mode,
            "limit": int(self.base.max_seq_length),
            "tokens": "reference",
            "positions": OWN_POSITIONS,
            "activation": self.config.get("hidden_act"),
            "dense": "kept",
            "normalise": any(isinstance(module, Normalize) for module in self.base),
        }

    def content(self, text: str) -> list[int]:
        return list(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def ids(self, text: str) -> list[int]:
        return [*self.prefix, *self.content(text), *self.suffix]

    def _numberings(self) -> dict[str, int | None]:
        # A model can count past a padding token typed in the text, as RoBERTa's does; an engine may just count
        found: dict[str, int | None] = {OWN_POSITIONS: None}
        pad, room = self.config.get("pad_token_id"), self.config.get("max_position_embeddings") or 0
        if "position_ids" in inspect.signature(self.base[0].auto_model.forward).parameters:
            for first in sorted({0} if pad is None else {0, pad + 1}):
                if first + int(self.base.max_seq_length) <= room:
                    found[f"straight from {first}"] = first
        return found

    def _counts_from(self, first: int) -> bool:
        ids = self.ids("a b c")
        with torch.inference_mode():
            own, straight = (self._token_rows(self.base, ids, f)["token_embeddings"] for f in (None, first))
        return bool((own - straight).abs().max() <= 1e-6)

    def _token_rows(self, model: Any, ids: Sequence[int], first: int | None = None) -> dict[str, torch.Tensor]:
        row = torch.tensor([list(ids)], dtype=torch.long, device=model.device)
        features = {"input_ids": row, "attention_mask": torch.ones_like(row), "modality": "text"}
        if first is not None:
            features["position_ids"] = torch.arange(first, first + row.shape[1], device=model.device)[None]
        return model[0](features)

    def _direction(self, model: Any) -> str:
        ids = self.ids("a b c d e f g h")
        other = [*ids[: len(ids) // 2], ids[0], *ids[len(ids) // 2 + 1 :]]
        with torch.inference_mode():
            first, second = (self._token_rows(model, x)["token_embeddings"][0, 0] for x in (ids, other))
        # Only a model that reads both ways lets a later token change the first token's vector
        return "both ways" if (first - second).abs().max() > 1e-6 else "left to right"

    def _model(self, settings: Settings) -> Any:
        causal = settings["direction"] == "left to right"
        direction = None if settings["direction"] == self.plain["direction"] else causal
        activation = None if settings["activation"] == self.plain["activation"] else settings["activation"]
        if direction is None and activation is None:
            return self.base
        key = (settings["direction"], activation)
        if self.changed is None or self.changed[0] != key:
            # One changed copy at a time, so a large model needs twice its memory and no more
            self.changed = None
            model = load_reference_model(
                self.snapshot, hidden_act=activation, causal=direction, device=self.device, text_only=False
            )
            if self._direction(model) != settings["direction"]:
                raise FixedDirection(f"{self.snapshot}: this model cannot be made to read {settings['direction']}")
            self.changed = (key, model)
        return self.changed[1]

    def _can_read(self, direction: str) -> bool:
        # MPNet and others have no left-to-right form, so no engine can be serving one
        if direction not in self.readable:
            try:
                self._model({**self.plain, "direction": direction})
                self.readable[direction] = True
            except FixedDirection:
                self.readable[direction] = False
        return self.readable[direction]

    def _sequence(self, settings: Settings, full: Sequence[int], raw: Sequence[int] | None) -> list[int]:
        tokens = settings["tokens"]
        if tokens == "tokenizer.json alone" and raw is not None:
            return list(raw)[: settings["limit"]]
        content = list(full[len(self.prefix) : len(full) - len(self.suffix)])
        prefix = {"none": [], "first missing": [], "first twice": self.prefix * 2}.get(tokens, self.prefix)
        suffix = {
            "none": [],
            "last missing": [],
            "last twice": self.suffix * 2,
            "last three times": self.suffix * 3,
        }.get(tokens, self.suffix)
        room = max(settings["limit"] - len(prefix) - len(suffix), 0)
        # An input of no tokens at all still needs one position to pool
        return [*prefix, *content[:room], *suffix] or list(full[:1])

    def encode(
        self,
        settings: Settings,
        full_ids: Sequence[Sequence[int]],
        raw: Sequence[Sequence[int]] | None = None,
        dtype: str | None = None,
    ) -> np.ndarray:
        model = self._model(settings)
        if dtype is not None:
            model = copy.deepcopy(model).to(getattr(torch, dtype))
        after = list(model)[[isinstance(module, Pooling) for module in model].index(True) + 1 :]
        rows = []
        with torch.inference_mode():
            for index, full in enumerate(full_ids):
                ids = self._sequence(settings, full, raw[index] if raw is not None else None)
                features = self._token_rows(model, ids, self.numberings[settings["positions"]])
                states = features["token_embeddings"][0]
                pooled = {"cls": states[0], "lasttoken": states[-1], "mean": states.mean(dim=0)}[settings["pooling"]]
                features["sentence_embedding"] = pooled[None]
                for module in after:
                    skipped = (isinstance(module, Dense) and settings["dense"] == "dropped") or (
                        isinstance(module, Normalize) and not settings["normalise"]
                    )
                    if not skipped:
                        features = module(features)
                row = features["sentence_embedding"][0].to(torch.float32)
                if settings["normalise"] and not self.plain["normalise"]:
                    row = row / row.norm()
                rows.append(row.cpu().numpy())
        return np.stack(rows)

    def encode_texts(self, settings: Settings, texts: Sequence[str]) -> np.ndarray:
        return self.encode(settings, [self.ids(text) for text in texts])

    def single_changes(self, start: Settings, longest: int, raw: bool, norms: bool) -> list[Settings]:
        choices: dict[str, list[Any]] = {
            "direction": [d for d in ("both ways", "left to right") if self._can_read(d)],
            "pooling": list(POOLINGS),
            "positions": list(self.numberings),
            "tokens": ["none"] if self.prefix and self.suffix else [],
            "activation": [SWAP[start["activation"]]] if start["activation"] in SWAP else [],
            "dense": ["dropped"] if any(isinstance(module, Dense) for module in self.base) else [],
            "normalise": [True, False] if norms else [],
        }
        choices["tokens"] += ["first missing", "first twice"] if self.prefix else []
        choices["tokens"] += ["last missing", "last twice", "last three times"] if self.suffix else []
        choices["tokens"] += ["tokenizer.json alone"] if raw else []
        room = self.config.get("max_position_embeddings")
        limits = {room, self.tokenizer.model_max_length, 512}
        first = self.numberings[start["positions"]]
        first = self.own_first if first is None else first
        # RoBERTa numbers from 2 in a table of 514, so its table's size is not a length it can take
        fits = [n for n in limits if n and (room is None or n + first <= room)]
        choices["limit"] = sorted(n for n in fits if n < longest or start["limit"] < longest)
        return [{**start, name: v} for name, options in choices.items() for v in options if v != start[name]]


def _agrees(left: np.ndarray, right: np.ndarray, norms: bool, tau: float = TAU) -> tuple[bool, float]:
    if left.shape != right.shape:
        return False, float("nan")
    cosines = row_cosines(np.asarray(left, np.float64), np.asarray(right, np.float64))
    same = bool((cosines >= tau).all())
    if norms:
        a, b = np.linalg.norm(left, axis=1), np.linalg.norm(right, axis=1)
        same = same and bool((np.abs(a - b) <= NORM_TOL * b).all())
    return same, float(np.nanmin(cosines, initial=1.0))


def find_truth(twin: Twin, ids: Sequence[Sequence[int]], ref: np.ndarray) -> Settings | None:
    # The plain model is the reference's twin, or it is once a single setting the config left out is put right
    if _agrees(twin.encode(twin.plain, ids), ref, False)[0]:
        return twin.plain
    near = twin.single_changes(twin.plain, max(map(len, ids)), False, False)
    matches = [s for s in near if _agrees(twin.encode(s, ids), ref, False)[0]]
    return matches[0] if len(matches) == 1 else None


def explain(
    twin: Twin,
    truth: Settings,
    ids: Sequence[Sequence[int]],
    served: np.ndarray,
    raw: Sequence[Sequence[int]] | None = None,
    norms: bool = False,
    tau: float = TAU,
) -> dict[str, Any]:
    longest = max(map(len, ids))
    tried: list[Settings] = [truth]
    for start in (truth, twin.plain):
        for settings in (start, *twin.single_changes(start, longest, raw is not None, norms)):
            if settings not in tried:
                tried.append(settings)
    expected = twin.encode(truth, ids, raw)
    table: list[dict[str, Any]] = []
    matches: list[tuple[dict[str, Any], np.ndarray]] = []
    for settings in tried:
        vectors = twin.encode(settings, ids, raw)
        change = {name: [truth[name], settings[name]] for name in truth if settings[name] != truth[name]}
        agrees, lowest = _agrees(vectors, served, norms, tau)
        # A change that leaves the reference as it was explains nothing
        visible = not _agrees(vectors, expected, norms, tau)[0]
        table.append({"change": change, "agrees": agrees, "lowest_cosine": lowest, "visible": visible})
        if agrees and visible:
            matches.append((change, vectors))
    smallest = min((len(change) for change, _ in matches), default=0)
    nearest = [(change, vectors) for change, vectors in matches if len(change) == smallest]
    # Two changes that give the model the same tokens are one cause under two names
    named = bool(nearest) and all(np.allclose(nearest[0][1], other, atol=1e-6) for _, other in nearest)
    return {
        "status": "explained" if named else "unexplained",
        "cause": nearest[0][0] if named else None,
        "candidates": [change for change, _ in matches],
        "inputs": len(ids),
        "tried": table,
    }


def explain_lengths(twin: Twin, truth: Settings, ids: Sequence[Sequence[int]], served: np.ndarray) -> dict[str, Any]:
    # Lengths off by rounding differ in the last digits, so no row can match; how far they spread tells the type
    def spread(rows: torch.Tensor) -> float:
        return float(((rows.double().norm(dim=-1) - 1) ** 2).mean().sqrt())

    raw = torch.from_numpy(twin.encode({**truth, "normalise": False}, ids))
    seen = spread(torch.from_numpy(np.asarray(served)))
    spreads = {t: spread(torch.nn.functional.normalize(raw.to(getattr(torch, t)), dim=-1)) for t in LENGTH_TYPES}
    near = [t for t, value in spreads.items() if abs(value - seen) <= seen / 3]
    named = len(near) == 1 and near[0] != "float32"
    return {
        "status": "explained" if named else "unexplained",
        "cause": {"normalised in": ["float32", near[0]]} if named else None,
        "inputs": len(ids),
        "spread": {"served": seen, **spreads},
    }

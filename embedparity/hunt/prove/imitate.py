from __future__ import annotations

import copy
import inspect
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sentence_transformers.sentence_transformer.modules import Normalize, Pooling
from transformers import AutoConfig, AutoModel, AutoTokenizer

from embedparity.core.gate import TAU
from embedparity.core.reference import load_reference_model
from embedparity.hunt.judge.oracles import row_cosines

NORM_TOL = 1e-4
OWN = "the model's own"
VALUES_PER_FIELD = 8
PAIRED = 10
LENGTH_FILES = ("config.json", "tokenizer_config.json", "sentence_bert_config.json")
# Every floating type torch has of two bytes or more; nothing here is chosen by name
TYPES = sorted(
    {
        str(value).removeprefix("torch.")
        for value in vars(torch).values()
        if isinstance(value, torch.dtype) and value.is_floating_point and value.itemsize >= 2
    }
)
Settings = dict[str, Any]


def _frame(content: Sequence[int], full: Sequence[int]) -> tuple[list[int], list[int]]:
    for start in range(len(full) - len(content) + 1):
        if list(full[start : start + len(content)]) == list(content):
            return list(full[:start]), list(full[start + len(content) :])
    raise ValueError("The reference ids do not contain the tokenizer's own ids for the same text")


class FixedDirection(ValueError):
    pass


class Twin:
    def __init__(
        self,
        snapshot: Path,
        text: str,
        ids: Sequence[int],
        device: str = "cpu",
        values: Mapping[str, Sequence[Any]] | None = None,
    ) -> None:
        self.snapshot, self.device = snapshot, device
        self.tokenizer = AutoTokenizer.from_pretrained(str(snapshot))
        self.prefix, self.suffix = _frame(self.content(text), ids)
        self.base = load_reference_model(snapshot, device=device, text_only=False)
        self.shapes = {name: tuple(p.shape) for name, p in self.base[0].auto_model.state_dict().items()}
        self.loaded: tuple[tuple[Any, ...], Any] | None = None
        self.readable: dict[bool, bool] = {}
        self.config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
        self.values = dict(values or {})
        self.accepts = set(inspect.signature(self.base[0].auto_model.forward).parameters)
        self.pooling = next(module for module in self.base if isinstance(module, Pooling))
        self.after = list(self.base)[1:]
        self.names = self._module_names()
        self.specials = self._special_names()
        self.own_first = next((s for s in self._starts() if self._counts_from(s)), 0)
        knobs: Settings = {
            "is_causal": self._direction(self.base),
            "pooling_mode": self._mode(self.pooling),
            "max_length": int(self.base.max_seq_length),
            "add_special_tokens": True,
            "tokenizer.json": False,
            "position_ids": OWN,
            "token_type_ids": 0,
            "dtype": "float32",
            **dict.fromkeys(self.specials.values(), "once"),
            **dict.fromkeys(self.names, "kept"),
            **({} if "Normalize" in self.names else {"Normalize": "absent"}),
        }
        # A config field that shares a name with a setting above (dtype, max_length, is_causal) is that setting
        self.fields = [f for f, value in self.config.items() if _scalar(value) and f not in knobs]
        self.plain: Settings = {**knobs, **{field: self.config[field] for field in self.fields}}

    def content(self, text: str) -> list[int]:
        return list(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def ids(self, text: str) -> list[int]:
        return [*self.prefix, *self.content(text), *self.suffix]

    def _module_names(self) -> list[str]:
        names: list[str] = []
        for module in self.after:
            if isinstance(module, Pooling):
                continue
            name = type(module).__name__
            names.append(name if name not in names else f"{name} {len(names)}")
        return names

    def _special_names(self) -> dict[tuple[str, int], str]:
        out: dict[tuple[str, int], str] = {}
        for side, ids in (("prefix", self.prefix), ("suffix", self.suffix)):
            for token_id in dict.fromkeys(ids):
                name = self.tokenizer.convert_ids_to_tokens(int(token_id))
                out[side, int(token_id)] = name if name not in out.values() else f"{name} {side}"
        return out

    @staticmethod
    def _mode(pooling: Pooling) -> str:
        modes = pooling.pooling_mode
        return modes if isinstance(modes, str) else "+".join(modes)

    def _room(self) -> int | None:
        return self.config.get("max_position_embeddings")

    def _starts(self) -> list[int]:
        # A model can count past a padding token typed in the text, as RoBERTa's does; an engine may just count
        if "position_ids" not in self.accepts:
            return []
        pad, room = self.config.get("pad_token_id"), self._room() or 0
        top = 1 if pad is None else int(pad) + 1
        return [s for s in range(top + 1) if s + int(self.base.max_seq_length) <= room or not room]

    def _counts_from(self, first: int) -> bool:
        ids = self.ids("a b c")
        with torch.inference_mode():
            own = self._token_rows(self.base, ids, self.plain_rows())["token_embeddings"]
            straight = self._token_rows(self.base, ids, {**self.plain_rows(), "position_ids": first})
        return bool((own - straight["token_embeddings"]).abs().max() <= 1e-6)

    @staticmethod
    def plain_rows() -> Settings:
        return {"position_ids": OWN, "token_type_ids": 0}

    def _token_rows(self, model: Any, ids: Sequence[int], settings: Settings) -> dict[str, torch.Tensor]:
        row = torch.tensor([list(ids)], dtype=torch.long, device=model.device)
        features = {"input_ids": row, "attention_mask": torch.ones_like(row), "modality": "text"}
        if settings["position_ids"] != OWN:
            first = int(settings["position_ids"])
            features["position_ids"] = torch.arange(first, first + row.shape[1], device=model.device)[None]
        if settings["token_type_ids"]:
            features["token_type_ids"] = torch.full_like(row, int(settings["token_type_ids"]))
        return model[0](features)

    def _direction(self, model: Any) -> bool:
        ids = self.ids("a b c d e f g h")
        other = [*ids[: len(ids) // 2], ids[0], *ids[len(ids) // 2 + 1 :]]
        with torch.inference_mode():
            rows = [self._token_rows(model, x, self.plain_rows())["token_embeddings"][0, 0] for x in (ids, other)]
        first, second = rows
        # Only a model that reads both ways lets a later token change the first token's vector
        return not bool((first - second).abs().max() > 1e-6)

    def _model(self, settings: Settings) -> Any:
        changes = {field: settings[field] for field in self.fields if settings[field] != self.plain[field]}
        causal = None if settings["is_causal"] == self.plain["is_causal"] else settings["is_causal"]
        if not changes and causal is None:
            return self.base
        key = (causal, tuple(sorted(changes.items())))
        if self.loaded is None or self.loaded[0] != key:
            # One changed copy at a time, so a large model needs twice its memory and no more
            self.loaded = None
            model = load_reference_model(
                self.snapshot, causal=causal, device=self.device, text_only=False, config_changes=changes
            )
            if causal is not None and self._direction(model) != causal:
                raise FixedDirection(f"{self.snapshot}: this model cannot be made to read with is_causal={causal}")
            self.loaded = (key, model)
        return self.loaded[1]

    def _can_read(self, causal: bool) -> bool:
        # MPNet and others have no left-to-right form, so no engine can be serving one
        if causal not in self.readable:
            try:
                self._model({**self.plain, "is_causal": causal})
                self.readable[causal] = True
            except FixedDirection:
                self.readable[causal] = False
        return self.readable[causal]

    def _sequence(self, settings: Settings, full: Sequence[int], raw: Sequence[int] | None) -> list[int]:
        if settings["tokenizer.json"] and raw is not None:
            return list(raw)[: settings["max_length"]]
        content = list(full[len(self.prefix) : len(full) - len(self.suffix)])
        copies = {"once": 1, "dropped": 0, "twice": 2}

        def side(name: str, ids: list[int]) -> list[int]:
            return [t for t in ids for _ in range(copies[settings[self.specials[name, int(t)]]])]

        prefix = side("prefix", self.prefix) if settings["add_special_tokens"] else []
        suffix = side("suffix", self.suffix) if settings["add_special_tokens"] else []
        room = max(settings["max_length"] - len(prefix) - len(suffix), 0)
        # An input of no tokens at all still needs one position to pool
        return [*prefix, *content[:room], *suffix] or list(full[:1])

    def _pipeline(self, settings: Settings, model: Any) -> list[Any]:
        out, named = [], iter(self.names)
        for module in list(model)[1:]:
            if isinstance(module, Pooling):
                mode = settings["pooling_mode"]
                same = mode == self.plain["pooling_mode"]
                out.append(module if same else Pooling(module.embedding_dimension, mode, module.include_prompt))
            elif settings[next(named)] == "kept":
                out.append(module)
        if settings.get("Normalize") == "added":
            out.append(Normalize())
        return out

    def encode(
        self,
        settings: Settings,
        full_ids: Sequence[Sequence[int]],
        raw: Sequence[Sequence[int]] | None = None,
        dtype: str | None = None,
    ) -> np.ndarray:
        model = self._model(settings)
        chosen = dtype or settings["dtype"]
        if chosen != "float32":
            model = copy.deepcopy(model).to(getattr(torch, chosen))
        pipeline = self._pipeline(settings, model)
        rows = []
        with torch.inference_mode():
            for index, full in enumerate(full_ids):
                ids = self._sequence(settings, full, raw[index] if raw is not None else None)
                features = self._token_rows(model, ids, settings)
                for module in pipeline:
                    features = module(features)
                rows.append(features["sentence_embedding"][0].to(torch.float32).cpu().numpy())
        return np.stack(rows)

    def encode_texts(self, settings: Settings, texts: Sequence[str]) -> np.ndarray:
        return self.encode(settings, [self.ids(text) for text in texts])

    def unnormalised(self, settings: Settings) -> Settings:
        return {**settings, "Normalize": "dropped"} if "Normalize" in self.names else settings

    def _lengths(self, longest: int) -> list[int]:
        found = set()
        for name in LENGTH_FILES:
            path = self.snapshot / name
            # The model's own files hold the lengths an engine might cut at; none is typed here
            saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            found |= {v for v in saved.values() if isinstance(v, int) and not isinstance(v, bool)}
        found |= {n - len(self.prefix) - len(self.suffix) for n in found}
        first = self.own_first
        room = self._room()
        return sorted(n for n in found if 0 < n < longest and (room is None or n + first <= room))

    def single_changes(self, start: Settings, longest: int, raw: bool, norms: bool, phase: int = 1) -> list[Settings]:
        choices: dict[str, list[Any]] = {}
        if phase == 1:
            choices["position_ids"] = [OWN, *self._starts()]
            types = int(self.config.get("type_vocab_size") or 1)
            choices["token_type_ids"] = list(range(types)) if "token_type_ids" in self.accepts else []
            for name in self.specials.values():
                choices[name] = ["once", "dropped", "twice"]
            choices["add_special_tokens"] = [False] if self.prefix or self.suffix else []
            choices["tokenizer.json"] = [True] if raw else []
            choices["max_length"] = self._lengths(longest)
            for name in self.names:
                choices[name] = ["kept", "dropped"]
            choices["Normalize"] = ["absent", "added"] if norms and "Normalize" not in self.names else []
            choices["pooling_mode"] = list(Pooling.POOLING_MODES)
            choices["dtype"] = list(TYPES)
        else:
            choices["is_causal"] = [c for c in (False, True) if self._can_read(c)]
            for field in self.fields:
                seen = [v for v in self.values.get(field, []) if _scalar(v) and v != self.config[field]]
                choices[field] = [v for v in seen[:VALUES_PER_FIELD] if self._same_weights({field: v})]
        return [{**start, name: v} for name, options in choices.items() for v in options if v != start[name]]

    def _same_weights(self, changes: Mapping[str, Any]) -> bool:
        # A change that renames or reshapes a weight cannot load the trained weights, so no served vector follows it;
        # it is checked on the meta device, which allocates nothing (a model_type change OOM-killed a 36 GB box)
        try:
            config = AutoConfig.from_pretrained(str(self.snapshot), **changes)
            with torch.device("meta"):
                built = AutoModel.from_config(config)
        except Exception:
            return False
        return {name: tuple(p.shape) for name, p in built.state_dict().items()} == self.shapes


def _scalar(value: Any) -> bool:
    return isinstance(value, (bool, int, float, str))


def _agrees(left: np.ndarray, right: np.ndarray, norms: bool, tau: float = TAU) -> tuple[bool, float]:
    if left.shape != right.shape:
        return False, float("nan")
    cosines = row_cosines(np.asarray(left, np.float64), np.asarray(right, np.float64))
    same = bool((cosines >= tau).all())
    if norms:
        a, b = np.linalg.norm(left, axis=1), np.linalg.norm(right, axis=1)
        same = same and bool((np.abs(a - b) <= NORM_TOL * b).all())
    return same, float(np.nanmin(cosines, initial=1.0))


def _tryable(twin: Twin, settings: Settings, ids: Sequence[Sequence[int]], raw: Any) -> np.ndarray | str:
    try:
        return twin.encode(settings, ids, raw)
    except Exception as error:
        # A value a config field cannot take fails inside transformers in many ways; the table keeps the reason
        return f"{type(error).__name__}: {error}"


def find_truth(twin: Twin, ids: Sequence[Sequence[int]], ref: np.ndarray) -> Settings | None:
    # The plain model is the reference's twin, or it is once a single setting the config left out is put right
    if _agrees(twin.encode(twin.plain, ids), ref, False)[0]:
        return twin.plain
    for phase in (1, 2):
        near = twin.single_changes(twin.plain, max(map(len, ids)), False, False, phase)
        tried = [(s, _tryable(twin, s, ids, None)) for s in near]
        matches = [s for s, v in tried if isinstance(v, np.ndarray) and _agrees(v, ref, False)[0]]
        if matches:
            return matches[0] if len(matches) == 1 else None
    return None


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
    expected = twin.encode(truth, ids, raw)
    table: list[dict[str, Any]] = []
    matches: list[tuple[dict[str, Any], np.ndarray]] = []

    def judge(settings: Settings, phase: int) -> float:
        change = {name: [truth[name], settings[name]] for name in truth if settings[name] != truth[name]}
        vectors = _tryable(twin, settings, ids, raw)
        if isinstance(vectors, str):
            table.append({"change": change, "phase": phase, "failed": vectors})
            return float("-inf")
        agrees, lowest = _agrees(vectors, served, norms, tau)
        # A change that leaves the reference as it was explains nothing
        visible = not _agrees(vectors, expected, norms, tau)[0]
        table.append({"change": change, "phase": phase, "agrees": agrees, "lowest_cosine": lowest, "visible": visible})
        if agrees and visible:
            matches.append((change, vectors))
        return lowest if visible else float("-inf")

    for phase in (1, 2):
        tried: list[Settings] = [truth] if phase == 1 else []
        for start in (truth, twin.plain):
            for settings in twin.single_changes(start, longest, raw is not None, norms, phase):
                if settings not in tried:
                    tried.append(settings)
        scored = [(judge(settings, phase), settings) for settings in tried]
        if not matches and phase == 1:
            # Two changes at once, among the singles that came closest, before any change that reloads the model
            best = [s for score, s in sorted(scored, key=lambda pair: -pair[0])[:PAIRED] if np.isfinite(score)]
            for i, left in enumerate(best):
                for right in best[i + 1 :]:
                    both = {**left, **{k: v for k, v in right.items() if v != truth.get(k)}}
                    if both not in tried:
                        tried.append(both)
                        judge(both, phase)
        if matches:
            break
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

    raw = torch.from_numpy(twin.encode(twin.unnormalised(truth), ids))
    seen = spread(torch.from_numpy(np.asarray(served)))
    spreads = {t: spread(torch.nn.functional.normalize(raw.to(getattr(torch, t)), dim=-1)) for t in TYPES}
    near = [t for t, value in spreads.items() if abs(value - seen) <= seen / 3]
    named = len(near) == 1 and near[0] != "float32"
    return {
        "status": "explained" if named else "unexplained",
        "cause": {"Normalize.dtype": ["float32", near[0]]} if named else None,
        "inputs": len(ids),
        "spread": {"served": seen, **spreads},
    }

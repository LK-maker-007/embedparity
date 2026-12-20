from __future__ import annotations

import json
import platform
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Any

import mteb
import numpy as np
import sentence_transformers
import torch
import transformers
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Dense, Pooling, Transformer
from transformers.activations import ACT2CLS

from embedparity.core.encoders import Key, RecordedCall, record_encode

EXPECTED_TEXTS = {
    "SciFact": {"query": 300, "document": 5183},
    "STS12": {None: 6216},
}
EXPECTED_DISTINCT = {"STS12": 4946}
_SMALL_FILE_PATTERNS = ["*.json", "*.txt", "*.model", "1_Pooling/*"]


@dataclass(frozen=True)
class ReferenceRun:
    model_name: str
    revision: str
    scores: dict[str, float]
    calls: list[RecordedCall]
    include_prompt: bool
    default_prompt_name: str | None
    versions: dict[str, str]


def _versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "sentence_transformers": sentence_transformers.__version__,
        "mteb": mteb.__version__,
    }


def _check_float32(model: SentenceTransformer) -> None:
    wrong = [
        f"{name}: {tensor.dtype}"
        for name, tensor in chain(model.named_parameters(), model.named_buffers())
        if tensor.is_floating_point() and tensor.dtype != torch.float32
    ]
    if wrong:
        raise ValueError(f"Expected float32 weights, found {len(wrong)} others, first {wrong[0]}")


def _check_text_only(model: SentenceTransformer) -> None:
    transformer = model[0]
    if not isinstance(transformer, Transformer) or set(transformer.modality_config) != {"text"}:
        modalities = getattr(transformer, "modality_config", None)
        raise ValueError(f"Expected a text-only Transformer module, got {type(transformer).__name__} {modalities}")


def _check_snapshot(snapshot: Path, revision: str) -> Path:
    if snapshot.name != revision:
        raise ValueError(f"Snapshot directory {snapshot.name} is not the pinned revision {revision}")
    return snapshot


def _texts_by_prompt_type(calls: Sequence[RecordedCall]) -> Counter[str | None]:
    counts: Counter[str | None] = Counter()
    for call in calls:
        counts[call.prompt_type] += len(call.texts)
    return counts


def run_mteb_reference(
    model_name: str, revision: str, tasks: Sequence[str], out_dir: Path, *, device: str = "cpu"
) -> ReferenceRun:
    if out_dir.exists():
        raise FileExistsError(f"Refusing to reuse {out_dir}")
    _check_snapshot(Path(hf_hub_download(model_name, "config.json", revision=revision)).parent, revision)
    wrapper = mteb.get_model(model_name, revision=revision, device=device, model_kwargs={"dtype": torch.float32})
    model = wrapper.model
    _check_float32(model)
    _check_text_only(model)
    pooling = next(module for module in model if isinstance(module, Pooling))
    modes = (pooling.pooling_mode,) if isinstance(pooling.pooling_mode, str) else tuple(pooling.pooling_mode)
    # TEI pools over every token, so excluding the prompt is only harmless for last-token pooling
    if not pooling.include_prompt and set(modes) != {"lasttoken"}:
        raise ValueError(f"{model_name} excludes the prompt from {modes} pooling, which TEI cannot reproduce")

    out_dir.mkdir(parents=True)
    scores: dict[str, float] = {}
    calls: list[RecordedCall] = []
    for task_name in tasks:
        with record_encode(wrapper) as task_calls:
            result = mteb.evaluate(
                wrapper,
                mteb.get_task(task_name),
                cache=None,
                prediction_folder=out_dir / "predictions",
                encode_kwargs={"batch_size": 32},
                co2_tracker=False,
            )
        counts = dict(_texts_by_prompt_type(task_calls))
        if counts != EXPECTED_TEXTS[task_name]:
            raise ValueError(f"{task_name} encoded {counts}, expected {EXPECTED_TEXTS[task_name]}")
        if task_name in EXPECTED_DISTINCT:
            distinct = len(distinct_vectors(task_calls, task_name))
            if distinct != EXPECTED_DISTINCT[task_name]:
                raise ValueError(
                    f"{task_name} has {distinct} distinct inputs, expected {EXPECTED_DISTINCT[task_name]}"
                )
        scores[task_name] = float(result.task_results[0].scores["test"][0]["main_score"])
        calls.extend(task_calls)

    run = ReferenceRun(
        model_name=model_name,
        revision=revision,
        scores=scores,
        calls=calls,
        include_prompt=bool(pooling.include_prompt),
        default_prompt_name=model.default_prompt_name,
        versions=_versions(),
    )
    np.savez(out_dir / "calls.npz", **{f"call_{i}": call.vectors for i, call in enumerate(calls)})
    summary = {
        "model_name": model_name,
        "revision": revision,
        "scores": scores,
        "include_prompt": run.include_prompt,
        "default_prompt_name": run.default_prompt_name,
        "versions": run.versions,
        "calls": [
            {"task": c.task, "prompt_type": c.prompt_type, "prompt": c.prompt, "texts": list(c.texts)} for c in calls
        ],
    }
    (out_dir / "reference.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return run


def distinct_vectors(calls: Sequence[RecordedCall], task: str) -> dict[Key, np.ndarray]:
    vectors: dict[Key, np.ndarray] = {}
    embedded_strings(calls, task)
    for call in calls:
        if call.task == task:
            for text, vector in zip(call.texts, call.vectors, strict=True):
                vectors.setdefault((call.prompt_type, text), vector)
    return vectors


def embedded_strings(calls: Sequence[RecordedCall], task: str) -> dict[Key, str]:
    strings: dict[Key, str] = {}
    for call in calls:
        if call.task != task:
            continue
        for text in call.texts:
            key = (call.prompt_type, text)
            embedded = (call.prompt or "") + text
            if strings.setdefault(key, embedded) != embedded:
                raise ValueError(f"{key!r} was embedded as both {strings[key]!r} and {embedded!r}")
    return strings


def max_copy_deviation(calls: Sequence[RecordedCall], task: str) -> float:
    first = distinct_vectors(calls, task)
    worst = 0.0
    for call in calls:
        if call.task == task:
            for text, vector in zip(call.texts, call.vectors, strict=True):
                anchor = first[(call.prompt_type, text)].astype(np.float64)
                other = vector.astype(np.float64)
                cosine = anchor @ other / (np.linalg.norm(anchor) * np.linalg.norm(other))
                worst = max(worst, 1.0 - float(cosine))
    return worst


def fetch_snapshot(model_id: str, revision: str) -> Path:
    files = set(HfApi().list_repo_files(model_id, revision=revision))
    patterns = [*_SMALL_FILE_PATTERNS, "*.py"]
    if "model.safetensors" not in files and "model.safetensors.index.json" in files:
        patterns.append("model-*.safetensors")
    else:
        patterns.append("model.safetensors" if "model.safetensors" in files else "pytorch_model.bin")
    dense = {found.group(1) for f in files if (found := re.match(r"(\d+_Dense[^/]*)/config\.json$", f))}
    if dense - {"2_Dense"}:
        # EmbeddingGemma chains two Dense layers and Stella offers a choice of one; modules.json says which are in use
        modules = json.loads(Path(hf_hub_download(model_id, "modules.json", revision=revision)).read_text("utf-8"))
        dense = {m["path"] for m in modules if m["type"].endswith("Dense")}
    for folder in sorted(dense):
        weights = f"{folder}/model.safetensors"
        patterns += [f"{folder}/config.json", weights if weights in files else f"{folder}/pytorch_model.bin"]
    return _check_snapshot(Path(snapshot_download(model_id, revision=revision, allow_patterns=patterns)), revision)


def load_reference_model(
    snapshot: Path,
    *,
    hidden_act: str | None = None,
    drop_dense: bool = False,
    device: str = "cpu",
    causal: bool | None = None,
    text_only: bool = True,
    config_changes: Mapping[str, Any] | None = None,
) -> SentenceTransformer:
    changes = {**({"hidden_act": hidden_act} if hidden_act is not None else {}), **(config_changes or {})}
    model = SentenceTransformer(
        str(snapshot),
        device=device,
        model_kwargs={"dtype": torch.float32},
        config_kwargs=changes or None,
    )
    if causal is not None:
        # Set after loading: from_pretrained drops a keyword the saved config does not already have.
        # Decoder models read is_causal and BERT-type encoders read is_decoder; each ignores the other
        for module in model[0].modules():
            if hasattr(module, "config"):
                module.config.is_causal = causal
                module.config.is_decoder = causal
    if drop_dense:
        kept = [module for module in model if not isinstance(module, Dense)]
        if len(kept) == len(model):
            raise ValueError(f"{snapshot} has no Dense module to drop")
        model = SentenceTransformer(modules=kept, device=device)
    _check_float32(model)
    if text_only:
        _check_text_only(model)
    if hidden_act is not None:
        expected = ACT2CLS[hidden_act]
        expected = expected[0] if isinstance(expected, tuple) else expected
        found = {type(m) for m in model.modules() if type(m).__module__ == "transformers.activations"}
        if found != {expected}:
            raise ValueError(
                f"Expected only {expected.__name__} activations, found {sorted(t.__name__ for t in found)}"
            )
    return model


def _check_rows(vectors: np.ndarray, count: int) -> np.ndarray:
    if vectors.dtype != np.float32 or vectors.ndim != 2 or vectors.shape[0] != count:
        raise ValueError(f"Expected {count} float32 rows, got {vectors.dtype} {vectors.shape}")
    bad = np.flatnonzero(~np.isfinite(vectors).all(axis=1))
    if bad.size:
        raise ValueError(f"Non-finite vectors at rows {bad[:10].tolist()}")
    return vectors


def encode_reference(model: SentenceTransformer, texts: Sequence[str], batch_size: int) -> np.ndarray:
    # An explicit empty prompt stops sentence-transformers from applying a default prompt a second time
    vectors = model.encode(
        list(texts), prompt="", batch_size=batch_size, convert_to_numpy=True, show_progress_bar=True
    )
    return _check_rows(vectors, len(texts))


def encode_reference_ids(
    model: SentenceTransformer, input_ids: Sequence[Sequence[int]], batch_size: int
) -> np.ndarray:
    pad_id = model[0].tokenizer.pad_token_id
    if pad_id is None:
        raise ValueError("The tokenizer has no pad token, so batches of ids cannot be padded")
    rows = []
    with torch.inference_mode():
        for start in range(0, len(input_ids), batch_size):
            batch = input_ids[start : start + batch_size]
            width = max(len(ids) for ids in batch)
            ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
            mask = torch.zeros((len(batch), width), dtype=torch.long)
            for row, sequence in enumerate(batch):
                ids[row, : len(sequence)] = torch.tensor(sequence, dtype=torch.long)
                mask[row, : len(sequence)] = 1
            features = {"input_ids": ids.to(model.device), "attention_mask": mask.to(model.device), "modality": "text"}
            rows.append(model(features)["sentence_embedding"].to(torch.float32).cpu().numpy())
    return _check_rows(np.concatenate(rows), len(input_ids))

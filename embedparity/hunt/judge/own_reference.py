from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from importlib.metadata import distributions
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import dynamic_module_utils

# The main block runs inside the container of own_code.py, with the model's own Python code and no network
WORK = Path("/work")
# A padded batch needs a mask of rows x length x length, which for 32 texts of 32,768 tokens is over 100 GB
BATCH_FOR = ((512, 32), (4096, 4))


def encode_floor(
    encode: Callable[[list[str], int], np.ndarray], texts: Sequence[str], lengths: Sequence[int], alone: np.ndarray
) -> np.ndarray:
    # The second, batched opinion of the reference; a text too long to batch keeps its first one
    out = np.array(alone)
    shortest = 0
    for longest, batch in BATCH_FOR:
        rows = [i for i, length in enumerate(lengths) if shortest < length <= longest or length == shortest == 0]
        if rows:
            out[rows] = encode([texts[i] for i in rows], batch)
        shortest = longest
    return out


if __name__ == "__main__":
    # Model files import flash_attn only behind a check that it is installed, but older transformers demands every
    # import it can see. The package needs a GPU build, and the default attention gives the same vectors without it
    _imports = dynamic_module_utils.get_imports
    dynamic_module_utils.get_imports = lambda path: [name for name in _imports(path) if name != "flash_attn"]
    texts = json.loads((WORK / "texts.json").read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(
        "/model", trust_remote_code=True, device=device, model_kwargs={"torch_dtype": torch.float32}
    )

    def encode(chosen: list[str], batch: int) -> np.ndarray:
        rows = model.encode(chosen, prompt="", batch_size=batch, convert_to_numpy=True, show_progress_bar=True)
        return np.asarray(rows, dtype=np.float32)

    ids = [list(map(int, model.tokenizer(text)["input_ids"])) for text in texts]
    (WORK / "ids.json").write_text(json.dumps({"ids": ids, "limit": model.max_seq_length}), encoding="utf-8")
    ref = encode(texts, 1)
    np.save(WORK / "ref.npy", ref)
    np.save(WORK / "floor.npy", encode_floor(encode, texts, [len(i) for i in ids], ref))
    packages = sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions())
    (WORK / "packages.json").write_text(json.dumps({"device": device, "packages": packages}), encoding="utf-8")
    print(f"own code: {len(texts)} texts, width {ref.shape[1]}, {device}", flush=True)

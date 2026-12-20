from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

NAME, REVISION, KIND, TAU = 'sentence-transformers/paraphrase-multilingual-mpnet-base-v2', '79f2382ceacceacdf38563d7c5d16b9ff8d725d6', 'reference', 0.9999
ASKED, POSITION = None, 0
HERE = Path(__file__).parent


def vectors(value):
    if isinstance(value, list) and value and all(isinstance(v, (int, float)) for v in value):
        return [value]
    items = value.values() if isinstance(value, dict) else value if isinstance(value, list) else []
    return [row for item in items for row in vectors(item)]


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


reply = json.loads((HERE / "reply-0.json").read_text("utf-8"))
if isinstance(reply, dict) and reply.get("error"):
    sys.exit(f"NOT SHOWN: the engine refused the request: {reply['error']}")
# An engine can answer 200 with an empty vector; that is a row of width 0, not a missing one
served = vectors(reply) or [[]]
if KIND == "reference":
    from sentence_transformers import SentenceTransformer

    local = os.environ.get("MODEL")
    model = SentenceTransformer(local or NAME, revision=None if local else REVISION, trust_remote_code=False)
    expected = model.encode(json.loads((HERE / "texts.json").read_text("utf-8")), prompt="")
    expected = [row[:ASKED] for row in expected] if ASKED else expected
    values = [cosine(a, b) if len(a) == len(b) else 0.0 for a, b in zip(served, expected)]
    print("width served:", len(served[0]), "expected:", len(expected[0]))
    shown = min(values) < TAU
    print("engine against sentence-transformers, cosine:", values)
else:
    other = vectors(json.loads((HERE / "reply-1.json").read_text("utf-8")))
    rows = list(zip(served, other)) if KIND == "setting" else [(served[POSITION], other[0])]
    values = [cosine(a, b) for a, b in rows]
    norms = [abs(np.linalg.norm(a) - np.linalg.norm(b)) for a, b in rows]
    if KIND == "setting":
        shown = min(values) >= TAU and max(norms) <= 1e-4
        print("with and without the setting, cosine:", values, "difference in length:", norms)
    else:
        shown = values[0] < TAU
        print("the same text in a batch and alone, cosine:", values[0])
print("SHOWN" if shown else "NOT SHOWN")
sys.exit(0 if shown else 1)

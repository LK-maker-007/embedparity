from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

rows = json.loads((Path(__file__).parent / "two-vectors.json").read_text("utf-8"))
found = []
for text, a, b in rows:
    if a and b:
        found.append((float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))), text))
wrong = sorted(pair for pair in found if pair[0] < 0.9999)
print(f"{len(found)} texts sent twice to one server, {len(wrong)} came back with another vector")
for cosine, text in wrong[:10]:
    print(f"cosine {cosine:.4f}  {text[:80]!r}")
print("SHOWN" if wrong else "NOT SHOWN")
sys.exit(0 if wrong else 1)

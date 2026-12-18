from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
URL, BODY, KEY = 'http://127.0.0.1:36653/v1/embeddings', {'model': 'Qwen/Qwen3-Embedding-0.6B', 'input': ['x'], 'encoding_format': 'float'}, 'input'
sequence = json.loads((HERE / "sequence.json").read_text("utf-8"))
texts, batches, order = sequence["texts"], sequence["batches"], sequence["order"]


def vectors(value):
    if isinstance(value, list) and value and all(isinstance(v, (int, float)) for v in value):
        return [value]
    items = value.values() if isinstance(value, dict) else value if isinstance(value, list) else []
    return [row for item in items for row in vectors(item)]


def send(chosen):
    data = json.dumps({**BODY, KEY: chosen}).encode("utf-8")
    request = urllib.request.Request(URL, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request) as response:
            return vectors(json.load(response))
    except urllib.error.HTTPError:
        return None


first = {}
for batch in batches:
    rows = send([texts[i] for i in batch])
    # One refused text fails its whole batch, so the batch is sent again one by one
    rows = rows if rows is not None else [(send([texts[i]]) or [None])[0] for i in batch]
    first.update(zip(batch, rows))
second = {i: (send([texts[i]]) or [None])[0] for i in order}
(HERE / "two-vectors.json").write_text(json.dumps([[texts[i], first[i], second[i]] for i in order]), "utf-8")

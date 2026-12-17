from __future__ import annotations

import json
from pathlib import Path

from huggingface_hub import hf_hub_download

SCIFACT_REPO = "mteb/scifact"
SCIFACT_REVISION = "d56462d0e63a25450459c4f213e49ffdb866f7f9"
HELD_OUT_SIZE = 805


def held_out_texts(queries_path: Path, qrels_path: Path) -> list[str]:
    queries = [json.loads(line) for line in queries_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    test_ids = {json.loads(line)["query-id"] for line in qrels_path.read_text(encoding="utf-8").splitlines() if line}
    test_texts = {q["text"] for q in queries if q["_id"] in test_ids}
    texts = list(dict.fromkeys(q["text"] for q in queries if q["_id"] not in test_ids and q["text"] not in test_texts))
    if len(texts) != HELD_OUT_SIZE:
        raise ValueError(f"Expected {HELD_OUT_SIZE} held-out SciFact queries, got {len(texts)}")
    return texts


def download_held_out() -> list[str]:
    paths = [
        Path(hf_hub_download(SCIFACT_REPO, name, repo_type="dataset", revision=SCIFACT_REVISION))
        for name in ("queries.jsonl", "qrels/test.jsonl")
    ]
    return held_out_texts(*paths)

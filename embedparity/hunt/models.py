from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import HfHubHTTPError, HFValidationError

ID = re.compile(r"(?<![\w./-])([A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]+)(?![\w/-])")
NAMED = re.compile(r"embed|pooling", re.IGNORECASE)
SUFFIXES = (".md", ".mdx", ".rst", ".py", ".rs", ".go", ".ipynb")
TASKS = ("sentence-similarity", "feature-extraction")


def mentioned(source: Path) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for path in sorted(p for p in source.rglob("*") if p.suffix in SUFFIXES and p.is_file()):
        where = str(path.relative_to(source))
        if NAMED.search(where):
            for name in set(ID.findall(path.read_text(encoding="utf-8", errors="replace"))):
                found.setdefault(name, []).append(where)
    return found


def advertised(source: Path) -> list[dict[str, Any]]:
    api, out = HfApi(), []
    for name, files in sorted(mentioned(source).items()):
        try:
            info = api.model_info(name)
        except (HfHubHTTPError, HFValidationError):
            # Most matches are paths or import names, not models
            continue
        if info.pipeline_tag in TASKS or info.library_name == "sentence-transformers":
            out.append({"name": info.id, "revision": info.sha, "downloads": info.downloads or 0, "files": files})
    return sorted(out, key=lambda entry: -entry["downloads"])


def token_limit(name: str, revision: str) -> int:
    files = set(HfApi().list_repo_files(name, revision=revision))
    for file, field in (
        ("sentence_bert_config.json", "max_seq_length"),
        ("tokenizer_config.json", "model_max_length"),
    ):
        if file in files:
            path = Path(hf_hub_download(name, file, revision=revision))
            value = json.loads(path.read_text(encoding="utf-8")).get(field)
            if value and value < 1e9:
                return int(value)
    raise ValueError(f"{name}@{revision} states no length limit")

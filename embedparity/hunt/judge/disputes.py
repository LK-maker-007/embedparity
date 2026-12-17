from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

from embedparity.core.reference import fetch_snapshot
from embedparity.hunt.attack.inputs import Probe
from embedparity.hunt.judge import own_code


def raw_ids(snapshot: Path, texts: Sequence[str]) -> list[list[int]] | None:
    path = snapshot / "tokenizer.json"
    if not path.exists():
        return None
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return [tokenizer.encode(text).ids for text in texts]


def disputed_inputs(entry: dict[str, Any], probes: list[Probe], ref_ids: list[list[int]]) -> set[str]:
    snapshot = fetch_snapshot(entry["name"], entry["revision"])
    # With the model's own code the reference is the model's word; its tokenizer.json alone can be incomplete
    raw = None if own_code.ships_code(snapshot) else raw_ids(snapshot, [p.text for p in probes])
    if raw is None:
        return set()
    return {p.id for p, mine, theirs in zip(probes, ref_ids, raw, strict=True) if list(mine) != list(theirs)}

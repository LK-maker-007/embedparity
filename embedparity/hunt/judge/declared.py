from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from embedparity.hunt.attack.applied import flatten, match
from embedparity.hunt.judge.oracles import OracleResult

_CODE_DIRECTION = re.compile(r"is_causal:\s*Optional\[bool\]\s*=\s*(True|False)")
_POOLING = {"cls": "cls", "mean": "mean", "last": "last", "lasttoken": "last", "last_token": "last"}


def own_pooling(snapshot: Path) -> str:
    modes = json.loads((snapshot / "1_Pooling" / "config.json").read_text(encoding="utf-8"))
    names = {"pooling_mode_cls_token": "cls", "pooling_mode_mean_tokens": "mean", "pooling_mode_lasttoken": "last"}
    return next((name for field, name in names.items() if modes.get(field)), "other")


def declared(snapshot: Path) -> dict[str, Any]:
    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    modules = json.loads((snapshot / "modules.json").read_text(encoding="utf-8"))
    direction, stated_in = None, None
    if "is_causal" in config or "use_bidirectional_attention" in config:
        both = config.get("is_causal") is False or bool(config.get("use_bidirectional_attention"))
        direction, stated_in = "both ways" if both else "left to right", "config.json"
    else:
        # An engine reads config.json only, so a direction that stands in the code alone is one it cannot know
        for path in sorted(snapshot.glob("modeling_*.py")):
            found = _CODE_DIRECTION.search(path.read_text(encoding="utf-8"))
            if found:
                direction, stated_in = "both ways" if found[1] == "False" else "left to right", path.name
                break
    return {
        "pooling": own_pooling(snapshot),
        "normalise": any(module["type"].endswith("Normalize") for module in modules),
        "direction": direction,
        "direction_stated_in": stated_in,
    }


def declaration(says: Mapping[str, Any], settings: Mapping[str, Any]) -> OracleResult:
    flat = flatten(settings)
    key = match("pooling", list(flat)) or match("pooling_type", list(flat))
    reported = _POOLING.get(str(flat[key]).lower()) if key is not None else None
    if reported is None or says["pooling"] not in _POOLING.values():
        return OracleResult("A-declared", (), np.zeros(0), {"declared": dict(says), "not_reported": "pooling"})
    wrong = reported != says["pooling"]
    detail = {"declared": dict(says), "key": key, "reported": reported}
    return OracleResult("A-declared", ("pooling",) if wrong else (), np.asarray([float(wrong)]), detail, ("pooling",))

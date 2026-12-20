from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
KIND, SIGNATURE = 'errored', 'asyncio.exceptions.CancelledError'
ERROR_LINE = re.compile('\\w*Error\\b|\\w*Exception\\b|\\bERROR\\b|\\bpanic|\\bassert|\\bFATAL\\b|\\bAborted\\b|Segmentation fault')


def signature(logs: str, body: str | None) -> str:
    lines = [line for line in logs.splitlines() if ERROR_LINE.search(line)]
    text = lines[-1] if lines else (body or "no error line")
    # Numbers, addresses, paths and quoted values differ between runs of one fault; the words that name it do not
    text = re.sub(r"0x[0-9a-fA-F]+|\b[0-9a-f]{12,}\b", "#", text)
    text = re.sub(r"(/[\w.@-]+)+", "/…", text)
    text = re.sub(r"'[^']*'|\"[^\"]*\"", "'…'", text)
    text = re.sub(r"\d+(\.\d+)?", "#", text)
    return re.sub(r"\s+", " ", text).strip()[:300]


state = json.loads((HERE / "state.json").read_text("utf-8") or "{}")
code = (HERE / "status.txt").read_text("utf-8").strip()
answers = (HERE / "health.txt").read_text("utf-8").strip() == "200"
body = (HERE / "reply-0.json").read_text("utf-8") if (HERE / "reply-0.json").exists() else None
if not state.get("Running", False):
    seen = "died"
elif code not in ("", "000"):
    seen = "errored" if int(code) >= 500 else "answered " + code
else:
    seen = "dropped" if answers else "hung"
found = signature((HERE / "server.log").read_text("utf-8", errors="replace"), body)
print("server:", seen, "expected:", KIND)
print("last error line:", found)
shown = seen == KIND and found == SIGNATURE
print("SHOWN" if shown else "NOT SHOWN")
sys.exit(0 if shown else 1)

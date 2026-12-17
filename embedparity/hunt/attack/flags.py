from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

Kind = Literal["bool", "choice", "int", "float", "str"]
# DESIGN-HUNT 6.1 and 6.2: whole words or word starts, never matches inside another word
SELECT = re.compile(
    r"\b(batch|cache|prefix|chunk|parallel|concurren|slot|dtype|precision|float|half|attention|flash|context|ctx"
    r"|truncat|pool|normaliz|kv|quantiz|worker|thread)",
    re.IGNORECASE,
)
DROP = re.compile(
    r"\b(draft|speculative|lora|images?|vision|audio|multimodal|sampling|temperature|logs?|logging|metrics?|traces?"
    r"|tracing|otlp|port|host|hostname|path|dir|directory|download|pulls?|push|pushes|hub|api[ -]key|auth"
    r"|authorization|cors|offload|offloading|memory limit|gpu index|priority|affinity|numa|poll|polling|mmproj"
    r"|offline|infill|generation|predict|reasoning|chat|template|gpus|vram|devices?|moe|experts|checkpoints?"
    r"|list of models)\b",
    re.IGNORECASE,
)
# "pooling" and "pooler" name the computation; a bare "pool" is also memory ("the shared KV pool")
CHANGING = re.compile(r"\b(pooling|pooler|normaliz|dense|dimension|rope|yarn|frequency|override)", re.IGNORECASE)
NO_DEFAULT_VALUES = ("1", "8")
CONTROL_POOLING = ("cls", "mean")
_LONG = re.compile(r"--[A-Za-z0-9][A-Za-z0-9_-]*")
_ENV = re.compile(r"^\s+((?:OLLAMA|LLAMA)_[A-Z0-9_]+)\s+(.*)$")
_DEFAULT = re.compile(r"(?:[\[(]|,\s*)default:?\s*([^\])]*)[\])]", re.IGNORECASE)
_PLACEHOLDER = re.compile(r"^[ =]?\s*(<[^>]+>|\[<[^>]+>\]|[A-Z][A-Za-z0-9_,.]*|\{[^}]+\}|\[[^\]]+\])")
_ON = re.compile(r"^(enabled?|true|on|yes)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Flag:
    engine: str
    name: str
    kind: Kind
    choices: tuple[str, ...]
    default: str | None
    help: str
    negative: str | None = None


@dataclass(frozen=True)
class Config:
    engine: str
    args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    changed: str | None = None
    value: str | None = None


def _signature(line: str) -> tuple[str, str]:
    parts = re.split(r"\s{2,}", line.strip())
    signature: list[str] = []
    for part in parts:
        if not part.startswith("-"):
            break
        signature.append(part)
    return " ".join(signature), " ".join(parts[len(signature) :])


def _starts_flag(line: str) -> bool:
    return line.lstrip().startswith("-") and _LONG.search(_signature(line)[0]) is not None


def _entries(text: str) -> tuple[list[list[str]], list[str]]:
    entries: list[list[str]] = []
    loose: list[str] = []
    for line in text.splitlines():
        if _starts_flag(line) or _ENV.match(line):
            entries.append([line])
        elif entries and (line.startswith(" ") or not line.strip()):
            entries[-1].append(line)
        elif line.strip():
            loose.append(line)
    return entries, loose


def _choices(signature: str, body: str) -> tuple[str, ...]:
    braces = re.search(r"\{([^{}]+)\}", signature)
    if braces:
        return tuple(c.strip() for c in braces.group(1).split(",") if c.strip())
    bars = re.search(r"\[([A-Za-z0-9_.-]+(?:\|[A-Za-z0-9_.-]+)+)\]", signature)
    if bars:
        return tuple(bars.group(1).split("|"))
    possible = re.search(r"\[possible values: ([^\]]+)\]", body)
    if possible:
        return tuple(c.strip() for c in possible.group(1).split(","))
    return tuple(re.findall(r"^\s+- ([A-Za-z0-9_.-]+):", body, re.MULTILINE))


def _leading_number(text: str | None) -> float | None:
    found = re.match(r"\s*(-?\d+(?:\.\d+)?)(?![\w.])", text or "")
    return float(found.group(1)) if found else None


def _kind(placeholder: bool, choices: tuple[str, ...], default: str | None, signature: str) -> Kind:
    if choices:
        return "choice"
    if not placeholder:
        return "bool"
    number = _leading_number(default)
    if number is not None:
        return "float" if "." in (default or "").split()[0].rstrip(",") else "int"
    sized = re.search(r"\s(N|<?[A-Z_]*(SIZE|TOKENS|REQUESTS|COUNT|WORKERS|NUM|LEN|SEQS)[A-Z_]*>?)(\s|$)", signature)
    return "int" if sized else "str"


def _default(text: str) -> str | None:
    found = _DEFAULT.search(text)
    return " ".join(found.group(1).split()).strip("'\"") if found else None


def parse_help(engine: str, text: str) -> tuple[list[Flag], list[str]]:
    flags: list[Flag] = []
    entries, unparsed = _entries(text)
    seen: set[str] = set()
    for entry in entries:
        header, body = entry[0], "\n".join(entry)
        env = _ENV.match(header)
        if env:
            name, rest = env.group(1), " ".join(" ".join(entry).split()[1:])
            default = _default(rest)
            # An environment switch documented as enabling something is a boolean; a maximum is a number
            if re.match(r"(enabled?|disable|always|skip)\b", rest, re.IGNORECASE):
                kind: Kind = "bool"
            elif re.match(r"maximum\b", rest, re.IGNORECASE):
                kind = "int"
            else:
                kind = _kind(True, (), default, "")
            flags.append(Flag(engine, name, kind, (), default, rest))
            continue
        signature, _ = _signature(header)
        names = _LONG.findall(signature)
        name = names[0]
        if name in seen or name in ("--help", "--version", "--usage"):
            continue
        seen.add(name)
        negative = next((n for n in names[1:] if n.startswith("--no-")), None)
        after = signature[signature.find(name) + len(name) :]
        # "--quantization, -q QUANTIZATION": aliases after a comma would hide the value placeholder (FINDINGS P1)
        after = re.sub(r"^(,\s*-{1,2}[A-Za-z0-9][\w-]*)+", "", after)
        placeholder = bool(_PLACEHOLDER.match(after)) and negative is None
        default = _default(body)
        choices = _choices(signature, body)
        kind = _kind(placeholder, choices, default, signature)
        flags.append(Flag(engine, name, kind, choices, default, body, negative))
    return flags, unparsed


def help_text(flag: Flag) -> str:
    return flag.name.replace("-", " ").replace("_", " ") + " " + " ".join(flag.help.split())


def select(flags: Sequence[Flag]) -> tuple[list[Flag], list[Flag]]:
    preserving, changing = [], []
    for flag in flags:
        text = help_text(flag)
        if not SELECT.search(text) or DROP.search(text):
            continue
        sets_prompt = flag.kind == "str" and re.search(r"\bprompt\b", text, re.IGNORECASE)
        (changing if CHANGING.search(text) or sets_prompt else preserving).append(flag)
    return preserving, changing


def values(flag: Flag) -> list[str]:
    if flag.kind == "choice":
        return [c for c in flag.choices if c != flag.default]
    if flag.kind == "bool":
        return ["on"]
    if flag.kind in ("int", "float"):
        number = _leading_number(flag.default)
        # These engines use 0 or a negative default for "automatic" or "off", so it counts as no default
        if number is None or number <= 0:
            return list(NO_DEFAULT_VALUES)
        candidates = [number / 4, number / 2, number * 2]
        if flag.kind == "int":
            return [str(v) for v in sorted({max(int(v), 1) for v in candidates} - {int(number)})]
        return [repr(v) for v in candidates]
    return []


def config_for(flag: Flag, value: str) -> Config | None:
    if not flag.name.startswith("--"):
        return Config(
            flag.engine, env={flag.name: "1" if flag.kind == "bool" else value}, changed=flag.name, value=value
        )
    if flag.kind != "bool":
        return Config(flag.engine, args=(flag.name, value), changed=flag.name, value=value)
    if _ON.match(flag.default or ""):
        # A switch that is on by default is turned off through its --no- form, or not at all
        if flag.negative is None:
            return None
        return Config(flag.engine, args=(flag.negative,), changed=flag.name, value="off")
    return Config(flag.engine, args=(flag.name,), changed=flag.name, value="on")


def configs(engine: str, preserving: Sequence[Flag]) -> list[Config]:
    out = [Config(engine)]
    for flag in preserving:
        for value in values(flag):
            config = config_for(flag, value)
            if config is not None:
                out.append(config)
    return out


def summary(flags: Sequence[Flag]) -> list[dict[str, Any]]:
    return [
        {
            "name": f.name,
            "kind": f.kind,
            "choices": list(f.choices),
            "default": f.default,
            "negative": f.negative,
            "help": " ".join(f.help.split()),
        }
        for f in flags
    ]


def control(engine: str, changing: Sequence[Flag], own: str) -> Config | None:
    # DESIGN-HUNT 9: the first pooling flag with choices, set to the first of these that is not the model's own
    for flag in changing:
        if flag.choices and re.search(r"\bpool(ing|er)\b", help_text(flag), re.IGNORECASE):
            value = next((v for v in CONTROL_POOLING if v != own and v in flag.choices), None)
            if value is not None:
                return Config(engine, args=(flag.name, value), changed=flag.name, value=value)
    return None

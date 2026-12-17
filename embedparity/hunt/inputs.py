from __future__ import annotations

import random
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from transformers import PreTrainedTokenizerBase

SEED = 0
NATURAL = 500
PER_FAMILY = 20
PREFIX_GROUPS, PREFIX_SIZE = 40, 4
LONG_WORD_CHARS = 2000
# DESIGN-HUNT section 5: six fixed Unicode blocks, as inclusive code-point ranges
BLOCKS: dict[str, tuple[tuple[int, int], ...]] = {
    "latin1": ((0xC0, 0xD6), (0xD8, 0xF6), (0xF8, 0xFF)),
    "cjk": ((0x4E00, 0x9FFF),),
    "arabic": ((0x0621, 0x064A),),
    "devanagari": ((0x0905, 0x0939),),
    "emoji": ((0x1F600, 0x1F64F),),
    "combining": ((0x0300, 0x036F),),
}
BOTH_FORMS = ("latin1", "combining")
ZWJ = "‍"


@dataclass(frozen=True)
class Probe:
    id: str
    family: str
    text: str
    meta: dict[str, Any] = field(default_factory=dict)


def _content_count(tokenizer: PreTrainedTokenizerBase, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def special_count(tokenizer: PreTrainedTokenizerBase) -> int:
    return len(tokenizer("", add_special_tokens=True)["input_ids"])


def _corpus(
    natural: Sequence[str], rng: random.Random, tokenizer: PreTrainedTokenizerBase, tokens: int
) -> tuple[str, float]:
    order = list(natural)
    parts: list[str] = []
    total = 0
    while total < tokens:
        rng.shuffle(order)
        chunk = " ".join(order)
        parts.append(chunk)
        total += _content_count(tokenizer, chunk)
    corpus = " ".join(parts)
    return corpus, len(corpus) / total


def cut_to(tokenizer: PreTrainedTokenizerBase, text: str, count: int) -> tuple[str, int]:
    ends = [end for _, end in tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]]
    if len(ends) < count:
        raise ValueError(f"The text has {len(ends)} tokens, fewer than the {count} asked for")
    keep = count - 1
    prefix = text[: ends[keep]]
    measured = _content_count(tokenizer, prefix)
    # A prefix can tokenize differently from the same span inside the longer text, so the cut is re-measured
    while measured > count and keep > 0:
        keep -= 1
        prefix = text[: ends[keep]]
        measured = _content_count(tokenizer, prefix)
    while measured < count and keep + 1 < len(ends):
        keep += 1
        prefix = text[: ends[keep]]
        measured = _content_count(tokenizer, prefix)
    return prefix, measured


def draw(rng: random.Random, block: str) -> str:
    low, high = rng.choice(BLOCKS[block])
    return chr(rng.randint(low, high))


def _word(rng: random.Random, block: str) -> str:
    if block == "combining":
        return "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") + draw(rng, block) for _ in range(rng.randint(1, 6)))
    if block == "emoji":
        return ZWJ.join(draw(rng, block) for _ in range(rng.randint(1, 3)))
    return "".join(draw(rng, block) for _ in range(rng.randint(1, 6)))


def _unicode(natural: Sequence[str], rng: random.Random) -> list[tuple[str, str, dict[str, Any]]]:
    out = []
    for block in BLOCKS:
        for index in range(PER_FAMILY):
            words = natural[rng.randrange(len(natural))].split()
            text = " ".join(_word(rng, block) if rng.random() < 0.5 else word for word in words)
            forms = ("NFC", "NFD") if block in BOTH_FORMS else (None,)
            for form in forms:
                sent = unicodedata.normalize(form, text) if form else text
                out.append(
                    (f"{block}-{index:02d}" + (f"-{form}" if form else ""), sent, {"block": block, "form": form})
                )
    return out


def _edge(natural: Sequence[str], limit: int) -> list[tuple[str, str, dict[str, Any]]]:
    letters = "".join(ch for ch in " ".join(natural) if ch.isalpha())
    fixed = [
        ("empty", ""),
        ("space", " "),
        ("newline", "\n"),
        ("tab", "\t"),
        ("one-char", "x"),
        ("long-word", letters[:LONG_WORD_CHARS]),
        ("repeat", "a" * limit),
    ]
    middle = len(natural[0]) // 2
    controls = [(f"control-{cp:02x}", natural[0][:middle] + chr(cp) + natural[0][middle:]) for cp in range(1, 0x20)]
    return [(name, text, {}) for name, text in [*fixed, *controls]]


def _special(tokenizer: PreTrainedTokenizerBase, natural: Sequence[str]) -> list[tuple[str, str, dict[str, Any]]]:
    out = []
    for index, token in enumerate(tokenizer.all_special_tokens):
        words = natural[index % len(natural)].split()
        middle = len(words) // 2
        out.append((f"{index:02d}-alone", token, {"token": token}))
        out.append((f"{index:02d}-inside", " ".join([*words[:middle], token, *words[middle:]]), {"token": token}))
    return out


def generate(tokenizer: PreTrainedTokenizerBase, limit: int, natural: Sequence[str], seed: int = SEED) -> list[Probe]:
    if not tokenizer.is_fast:
        raise ValueError("Length probes need a fast tokenizer for token offsets")
    if len(natural) < NATURAL:
        raise ValueError(f"Expected at least {NATURAL} natural strings, got {len(natural)}")
    rng = random.Random(seed)
    natural = list(natural[:NATURAL])
    specials = special_count(tokenizer)
    probes = [Probe(f"natural-{i:04d}", "natural", text) for i, text in enumerate(natural)]

    fits = limit - specials
    lengths = [1, 2, 8, fits - 1, fits, fits + 1, 2 * limit, 8 * limit]
    # The corpus holds twice the longest probe, so a sample starting in its first half always fits
    corpus, chars_per_token = _corpus(natural, rng, tokenizer, 2 * 8 * limit + 64)

    def span(start: int, tokens: int) -> str:
        begin = corpus.find(" ", start) + 1
        return corpus[begin : begin + int(2 * chars_per_token * tokens) + 200]

    starts = [rng.randrange(0, len(corpus) // 2) for _ in range(PER_FAMILY)]
    for target in lengths:
        for sample, start in enumerate(starts):
            text, measured = cut_to(tokenizer, span(start, target), target)
            meta = {"target": target, "content_tokens": measured, "special_tokens": specials, "limit": limit}
            probes.append(Probe(f"length-{target}-{sample:02d}", "length", text, meta))

    for name, text, meta in _unicode(natural, rng):
        probes.append(Probe(f"unicode-{name}", "unicode", text, meta))
    for name, text, meta in _edge(natural, limit):
        probes.append(Probe(f"edge-{name}", "edge", text, meta))
    for name, text, meta in _special(tokenizer, natural):
        probes.append(Probe(f"special-{name}", "special", text, meta))

    prefix_lengths = (8, 64, limit // 2)
    for group in range(PREFIX_GROUPS):
        k = prefix_lengths[group % len(prefix_lengths)]
        shared, measured = cut_to(tokenizer, span(rng.randrange(0, len(corpus) // 2), k), k)
        for member in range(PREFIX_SIZE):
            suffix = natural[(group * PREFIX_SIZE + member) % len(natural)]
            meta = {"group": group, "prefix_tokens": measured, "member": member}
            probes.append(Probe(f"prefix-{group:02d}-{member}", "prefix", f"{shared} {suffix}", meta))

    ids = [p.id for p in probes]
    if len(set(ids)) != len(ids):
        raise ValueError("Probe ids are not unique")
    return probes

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, TypeVar

T = TypeVar("T")
BUDGET = 200


class _BudgetSpent(Exception):
    pass


def _split(items: list[T], parts: int) -> list[list[T]]:
    size, extra = divmod(len(items), parts)
    chunks, start = [], 0
    for index in range(parts):
        end = start + size + (1 if index < extra else 0)
        chunks.append(items[start:end])
        start = end
    return chunks


def ddmin(
    items: Sequence[T], fails: Callable[[list[T]], bool], budget: int = BUDGET
) -> tuple[list[T], dict[str, Any]]:
    calls = 0

    def test(candidate: list[T]) -> bool:
        nonlocal calls
        if calls >= budget:
            raise _BudgetSpent
        calls += 1
        return fails(candidate)

    current = list(items)
    if not test(current):
        raise ValueError("The full input does not fail, so there is nothing to shrink")
    parts = 2
    try:
        # Zeller and Hildebrandt's ddmin (TSE 2002): subsets first, then complements, then finer splits
        while len(current) >= 2:
            chunks = _split(current, min(parts, len(current)))
            subset = next((chunk for chunk in chunks if test(chunk)), None)
            if subset is not None:
                current, parts = subset, 2
                continue
            complement = None
            if len(chunks) > 2:
                for index in range(len(chunks)):
                    candidate = [item for j, chunk in enumerate(chunks) if j != index for item in chunk]
                    if test(candidate):
                        complement = candidate
                        break
            if complement is not None:
                current, parts = complement, max(parts - 1, 2)
                continue
            if len(chunks) >= len(current):
                break
            parts = min(len(current), 2 * len(chunks))
    except _BudgetSpent:
        return current, {"calls": calls, "budget": budget, "minimal": False}
    return current, {"calls": calls, "budget": budget, "minimal": True}

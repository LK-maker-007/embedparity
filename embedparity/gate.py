from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

TAU = 0.9999
FLOOR_FRACTION = 0.001
L2_ALPHA = 0.05
S_THRESHOLD = 5e-4
FAMILY_SIZE = 13
LABELS = ("bad-visible", "bad-invisible", "ok", "excluded")


@dataclass(frozen=True)
class CaseOutcome:
    case: str
    label: str
    gross: bool
    d_case: int
    d_ref: int
    deviant: frozenset[int]
    visible: frozenset[int]
    l2_p_adjusted: float | None
    s_drop: float | None


@dataclass(frozen=True)
class GateVerdict:
    passed: bool
    failures: tuple[str, ...]


def floor_exceeded(d_ref: int, n_inputs: int) -> bool:
    return d_ref > FLOOR_FRACTION * n_inputs


def rule_l1(d_case: int, d_ref: int) -> bool:
    return d_case > d_ref


def rule_l2(p_adjusted: float) -> bool:
    return p_adjusted < L2_ALPHA


def rule_s(s_drop: float) -> bool:
    return s_drop >= S_THRESHOLD


def gate_g1(outcomes: Sequence[CaseOutcome]) -> GateVerdict:
    failures = []
    for outcome in outcomes:
        if outcome.label not in LABELS:
            raise ValueError(f"{outcome.case} has unknown label {outcome.label!r}")
        flagged = rule_l1(outcome.d_case, outcome.d_ref)
        if outcome.label == "bad-visible":
            if not flagged:
                failures.append(f"{outcome.case}: L1 missed a bad-visible case")
            # A gross case has no separable visibility set, so only the flag itself is required
            elif not outcome.gross and not outcome.deviant & outcome.visible:
                failures.append(f"{outcome.case}: L1's deviant inputs miss every input the mechanism reached")
        elif outcome.label == "ok":
            if outcome.l2_p_adjusted is None:
                raise ValueError(f"{outcome.case} is labelled ok but has no L2 p-value")
            if flagged:
                failures.append(f"{outcome.case}: L1 flagged an ok case")
            if rule_l2(outcome.l2_p_adjusted):
                failures.append(f"{outcome.case}: L2 flagged an ok case")
    return GateVerdict(passed=not failures, failures=tuple(failures))

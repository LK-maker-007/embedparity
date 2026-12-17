from __future__ import annotations

import pytest

from embedparity.core.gate import CaseOutcome, floor_exceeded, gate_g1, rule_l1, rule_l2, rule_s


def outcome(case: str, label: str, d_case: int = 0, **overrides) -> CaseOutcome:
    fields = {
        "case": case,
        "label": label,
        "gross": False,
        "d_case": d_case,
        "d_ref": 0,
        "deviant": frozenset(),
        "visible": frozenset(),
        "l2_p_adjusted": 0.8,
        "s_drop": 0.0,
    }
    fields.update(overrides)
    return CaseOutcome(**fields)


def test_floor_stops_at_eleven_of_10429() -> None:
    assert not floor_exceeded(10, 10429)
    assert floor_exceeded(11, 10429)


def test_rule_thresholds_match_section_seven() -> None:
    assert rule_l1(3, 2) and not rule_l1(2, 2)
    assert rule_l2(0.049) and not rule_l2(0.05)
    assert rule_s(5e-4) and not rule_s(4.9e-4)


def test_a_clean_calibration_passes() -> None:
    outcomes = [
        outcome("hit", "bad-visible", d_case=5, deviant=frozenset({1, 2}), visible=frozenset({2, 9})),
        outcome("gross", "bad-visible", d_case=900, gross=True),
        outcome("quiet", "ok"),
        outcome("hidden", "bad-invisible"),
        outcome("dropped", "excluded", d_case=40, l2_p_adjusted=None),
    ]

    assert gate_g1(outcomes).passed


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        (outcome("miss", "bad-visible", d_case=0, visible=frozenset({4})), "L1 missed"),
        (outcome("false-l1", "ok", d_case=1), "L1 flagged an ok case"),
        (outcome("false-l2", "ok", l2_p_adjusted=0.01), "L2 flagged an ok case"),
        (
            outcome("wrong-inputs", "bad-visible", d_case=2, deviant=frozenset({1}), visible=frozenset({5})),
            "miss every input",
        ),
    ],
)
def test_each_failure_is_reported_with_its_reason(case: CaseOutcome, reason: str) -> None:
    verdict = gate_g1([outcome("quiet", "ok"), case])

    assert not verdict.passed
    assert len(verdict.failures) == 1 and reason in verdict.failures[0] and case.case in verdict.failures[0]


def test_unknown_labels_and_missing_pvalues_are_refused() -> None:
    with pytest.raises(ValueError, match="unknown label"):
        gate_g1([outcome("x", "fine")])
    with pytest.raises(ValueError, match="no L2 p-value"):
        gate_g1([outcome("x", "ok", l2_p_adjusted=None)])

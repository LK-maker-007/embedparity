from __future__ import annotations

import json
from pathlib import Path

import pytest

import session.serve as serve


@pytest.mark.parametrize(
    ("report", "expected"),
    [
        ({"diagnosis": {"SciFact": {"verdict": "unexplained"}}}, "SciFact not reproduced"),
        ({"floor": {"d_ref": 11, "n": 10000}}, "floor 11 of 10000"),
        ({"floor": {"d_ref": 10, "n": 10000}}, None),
        ({"diagnosis": {"STS12": {"verdict": "unexplained"}}}, None),
        ({"diagnosis": {"SciFact": {"verdict": "explained by V1"}}}, None),
    ],
)
def test_excluded_reason_covers_only_design_15_and_the_floor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, report: dict, expected: str | None
) -> None:
    monkeypatch.setattr(serve, "_reference_dir", lambda key: tmp_path / key)
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "reproduce.json").write_text(json.dumps(report))
    reason = serve.excluded_reason("m")
    assert reason is None if expected is None else expected in reason
    assert serve.excluded_reason("absent") is None

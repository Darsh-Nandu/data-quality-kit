from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dqk import Contract, DQKDataset, DriftReport, DriftSeverity, compare_datasets


def compare(ref: pd.DataFrame, cur: pd.DataFrame, contract: str = "") -> DriftReport:
    rules = Contract.parse(contract)
    return compare_datasets(
        DQKDataset.from_dataframe(ref, contract=rules), DQKDataset.from_dataframe(cur)
    )


def test_finds_the_planted_changes(customers: pd.DataFrame, production: pd.DataFrame) -> None:
    report = compare(customers, production)
    levels = {r.column: r.severity for r in report.column_results}
    assert levels["monthly_spend"] == DriftSeverity.SEVERE
    assert levels["plan"] == DriftSeverity.SEVERE
    assert levels["satisfaction"] == DriftSeverity.MODERATE  # only its missing rate changed
    assert levels["age"] == levels["support_tickets"] == DriftSeverity.NONE
    assert set(report.skipped) == {"customer_id", "signup_date", "feedback"}
    assert report.schema_diff["removed"] == []  # the label is not known yet in production
    assert not report.passed


def test_large_samples_of_the_same_data_do_not_drift() -> None:
    r = np.random.default_rng(0)
    # A shift this small is significant with this many rows, and still does not matter.
    a = pd.DataFrame({"x": r.normal(0, 1, 100_000)})
    b = pd.DataFrame({"x": r.normal(0.03, 1, 100_000)})
    result = compare(a, b).column_results[0]
    assert result.p_value is not None
    assert result.p_value < 0.01
    assert result.severity == DriftSeverity.NONE


@pytest.mark.parametrize("seed", range(5))
def test_small_samples_are_not_noisy(seed: int) -> None:
    r = np.random.default_rng(seed)
    a, b = (pd.DataFrame({"x": r.normal(size=60), "c": r.choice(list("abc"), 60)}) for _ in "ab")
    assert compare(a, b).overall_severity == DriftSeverity.NONE


def test_type_change_and_removed_column_are_severe() -> None:
    a = pd.DataFrame({"x": range(50), "y": range(50)})
    b = pd.DataFrame({"x": ["low", "high"] * 25})
    report = compare(a, b)
    assert report.schema_diff["type_changed"] == {"x": {"from": "integer", "to": "string"}}
    assert report.schema_diff["removed"] == ["y"]
    assert report.overall_severity == DriftSeverity.SEVERE


def test_js_distance_is_between_0_and_1() -> None:
    a, b = pd.DataFrame({"c": ["a"] * 100}), pd.DataFrame({"c": ["b"] * 100})
    assert compare(a, b).column_results[0].js_distance == pytest.approx(1.0)
    assert compare(a, a).column_results[0].js_distance == pytest.approx(0.0)


def test_contract_rules_and_saving(
    customers: pd.DataFrame, production: pd.DataFrame, tmp_path: Path
) -> None:
    report = compare(customers, production, "drift: {ignore: [plan], fail_on: never}")
    assert report.passed
    assert "plan" in report.skipped
    report.save(tmp_path / "d.json")
    assert json.loads((tmp_path / "d.json").read_text())["passed"] is True
    report.save(tmp_path / "d.html")
    with pytest.raises(ValueError, match="Cannot save"):
        report.save(tmp_path / "d.txt")
    with pytest.raises(KeyError, match="nope"):
        compare_datasets(
            DQKDataset.from_dataframe(customers), DQKDataset.from_dataframe(production), ["nope"]
        )

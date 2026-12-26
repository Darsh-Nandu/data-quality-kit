from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from dqk import Contract, ContractError, DQKDataset


def codes(df: pd.DataFrame, text: str) -> set[str]:
    ds = DQKDataset.from_dataframe(df, contract=Contract.parse(text))
    return {i.code for i in ds.run_checks().issues if i.severity.value in ("fail", "warn")}


@pytest.mark.parametrize(
    ("rule", "code"),
    [
        ("age: {min: 30}", "out_of_range"),
        ("age: {max: 30}", "out_of_range"),
        ("age: {type: datetime}", "wrong_type"),
        ("plan: {allowed: [basic]}", "unexpected_value"),
        ("customer_id: {pattern: 'X.*'}", "pattern_mismatch"),
        ("plan: {unique: true}", "duplicate_key"),
        ("nope: {}", "missing_column"),
    ],
)
def test_each_rule_is_enforced(customers: pd.DataFrame, rule: str, code: str) -> None:
    assert code not in codes(customers, "")
    assert code in codes(customers, f"columns:\n  {rule}")


def test_max_missing(customers: pd.DataFrame) -> None:
    df = customers.copy()
    df.loc[:14, "age"] = None  # 1%
    assert "missing_values" in codes(df, "columns: {age: {max_missing: 0}}")
    assert "missing_values" not in codes(df, "columns: {age: {max_missing: 0.05}}")


def test_optional_column_may_be_absent(customers: pd.DataFrame) -> None:
    assert "missing_column" not in codes(customers, "columns: {nope: {required: false}}")


def test_draft_accepts_its_own_data(customers: pd.DataFrame) -> None:
    ds = DQKDataset.from_dataframe(customers)
    contract = Contract.infer(ds)
    assert Contract.parse(contract.to_yaml()) == contract
    report = DQKDataset.from_dataframe(customers, contract=contract).run_checks()
    assert report.passed, report.gate.reasons


def test_draft_rejects_faulty_data(customers: pd.DataFrame, faulty: pd.DataFrame) -> None:
    contract = Contract.infer(DQKDataset.from_dataframe(customers))
    assert not DQKDataset.from_dataframe(faulty, contract=contract).run_checks().passed


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("columns: {age: {typ: integer}}", "columns.age.typ: unknown setting"),
        ("columns: {age: {min: 5, max: 1}}", "larger than max"),
        ("columns: {age: {pattern: '('}}", "regular expression"),
        ("gate: {min_score: 200}", "gate.min_score"),
        ("- a\n- b", "mapping"),
        ("a: [", "not valid YAML"),
    ],
)
def test_mistakes_are_explained(text: str, message: str) -> None:
    with pytest.raises(ContractError, match=message.replace("(", r"\(")):
        Contract.parse(text)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("checks: {nope: false}", "Unknown check 'nope'"),
        ("checks: {distribution: {nope: 1}}", "no option 'nope'"),
    ],
)
def test_check_settings_are_validated(customers: pd.DataFrame, text: str, message: str) -> None:
    with pytest.raises(ContractError, match=message):
        codes(customers, text)


def test_checks_can_be_turned_off(customers: pd.DataFrame) -> None:
    ds = DQKDataset.from_dataframe(customers, contract=Contract.parse("checks: {validity: false}"))
    assert "validity" not in {r.check_name for r in ds.run_checks().results}


def test_accepted_issues_do_not_count(faulty: pd.DataFrame) -> None:
    base = DQKDataset.from_dataframe(faulty).run_checks()
    contract = Contract.parse("gate: {ignore: ['age.wrong_type', '*.duplicate_rows']}")
    report = DQKDataset.from_dataframe(faulty, contract=contract).run_checks()
    assert {i.code for i in report.waived} == {"wrong_type", "duplicate_rows"}
    assert report.n_issues == base.n_issues - 2
    assert report.score.breakdown["uniqueness"] == 100


def test_gate(faulty: pd.DataFrame, customers: pd.DataFrame) -> None:
    def passed(df: pd.DataFrame, gate: str) -> bool:
        rules = Contract.parse(f"gate: {gate}")
        return DQKDataset.from_dataframe(df, contract=rules).run_checks().passed

    assert not passed(faulty, "{}")
    assert passed(faulty, "{fail_on: never}")
    assert not passed(faulty, "{fail_on: never, min_score: 90}")
    assert passed(customers, "{fail_on: warn, min_score: 95}")


def test_plugin_from_a_contract(tmp_path: Path) -> None:
    from dqk.checks.registry import available_checks, load_plugins, unregister_check

    (tmp_path / "mine.py").write_text(
        "from dqk import BaseCheck, register_check\n"
        "@register_check\n"
        "class Mine(BaseCheck):\n"
        "    name = 'mine'\n"
        "    description = 'test'\n"
        "    def __init__(self, limit: int = 5) -> None:\n"
        "        self.limit = limit\n"
        "    def run(self, dataset):\n"
        "        if self.limit > 5:\n"
        "            raise RuntimeError('boom')\n"
        "        return self._empty_result()\n"
    )
    load_plugins(["mine.py"], base=tmp_path)
    try:
        assert "mine" in available_checks()
        df = pd.DataFrame({"x": [1, 2, 3]})
        assert DQKDataset.from_dataframe(df).run_checks(["mine"]).passed
        rules = Contract.parse("checks: {mine: {limit: 9}}")
        report = DQKDataset.from_dataframe(df, contract=rules).run_checks()
        assert not report.passed  # a crash is reported, and the other checks still ran
        assert [i.code for i in report.issues if i.severity.value == "fail"] == ["check_crashed"]
        assert len(report.results) == len(available_checks())
    finally:
        unregister_check("mine")
    with pytest.raises(ContractError, match="failed to load"):
        load_plugins(["gone.py"], base=tmp_path)

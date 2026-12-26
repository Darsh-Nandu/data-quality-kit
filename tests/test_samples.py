from __future__ import annotations

import pytest

from dqk import Contract, samples


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("customers", {("age", "wrong_type"), ("signup_date", "wrong_type")}),
        ("orders", {("unit_price", "out_of_range"), ("order_id", "duplicate_key")}),
        ("sensors", {("temperature", "outliers"), ("co2", "missing_values")}),
        ("reviews", {("sentiment", "conflicting_labels")}),
        ("hospitals", {("zip", "wrong_type"), ("city", "misspelling")}),
        ("flights", {("sched_dep_time", "missing_values"), ("sched_dep_time", "contradiction")}),
        ("bikes", set()),
    ],
)
def test_samples_show_what_they_promise(name: str, expected: set[tuple[str, str]]) -> None:
    report = samples.result(name)
    found = {
        (i["column"], i["code"])
        for r in report["results"]
        for i in r["issues"]
        if i["severity"] in ("warn", "fail")
    }
    assert expected <= found
    assert report["gate"]["passed"] is (name == "bikes")
    if name == "bikes":
        assert not found


@pytest.mark.parametrize(
    ("name", "changed"),
    [
        ("customers-later", {"country", "plan", "monthly_spend", "satisfaction"}),
        ("sensors-summer", {"temperature", "humidity"}),
        ("bikes-again", set()),
    ],
)
def test_pairs_show_what_they_promise(name: str, changed: set[str]) -> None:
    report = samples.result(name)
    assert {c["column"] for c in report["column_results"] if c["severity"] != "none"} == changed


def test_rules_are_valid_and_files_do_not_change() -> None:
    for sample in samples.SAMPLES.values():
        Contract.parse(sample.rules)
        assert sample.make().equals(sample.make())

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dqk import DQKDataset, samples
from dqk.scoring.scorer import QualityReport


@pytest.fixture(scope="module")
def report(faulty: pd.DataFrame) -> QualityReport:
    return DQKDataset.from_dataframe(faulty, source="train.csv").run_checks()


def test_finds_every_planted_fault(report: QualityReport) -> None:
    found = {(i.column, i.code) for i in report.issues}
    assert {
        ("age", "wrong_type"),
        ("signup_date", "wrong_type"),
        ("monthly_spend", "outliers"),
        ("idle_days", "placeholder_values"),
        ("satisfaction", "missing_values"),
        ("country", "inconsistent_spelling"),
        ("feedback", "empty_text"),
        ("exit_survey_sent", "label_leak"),
        (None, "duplicate_rows"),
    } <= found


def test_clean_data_has_no_warnings(customers: pd.DataFrame) -> None:
    report = DQKDataset.from_dataframe(customers).run_checks()
    assert [i.message for i in report.issues if i.severity.value in ("warn", "fail")] == []
    assert report.score.grade == "A"


def test_a_failed_check_keeps_the_score_below_60(report: QualityReport) -> None:
    assert report.failed_checks()
    assert report.score.overall < 60


def test_the_score_follows_the_damage(customers: pd.DataFrame) -> None:
    def score(share: float, columns: list[str]) -> float:
        df = customers.copy()
        for n, col in enumerate(columns):
            df.loc[df.sample(frac=share, random_state=n).index, col] = None
        return DQKDataset.from_dataframe(df).run_checks().score.overall

    by_share = [score(s, ["age"]) for s in (0, 0.06, 0.2, 0.4, 0.6, 0.9)]
    assert by_share == sorted(set(by_share), reverse=True)  # every step is lower than the last
    by_columns = [score(0.6, ["age", "plan", "country"][:n]) for n in (1, 2, 3)]
    assert by_columns == sorted(set(by_columns), reverse=True)


def test_samples_do_not_all_score_the_same() -> None:
    scores = {n: samples.result(n)["score"]["overall"] for n in samples.SAMPLES}
    assert len(set(scores.values())) == len(scores)
    assert max(scores.values()) - min(scores.values()) > 50


def test_samples_point_at_the_right_rows(report: QualityReport, faulty: pd.DataFrame) -> None:
    issue = next(i for i in report.issues if i.code == "wrong_type" and i.column == "age")
    assert issue.samples
    for s in issue.samples:
        assert faulty["age"].iloc[s.row] == "not given"


def test_fault_map_counts_match(report: QualityReport, faulty: pd.DataFrame) -> None:
    fault_map = report.fault_map
    assert fault_map is not None
    assert fault_map.edges[0] == 0
    assert fault_map.edges[-1] == len(faulty)
    assert sum(fault_map.columns["age"]["invalid"]) == (faulty["age"] == "not given").sum()
    assert sum(fault_map.rows["duplicate"]) == faulty.duplicated().sum()


@pytest.mark.parametrize("n", [1, 2, 95, 96, 97, 1000])
def test_fault_map_for_any_length(n: int) -> None:
    report = DQKDataset.from_dataframe(pd.DataFrame({"x": [None] * n, "y": range(n)})).run_checks()
    assert report.fault_map is not None
    assert sum(report.fault_map.columns["x"]["missing"]) == n


def test_html_is_self_contained_and_escaped(tmp_path: Path) -> None:
    attack = "</script><script>alert(1)</script>"
    df = pd.DataFrame({attack: ["a", "b"] * 20, "x": [attack, "ok"] * 20})
    path = tmp_path / "sub" / "r.html"
    DQKDataset.from_dataframe(df, source=attack).run_checks().save(path)
    page = path.read_text(encoding="utf-8")
    assert attack not in page
    assert not re.search(r"""(src|href)=["']https?://""", page.split("dqk-boot")[0])
    assert "<script src" not in page
    boot = re.search(r'id="dqk-boot" type="application/json">(.*?)</script>', page, re.DOTALL)
    assert boot is not None
    assert json.loads(boot[1])["report"]["dataset_source"] == attack


def test_json_and_markdown(report: QualityReport, tmp_path: Path) -> None:
    report.save(tmp_path / "r.json")
    data = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert data["score"]["grade"] == report.score.grade
    report.save(tmp_path / "r.md")
    text = (tmp_path / "r.md").read_text(encoding="utf-8")
    assert "Blocked" in text
    assert "| 🔴 |" in text
    with pytest.raises(ValueError, match="Cannot save"):
        report.save(tmp_path / "r.pdf")


def test_values_can_be_left_out(faulty: pd.DataFrame, tmp_path: Path) -> None:
    df = faulty.copy()
    df["age"] = df["age"].replace("not given", "SECRET-VALUE")
    df.loc[5, "country"] = "SECRET-PLACE"
    df.loc[9, "monthly_spend"] = 987654321.5
    report = DQKDataset.from_dataframe(df).run_checks()
    assert "SECRET" in report.to_json()
    shared = report.without_samples()
    assert "SECRET" not in shared.to_json()
    assert "98765432" not in shared.to_json()
    assert [i.code for i in shared.issues] == [i.code for i in report.issues]
    assert "SECRET" in report.to_json()  # the original is untouched


def test_notebook_view_is_escaped() -> None:
    df = pd.DataFrame({"<b>x": [None, 1] * 20})
    assert "<b>x" not in DQKDataset.from_dataframe(df).run_checks()._repr_html_()


@pytest.mark.parametrize(
    "df",
    [
        pd.DataFrame(),
        pd.DataFrame({"x": []}),
        pd.DataFrame({"x": [None, None]}),
        pd.DataFrame({"x": [np.inf, -np.inf, 1.0]}),
        pd.DataFrame({"x": [{"a": 1}, {"b": 2}]}),
        pd.DataFrame({"x": [[1, 2], [3]]}),
        pd.DataFrame({1: [1, 2], 2: ["a", "b"]}),
        pd.DataFrame({"x": pd.Categorical(["a", None, "b"])}),
        pd.DataFrame({"x": pd.array([1, None, 3], dtype="Int64")}),
        pd.DataFrame({"x": pd.date_range("2024", periods=3, tz="Asia/Kolkata")}),
        pd.DataFrame({"x": pd.to_timedelta([1, 2, 3], unit="h")}),
        pd.DataFrame({"x": [1, "a", None, 2.5, True]}),
        pd.DataFrame({"x": [1, 2, 3]}, index=[7, 7, 7]),
    ],
    ids=str,
)
def test_strange_data_does_not_crash(df: pd.DataFrame, tmp_path: Path) -> None:
    report = DQKDataset.from_dataframe(df).run_checks()
    assert not [i.message for i in report.issues if i.code == "check_crashed"]
    report.save(tmp_path / "r.html")
    json.loads(report.to_json(), parse_constant=lambda c: pytest.fail(f"{c} is not valid JSON"))

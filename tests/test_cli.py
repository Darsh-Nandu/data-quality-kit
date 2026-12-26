from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner, Result

from dqk import __version__
from dqk.cli import app
from dqk.history import History


def dqk(*args: str) -> Result:
    return CliRunner().invoke(app, [str(a) for a in args], env={"COLUMNS": "200"})


@pytest.fixture
def files(
    tmp_path: Path, customers: pd.DataFrame, faulty: pd.DataFrame, production: pd.DataFrame
) -> Path:
    customers.to_csv(tmp_path / "good.csv", index=False)
    faulty.to_csv(tmp_path / "bad.csv", index=False)
    production.to_csv(tmp_path / "new.csv", index=False)
    return tmp_path


def test_exit_codes(files: Path) -> None:
    assert dqk("check", "good.csv").exit_code == 0
    assert dqk("check", "bad.csv").exit_code == 1
    assert dqk("check", "bad.csv", "--fail-on", "never").exit_code == 0
    assert dqk("check", "bad.csv", "--fail-on", "never", "--min-score", "90").exit_code == 1
    assert dqk("compare", "good.csv", "good.csv").exit_code == 0
    assert dqk("compare", "good.csv", "new.csv").exit_code == 1


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["check", "nope.csv"], "File not found"),
        (["check", "good.csv", "--checks", "foo"], "Unknown check 'foo'"),
        (["check", "good.csv", "--label", "foo"], "No column named 'foo'"),
        (["check", "good.csv", "--contract", "nope.yaml"], "Cannot read the contract"),
        (["check", "good.csv", "--min-score", "500"], "less than or equal to 100"),
        (["check", "good.csv", "-o", "r.pdf"], "Cannot save"),
        (["compare", "good.csv", "new.csv", "-c", "foo"], "Column 'foo'"),
        (["schema", "a.xyz"], "Cannot tell"),
    ],
)
def test_usage_errors_exit_with_2(files: Path, args: list[str], message: str) -> None:
    result = dqk(*args)
    assert result.exit_code == 2
    assert message in result.output
    assert "Traceback" not in result.output


def test_contract_workflow(files: Path) -> None:
    assert dqk("init", "good.csv").exit_code == 0
    assert dqk("init", "good.csv").exit_code == 2  # does not overwrite
    assert dqk("init", "good.csv", "--force").exit_code == 0
    result = dqk("check", "good.csv")
    assert "Using contract dqk.yaml" in result.output
    assert result.exit_code == 0
    assert dqk("check", "bad.csv").exit_code == 1


def test_outputs_and_history(files: Path) -> None:
    dqk("check", "bad.csv", "-o", "r.html", "-o", "r.json", "-o", "r.md", "--track")
    assert all((files / f"r.{kind}").exists() for kind in ("html", "json", "md"))
    assert [r["dataset"] for r in History().list()] == ["bad.csv"]
    dqk("check", "bad.csv", "--hide-values", "-o", "h.json")
    hidden = json.loads((files / "h.json").read_text(encoding="utf-8"))
    assert "not given" not in json.dumps(hidden)


def test_sample(tmp_path: Path) -> None:
    assert "orders" in dqk("sample").output
    assert dqk("sample", "orders").exit_code == 0
    assert dqk("sample", "orders").exit_code == 2  # does not overwrite
    assert dqk("sample", "nope").exit_code == 2
    assert dqk("check", "orders.csv").exit_code == 0


def test_other_commands(files: Path) -> None:
    assert dqk("--version").output.strip() == __version__
    assert "churned" in dqk("schema", "good.csv").output
    assert "completeness" in dqk("list-checks").output
    assert "monthly_spend" in dqk("compare", "good.csv", "new.csv", "-o", "d.html").output

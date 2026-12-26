"""A training pipeline with quality gates: check, clean, check again, train, then watch production.

Run it with: python examples/churn/pipeline.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from make_data import main as make_data
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from dqk import Contract, DQKDataset, QualityReport, compare_datasets

HERE = Path(__file__).parent
DATA, OUT = HERE / "data", HERE / "out"
NUMERIC = ["age", "monthly_spend", "support_tickets", "idle_days", "satisfaction"]
CATEGORICAL = ["country", "plan"]


def gate(name: str, df: pd.DataFrame, contract: Contract) -> QualityReport:
    report = DQKDataset.from_dataframe(df, source=name, contract=contract).run_checks()
    report.save(OUT / f"{Path(name).stem}.html")
    verdict = "passed" if report.passed else "BLOCKED"
    print(f"\n{name}: {verdict}, {report.score.overall:g}/100")
    for issue in report.issues:
        if issue.severity.value in ("fail", "warn"):
            print(f"  {issue.severity.value:4}  {issue.message}")
    return report


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Each step answers one finding in the first report."""
    df = raw.drop_duplicates().copy()  # duplicate_rows
    df = df.drop(columns="exit_survey_sent")  # label_leak
    df["age"] = pd.to_numeric(df["age"], errors="coerce")  # wrong_type
    df["signup_date"] = pd.to_datetime(df["signup_date"], errors="coerce")  # wrong_type
    df["country"] = df["country"].str.strip().str.title()  # inconsistent_spelling
    cents = df["monthly_spend"] > 500  # out_of_range: spend sent in cents
    df.loc[cents, "monthly_spend"] /= 100
    df["idle_days"] = df["idle_days"].mask(df["idle_days"] == -999)  # placeholder_values
    df["feedback"] = df["feedback"].replace(r"^\s*$", pd.NA, regex=True)  # empty_text
    # The survey gap and the broken import cannot be repaired, so those rows are left out.
    return df.dropna(subset=["age", "signup_date", "satisfaction"])


def train(df: pd.DataFrame, extra: list[str] | None = None) -> object:
    numeric = NUMERIC + (extra or [])
    x = df[numeric + CATEGORICAL].copy()
    for col in numeric:
        x[col] = pd.to_numeric(x[col], errors="coerce")
    features = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        (OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    )
    return make_pipeline(features, LogisticRegression(max_iter=1000)).fit(x, df["churned"])


def main() -> None:
    make_data(DATA)
    OUT.mkdir(exist_ok=True)
    contract = Contract.load(HERE / "dqk.yaml")
    raw, holdout = pd.read_csv(DATA / "train.csv"), pd.read_csv(DATA / "holdout.csv")

    gate("train.csv", raw, contract)
    good = clean(raw)
    if not gate("train_clean.csv", good, contract).passed:
        raise SystemExit("The cleaned data is still not good enough to train on.")

    # What the gate is worth: score both models on customers neither has seen. When a prediction
    # is made nobody has left yet, so no exit survey has been sent.
    holdout["exit_survey_sent"] = 0
    without = train(raw, extra=["exit_survey_sent"]).predict_proba(holdout)[:, 1]
    with_gate = train(good).predict_proba(holdout)[:, 1]
    print("\nAUC on 2,000 new customers")
    print(f"  trained on the raw file    {roc_auc_score(holdout['churned'], without):.3f}")
    print(f"  trained after the gate     {roc_auc_score(holdout['churned'], with_gate):.3f}")

    production = pd.read_csv(DATA / "production.csv")
    drift = compare_datasets(
        DQKDataset.from_dataframe(good, source="train_clean.csv", contract=contract),
        DQKDataset.from_dataframe(production, source="production.csv", contract=contract),
    )
    drift.save(OUT / "drift.html")
    print(f"\nproduction.csv: {drift.overall_severity.value} drift")
    for col in drift.drifted_columns:
        print(f"  {col.severity.value:8}  {col.column}: {col.note}")
    print(f"\nReports are in {OUT}")


if __name__ == "__main__":
    main()

"""Make the example data: a churn training set with planted faults, and a later production batch.

The data is synthetic. Every fault below is one that happens in real pipelines, and each is planted
on purpose, so you can check that the tool finds it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
COUNTRIES = ["India", "Singapore", "Germany", "Brazil"]
PLANS = ["basic", "plus", "pro"]
FEEDBACK = [
    "The app is quick and easy to use every day",
    "Support took three days to answer my question",
    "I like the reports but the price keeps going up",
    "Exporting my data was harder than it should be",
    "Works well on my phone and on my laptop",
    "Too many emails and I cannot turn them off",
    "Setup was simple and the team was friendly",
    "It crashed twice while I was in a meeting",
]


def clean_customers(
    n: int, seed: int, first_id: int = 1, start: str = "2025-01-01"
) -> pd.DataFrame:
    """Customers whose churn really depends on satisfaction, support tickets and activity."""
    r = np.random.default_rng(seed)
    satisfaction = r.choice([1, 2, 3, 4, 5], n, p=[0.07, 0.13, 0.25, 0.33, 0.22])
    tickets = r.poisson(1.6, n)
    idle_days = np.minimum(r.gamma(1.8, 7, n), 89).round().astype(int)
    plan = r.choice(PLANS, n, p=[0.5, 0.35, 0.15])
    base = pd.Series(plan).map({"basic": 12.0, "plus": 29.0, "pro": 79.0}).to_numpy()
    logit = -2.3 - 0.75 * (satisfaction - 3.5) + 0.35 * tickets + 0.045 * idle_days
    names = r.integers(0, len(FEEDBACK), n)
    return pd.DataFrame(
        {
            "customer_id": [f"C{first_id + i:06d}" for i in range(n)],
            "signup_date": (
                pd.Timestamp(start) + pd.to_timedelta(np.sort(r.integers(0, 300, n)), unit="D")
            ).strftime("%Y-%m-%d"),
            "age": r.normal(39, 11, n).clip(18, 80).round().astype(int),
            "country": r.choice(COUNTRIES, n, p=[0.45, 0.2, 0.2, 0.15]),
            "plan": plan,
            "monthly_spend": (base * r.lognormal(0, 0.18, n)).round(2),
            "support_tickets": tickets,
            "idle_days": idle_days,
            "satisfaction": satisfaction,
            "feedback": [f"{FEEDBACK[k]}, order {i}" for i, k in enumerate(names)],
            "churned": (r.random(n) < 1 / (1 + np.exp(-logit))).astype(int),
        }
    )


def plant_faults(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    n = len(df)
    df = df.copy()

    # One broken import: ages arrive as text and dates in a format nobody can read.
    batch = slice(int(n * 0.30), int(n * 0.38))
    df["age"] = df["age"].astype(object)
    df.iloc[batch, df.columns.get_loc("age")] = "not given"
    half = slice(int(n * 0.30), int(n * 0.34))
    df.iloc[half, df.columns.get_loc("signup_date")] = "0000-00-00"

    # A partner system reports spend in cents.
    cents = slice(int(n * 0.62), int(n * 0.645))
    col = df.columns.get_loc("monthly_spend")
    df.iloc[cents, col] = (df.iloc[cents, col] * 100).round(2)

    # -999 stands for "never logged in".
    df.loc[r.random(n) < 0.03, "idle_days"] = -999
    # The satisfaction survey was switched off for a while.
    df["satisfaction"] = df["satisfaction"].astype(float)
    df.iloc[int(n * 0.78) : int(n * 0.90), df.columns.get_loc("satisfaction")] = np.nan
    # Free-typed country names.
    typed = (df["country"] == "India") & (r.random(n) < 0.12)
    df.loc[typed, "country"] = r.choice(["india", "INDIA", "India "], int(typed.sum()))
    # Blank feedback.
    df.loc[r.random(n) < 0.04, "feedback"] = "  "
    # Written after a customer leaves, so it gives the answer away.
    df.insert(len(df.columns) - 1, "exit_survey_sent", df["churned"])
    # A retried job appended the same rows twice.
    return pd.concat([df, df.iloc[int(n * 0.50) : int(n * 0.53)]], ignore_index=True)


def production_batch(n: int, seed: int) -> pd.DataFrame:
    """Three months later: prices went up, a new plan launched and Brazil grew."""
    r = np.random.default_rng(seed)
    df = clean_customers(n, seed, first_id=500_001, start="2026-01-01")
    df["monthly_spend"] = (df["monthly_spend"] * 1.35).round(2)
    df.loc[r.random(n) < 0.14, "plan"] = "team"
    df.loc[r.random(n) < 0.30, "country"] = "Brazil"
    df["satisfaction"] = df["satisfaction"].mask(r.random(n) < 0.09)
    df["exit_survey_sent"] = 0
    return df.drop(columns="churned")


def main(folder: Path = HERE / "data") -> None:
    folder.mkdir(exist_ok=True)
    plant_faults(clean_customers(3000, seed=7), seed=8).to_csv(folder / "train.csv", index=False)
    production_batch(1500, seed=9).to_csv(folder / "production.csv", index=False)
    clean_customers(2000, seed=10, first_id=900_001).to_csv(folder / "holdout.csv", index=False)


if __name__ == "__main__":
    main()

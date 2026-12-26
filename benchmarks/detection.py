"""How many planted faults does DataQualityKit find, and how often does it cry wolf?

Each trial makes clean data, plants one fault in one column and checks both versions. A fault counts
as found when a warning or failure names the right column and was not already there on the clean
data. Any warning or failure on clean data is a false alarm.

    python benchmarks/detection.py            # prints a table
    python benchmarks/detection.py --json x   # also saves the counts

It only uses calls that exist in every release, so it can also be run against v0.1.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

# Loaded by path, because older releases do not have this module.
_spec = importlib.util.spec_from_file_location(
    "dqk_samples", Path(__file__).parents[1] / "dqk" / "samples.py"
)
assert _spec is not None and _spec.loader is not None
_samples = importlib.util.module_from_spec(_spec)
sys.modules["dqk_samples"] = _samples
_spec.loader.exec_module(_samples)
clean_customers = _samples.clean_customers

from dqk.core.dataset import DQKDataset  # noqa: E402

Rng = np.random.Generator
Fault = Callable[[pd.DataFrame, Rng, float], pd.DataFrame]

LIGHT = 0.005  # half a percent of rows: easy for a person to miss


def _some(df: pd.DataFrame, r: Rng, share: float) -> np.ndarray:
    return r.choice(len(df), max(1, int(len(df) * share)), replace=False)


def _put(col: str, value: object) -> Fault:
    def plant(df: pd.DataFrame, r: Rng, share: float) -> pd.DataFrame:
        df[col] = df[col].astype(object)
        df.loc[_some(df, r, share), col] = value
        return df

    return plant


def _scale(col: str, by: float) -> Fault:
    def plant(df: pd.DataFrame, r: Rng, share: float) -> pd.DataFrame:
        df[col] = df[col].astype(float)
        df.loc[_some(df, r, share), col] *= by
        return df

    return plant


def _repeat_rows(df: pd.DataFrame, r: Rng, share: float) -> pd.DataFrame:
    return pd.concat([df, df.iloc[_some(df, r, share)]], ignore_index=True)


def _reuse_ids(df: pd.DataFrame, r: Rng, share: float) -> pd.DataFrame:
    rows = _some(df, r, share)
    df.loc[rows, "customer_id"] = df.loc[(rows + 1) % len(df), "customer_id"].to_numpy()
    return df


def _shout(df: pd.DataFrame, r: Rng, share: float) -> pd.DataFrame:
    rows = _some(df, r, share)
    df.loc[rows, "country"] = df.loc[rows, "country"].str.upper()
    return df


# name: (column to blame, typical share of rows, how to plant it)
FAULTS: dict[str, tuple[str | None, float, Fault]] = {
    "text in a number column": ("age", 0.05, _put("age", "not given")),
    "unreadable dates": ("signup_date", 0.05, _put("signup_date", "0000-00-00")),
    "missing values": ("satisfaction", 0.10, _put("satisfaction", np.nan)),
    "-999 as missing": ("idle_days", 0.03, _put("idle_days", -999)),
    "'?' as missing": ("plan", 0.03, _put("plan", "?")),
    "wrong unit (100x)": ("monthly_spend", 0.02, _scale("monthly_spend", 100)),
    "wrong unit (3x)": ("monthly_spend", 0.02, _scale("monthly_spend", 3)),
    "inconsistent spelling": ("country", 0.05, _shout),
    "repeated rows": (None, 0.03, _repeat_rows),
    "reused IDs": ("customer_id", 0.03, _reuse_ids),
    "blank text": ("feedback", 0.04, _put("feedback", "   ")),
    "missing labels": ("churned", 0.03, _put("churned", np.nan)),
}


def alarms(df: pd.DataFrame, folder: Path) -> set[tuple[str | None, str]]:
    """Serious issues as (column, first words), after a trip through CSV like real data."""
    path = folder / "trial.csv"
    df.to_csv(path, index=False)
    report = DQKDataset.from_csv(path).run_checks(label_col="churned")
    return {
        (i.column, r.check_name + getattr(i, "code", "") or i.message[:40])
        for r in report.results
        for i in r.issues
        if i.severity.value in ("warn", "fail")
    }


def run(trials: int, rows: int, folder: Path) -> dict[str, object]:
    found = {name: {"typical": 0, "light": 0} for name in FAULTS}
    false_alarms = 0
    for seed in range(trials):
        clean = clean_customers(rows, seed=1000 + seed)
        before = alarms(clean, folder)
        false_alarms += len(before)
        for k, (name, (column, typical, plant)) in enumerate(FAULTS.items()):
            for level, share in (("typical", typical), ("light", LIGHT)):
                faulty = plant(clean.copy(), np.random.default_rng([seed, k]), share)
                new = alarms(faulty, folder) - before
                found[name][level] += any(col == column for col, _ in new)
    return {"trials": trials, "rows": rows, "found": found, "false_alarms": false_alarms}


if __name__ == "__main__":
    import tempfile

    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--rows", type=int, default=2000)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    with tempfile.TemporaryDirectory() as tmp:
        result = run(args.trials, args.rows, Path(tmp))
    print(f"{'found, out of ' + str(args.trials):28} typical  light")
    totals = {"typical": 0, "light": 0}
    for name, n in result["found"].items():
        print(f"{name:28} {n['typical']:7}  {n['light']:5}")
        totals = {level: totals[level] + n[level] for level in totals}
    label = f"total of {args.trials * len(FAULTS)}"
    print(f"{label:28} {totals['typical']:7}  {totals['light']:5}")
    print(f"\nfalse alarms per clean file: {result['false_alarms'] / args.trials:.1f}")
    if args.json:
        args.json.write_text(json.dumps(result, indent=2) + "\n")

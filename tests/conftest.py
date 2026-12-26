from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "examples" / "churn"))
from make_data import clean_customers, plant_faults, production_batch


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the user's own history and contract out of the tests, and the tests out of theirs."""
    monkeypatch.setenv("DQK_HOME", str(tmp_path / "dqk-home"))
    monkeypatch.chdir(tmp_path)


@pytest.fixture(scope="session")
def customers() -> pd.DataFrame:
    return clean_customers(1500, seed=1)


@pytest.fixture(scope="session")
def faulty() -> pd.DataFrame:
    return plant_faults(clean_customers(1500, seed=1), seed=2)


@pytest.fixture(scope="session")
def production() -> pd.DataFrame:
    return production_batch(800, seed=3)

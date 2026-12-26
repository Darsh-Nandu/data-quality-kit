from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dqk import DQKDataset


def extreme(values: np.ndarray) -> list[int]:
    report = DQKDataset.from_dataframe(pd.DataFrame({"x": values})).run_checks(["distribution"])
    faults = [f for r in report.results for f in r.faults if f.kind == "outlier"]
    return [int(i) for f in faults for i in np.flatnonzero(f.mask)]


@pytest.mark.parametrize("seed", range(5))
def test_long_tails_are_not_errors(seed: int) -> None:
    r = np.random.default_rng(seed)
    assert extreme(r.lognormal(3, 1.5, 3000)) == []  # incomes
    assert extreme(np.r_[r.normal(200, 4, 300), r.uniform(205, 235, 40)]) == []  # two groups


def test_values_that_stand_apart_are() -> None:
    latitudes = np.random.default_rng(0).normal(41.9, 0.08, 1000)
    latitudes[[3, 40, 700]] = [73.9, 97.9, -12.0]
    assert extreme(latitudes) == [3, 40, 700]


def test_everything_beyond_the_gap_is_reported() -> None:
    prices = np.random.default_rng(0).lognormal(3, 0.4, 1000)
    prices[:30] *= 100  # sent in cents
    assert extreme(prices) == list(range(30))

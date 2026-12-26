from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dqk import Contract, DQKDataset
from dqk.checks.base import CheckResult
from dqk.checks.consistency import ConsistencyCheck, find_misspellings


def check(df: pd.DataFrame, contract: Contract | None = None) -> CheckResult:
    return ConsistencyCheck().run(DQKDataset.from_dataframe(df, contract=contract))


def rows(result: CheckResult, code: str, column: str) -> list[int]:
    for fault in result.faults:
        if (fault.code, fault.column) == (code, column):
            return [int(i) for i in np.flatnonzero(fault.mask)]
    return []


@pytest.fixture
def shops() -> pd.DataFrame:
    """Forty shops with thirty rows each. The shop decides the city."""
    r = np.random.default_rng(0)
    towns = ["Birmingham", "Montgomery", "Huntsville", "Tuscaloosa", "Mobile", "Auburn", "Dothan"]
    shop = r.permutation(np.repeat(np.arange(40), 30))
    return pd.DataFrame({"shop": [f"S{n:02d}" for n in shop], "city": [towns[n % 7] for n in shop]})


def test_clean_data_is_left_alone(shops: pd.DataFrame) -> None:
    assert check(shops).issues == []


def test_misspellings(shops: pd.DataFrame) -> None:
    shops.loc[[5, 9], "city"] = ["Birminghxm", "Tuscalosa"]
    assert rows(check(shops), "misspelling", "city") == [5, 9]


@pytest.mark.parametrize(
    ("odd", "common"),
    [
        ("Cortland", "Portland"),  # another place
        ("Model 4", "Model 3"),  # another number
        ("Taxman Brewing", "SanTan Brewing"),  # another word
        ("Iowa", "Ohio"),  # too short to tell
    ],
)
def test_names_that_only_look_alike(odd: str, common: str) -> None:
    assert find_misspellings(pd.Series({common: 100, odd: 1})) == {}


def test_allowed_values_are_never_misspelled(shops: pd.DataFrame) -> None:
    shops.loc[5, "city"] = "Birminghxm"
    contract = Contract.parse("columns: {city: {allowed: [Birmingham, Birminghxm]}}")
    assert rows(check(shops, contract), "misspelling", "city") == []


def test_contradictions(shops: pd.DataFrame) -> None:
    wrong = [3, 50, 400, 900]
    for row in wrong:
        shops.loc[row, "city"] = "Mobile" if shops.loc[row, "city"] != "Mobile" else "Auburn"
    assert rows(check(shops), "contradiction", "city") == wrong


def test_an_exception_that_keeps_coming_back_is_real(shops: pd.DataFrame) -> None:
    moved = shops.index[shops["shop"] == "S01"][:6]
    shops.loc[moved, "city"] = "Mobile"
    assert rows(check(shops), "contradiction", "city") == []


def test_a_cell_is_reported_once(shops: pd.DataFrame) -> None:
    shops.loc[[1, 2, 3, 4], "city"] = shops.loc[[1, 2, 3, 4], "city"].str.replace(
        "e|u|o", "x", n=1, regex=True
    )
    result = check(shops)
    marked = [i for f in result.faults if f.column == "city" for i in np.flatnonzero(f.mask)]
    assert len(marked) == len(set(marked)) > 0


def test_units() -> None:
    same = pd.DataFrame({"size": [f"{n} oz" for n in range(100)]})
    assert [i.code for i in check(same).issues] == ["number_as_text"]
    mixed = pd.DataFrame({"size": ["12 oz"] * 90 + ["350 ml"] * 10})
    assert rows(check(mixed), "mixed_units", "size") == list(range(90, 100))


def test_formats() -> None:
    times = [f"{h}:{m:02d} p.m." for h in range(1, 10) for m in range(30)]
    df = pd.DataFrame({"time": [*times, "12/02/2011 6:55 a.m.", "noon"]})
    assert rows(check(df), "odd_format", "time") == [270, 271]


def test_garbled_text(shops: pd.DataFrame) -> None:
    shops.loc[7, "city"] = "M\u00c3\u00bcnchen"
    assert rows(check(shops), "garbled_text", "city") == [7]


def test_codes_are_not_extreme() -> None:
    zips = pd.DataFrame({"area": [35000 + n % 50 for n in range(500)] + [99501, 99502]})
    assert not DQKDataset.from_dataframe(zips).run_checks(["distribution"]).issues

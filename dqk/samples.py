"""Sample files to try the tool with. All of them are synthetic.

Every fault is planted on purpose, and each one is something that happens in real pipelines. The
same seeds always give the same files.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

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


def _pick(r: np.random.Generator, n: int, share: float) -> npt.NDArray[np.int64]:
    return r.choice(n, int(n * share), replace=False)


def _days(r: np.random.Generator, n: int, start: str, days: int) -> pd.Series:
    offsets = pd.to_timedelta(np.sort(r.integers(0, days, n)), unit="D")
    return pd.Series(pd.Timestamp(start) + offsets).dt.strftime("%Y-%m-%d")


def _orders() -> pd.DataFrame:
    r = np.random.default_rng(21)
    n = 2400
    prices = {"Desk lamp": 34.0, "Notebook": 6.5, "Backpack": 58.0, "Water bottle": 18.0}
    product = r.choice(list(prices), n, p=[0.2, 0.4, 0.15, 0.25])
    price = pd.Series(product).map(prices).to_numpy() * r.normal(1, 0.05, n)
    df = pd.DataFrame(
        {
            "order_id": [f"A-{100_000 + i}" for i in range(n)],
            "ordered_at": _days(r, n, "2026-03-01", 60),
            "country": r.choice(["Germany", "France", "Spain", "Italy"], n, p=[0.4, 0.3, 0.2, 0.1]),
            "product": product,
            "quantity": r.choice([1, 2, 3, 4], n, p=[0.6, 0.25, 0.1, 0.05]),
            "unit_price": price.round(2),
            "delivery_days": r.poisson(3, n) + 1,
            "payment": r.choice(["card", "paypal", "invoice"], n, p=[0.6, 0.3, 0.1]),
        }
    )
    # One shop sent prices in cents for a few days.
    df.loc[1100:1189, "unit_price"] = (df.loc[1100:1189, "unit_price"] * 100).round(2)
    # The order counter was reset, so numbers were handed out twice.
    df.loc[1700:1759, "order_id"] = df.loc[1600:1659, "order_id"].to_numpy()
    # Returns were booked as negative orders.
    df.loc[_pick(r, n, 0.02), "quantity"] = -1
    # Delivery tracking was down for three weeks.
    df["delivery_days"] = df["delivery_days"].astype(float)
    df.loc[300:760, "delivery_days"] = np.nan
    # Country typed by hand.
    hand = _pick(r, n, 0.05)
    df.loc[hand, "country"] = df.loc[hand, "country"].str.lower()
    df.loc[_pick(r, n, 0.03), "payment"] = "?"
    return df


def _sensors(
    n: int = 2000, seed: int = 31, start: str = "2026-01-05", warm: float = 0
) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    hour = np.arange(n) / 4 % 24
    day = np.exp(-(((hour - 14) / 4) ** 2))
    return pd.DataFrame(
        {
            "recorded_at": pd.date_range(start, periods=n, freq="15min").strftime("%Y-%m-%d %H:%M"),
            "room": r.choice(["Lobby", "Office 1", "Office 2", "Kitchen"], n),
            "temperature": (20 + warm + 2.2 * day + r.normal(0, 0.6, n)).round(1),
            "humidity": (42 + warm * 2 + r.normal(0, 4, n)).round(1),
            "co2": (480 + 380 * day + r.normal(0, 40, n)).round().astype(int),
            "battery": (97 - np.arange(n) / n * 22 + r.normal(0, 0.5, n)).round(1),
        }
    )


def _faulty_sensors() -> pd.DataFrame:
    df = _sensors()
    r = np.random.default_rng(32)
    # A firmware update switched to Fahrenheit until someone noticed.
    df.loc[820:899, "temperature"] = (df.loc[820:899, "temperature"] * 9 / 5 + 32).round(1)
    # The humidity sensor reports -999 when it cannot read.
    df["humidity"] = df["humidity"].mask(pd.Series(r.random(len(df)) < 0.03), -999)
    # The CO2 sensor was unplugged.
    df["co2"] = df["co2"].astype(float)
    df.loc[1300:1720, "co2"] = np.nan
    # A column nobody ever filled in properly.
    df["status"] = "OK"
    # The logger restarted and sent the same readings again.
    return pd.concat([df.iloc[:500], df.iloc[440:500], df.iloc[500:]], ignore_index=True)


def _reviews() -> pd.DataFrame:
    r = np.random.default_rng(41)
    parts = {
        "good": (
            ["Great", "Lovely", "Solid", "Comfortable"],
            ["and worth every cent", "and it arrived early", "and my kids love it"],
        ),
        "bad": (
            ["Broken", "Flimsy", "Noisy", "Disappointing"],
            [
                "and I want my money back",
                "and it stopped after a week",
                "and support never replied",
            ],
        ),
    }
    things = ["kettle", "headset", "office chair", "toaster", "desk", "speaker", "blender"]
    label = r.choice(["good", "bad"], 1600, p=[0.68, 0.32])
    text = [
        f"{r.choice(parts[k][0])} {r.choice(things)}, used it for {r.integers(2, 90)} days "
        f"{r.choice(parts[k][1])}"
        for k in label
    ]
    df = pd.DataFrame(
        {
            "review_id": range(1, 1601),
            "text": text,
            "helpful_votes": r.poisson(2, 1600),
            "sentiment": label,
        }
    ).astype({"sentiment": object})
    # The same reviews were labelled by two people who did not always agree.
    again = df.iloc[_pick(r, 1600, 0.09)].copy()
    again["review_id"] = range(1601, 1601 + len(again))
    flip = r.random(len(again)) < 0.45
    again.loc[flip, "sentiment"] = again.loc[flip, "sentiment"].map({"good": "bad", "bad": "good"})
    df = pd.concat([df.iloc[:900], again, df.iloc[900:]], ignore_index=True)
    n = len(df)
    df.loc[_pick(r, n, 0.04), "text"] = " "
    df.loc[1250:1330, "sentiment"] = None  # a batch that was never labelled
    loud = np.concatenate([np.arange(200, 340), _pick(r, n, 0.05)])
    df.loc[loud, "text"] = df.loc[loud, "text"].str.upper()
    return df


def _bikes(n: int = 1500, seed: int = 51, start: str = "2026-05-04") -> pd.DataFrame:
    r = np.random.default_rng(seed)
    minutes = np.clip(r.gamma(4, 5, n), 2, 90)
    return pd.DataFrame(
        {
            "trip_id": [f"T{seed}{i:05d}" for i in range(n)],
            "started_at": _days(r, n, start, 14),
            "station": r.choice(["Harbour", "Station", "Old Town", "Campus"], n),
            "minutes": minutes.round().astype(int),
            "distance_km": (minutes * r.normal(0.22, 0.02, n)).round(2),
            "member": r.choice(["yes", "no"], n, p=[0.7, 0.3]),
        }
    )


CHURN_RULES = """\
version: 1
columns:
  customer_id: {type: string, role: id, unique: true, max_missing: 0}
  signup_date: {type: datetime, max_missing: 0}
  age: {type: integer, min: 18, max: 100, max_missing: 0.02}
  country: {type: string, allowed: [India, Singapore, Germany, Brazil]}
  plan: {type: string, allowed: [basic, plus, pro]}
  monthly_spend: {type: float, min: 0, max: 500}
  support_tickets: {type: integer, min: 0}
  idle_days: {type: integer, min: 0, max: 365}
  satisfaction: {type: integer, min: 1, max: 5, max_missing: 0.05}
  churned: {type: integer, role: label, allowed: [0, 1], max_missing: 0}
"""

ORDER_RULES = """\
version: 1
columns:
  order_id: {type: string, unique: true, max_missing: 0}
  quantity: {type: integer, min: 1}
  unit_price: {type: float, min: 0, max: 200}
"""


@dataclass(frozen=True)
class Sample:
    """One file to check. ``look`` tells a first-time user what the report should show them."""

    title: str
    about: str
    look: str
    file: str
    make: Callable[[], pd.DataFrame] = field(repr=False)
    rules: str = ""
    source: str = ""  # where a real file comes from; empty for made-up data


@dataclass(frozen=True)
class SamplePair:
    """Two files to compare."""

    title: str
    about: str
    look: str
    files: tuple[str, str]
    make: tuple[Callable[[], pd.DataFrame], Callable[[], pd.DataFrame]] = field(repr=False)


def _real(name: str) -> Callable[[], pd.DataFrame]:
    return lambda: pd.read_csv(Path(__file__).parent / "data" / f"{name}.csv.gz")


FLIGHT_RULES = """\
version: 1
columns:
  sched_dep_time: {max_missing: 0.05}
  sched_arr_time: {max_missing: 0.05}
"""

SAMPLES: dict[str, Sample] = {
    "customers": Sample(
        "Customers who may leave",
        "Training data for a model that predicts which customers cancel.",
        "An import broke part-way: ages and dates turn into nonsense in the same stretch of rows.",
        "customers.csv",
        lambda: plant_faults(clean_customers(3000, seed=7), seed=8),
        CHURN_RULES,
    ),
    "orders": Sample(
        "Online shop orders",
        "Two months of orders from a small shop.",
        "For a few days prices were sent in cents, and some order numbers were used twice.",
        "orders.csv",
        _orders,
        ORDER_RULES,
    ),
    "sensors": Sample(
        "Office air sensors",
        "Temperature, humidity and CO2, every 15 minutes.",
        "One sensor switched to Fahrenheit for a while, and another was unplugged.",
        "sensors.csv",
        _faulty_sensors,
        "columns:\n  co2: {max_missing: 0.05}\n",
    ),
    "reviews": Sample(
        "Product reviews",
        "Short texts labelled good or bad, for a text classifier.",
        "Some reviews were labelled twice, and the two labels do not agree.",
        "reviews.csv",
        _reviews,
    ),
    "hospitals": Sample(
        "US hospitals",
        "Quality measures for 1,000 hospital records, published by the US government.",
        "Researchers added typing errors to it, such as 'birminghxm', to test cleaning tools.",
        "hospitals.csv",
        _real("hospital"),
        source="https://github.com/BigDaMa/raha",
    ),
    "flights": Sample(
        "Flight times from 38 websites",
        "Departure and arrival times of the same flights, as each site showed them.",
        "A third of the scheduled times are missing, and the sites write times in different ways.",
        "flights.csv",
        _real("flights"),
        FLIGHT_RULES,
        source="https://github.com/BigDaMa/raha",
    ),
    "bikes": Sample(
        "Bike trips, a clean file",
        "Two weeks of trips with nothing wrong in them.",
        "This is what a file that is ready to use looks like.",
        "bikes.csv",
        _bikes,
    ),
}

PAIRS: dict[str, SamplePair] = {
    "customers-later": SamplePair(
        "Customers, three months later",
        "The data a model was trained on, and the customers it sees now.",
        "Prices went up, a new plan appeared and Brazil grew.",
        ("customers_training.csv", "customers_now.csv"),
        (
            lambda: clean_customers(3000, seed=7),
            lambda: production_batch(1500, seed=9).drop(columns="exit_survey_sent"),
        ),
    ),
    "sensors-summer": SamplePair(
        "Office air, winter and summer",
        "The same sensors in January and in July.",
        "Temperature and humidity moved, and the rest stayed the same.",
        ("sensors_january.csv", "sensors_july.csv"),
        (_sensors, lambda: _sensors(seed=33, start="2026-07-06", warm=4.5)),
    ),
    "bikes-again": SamplePair(
        "Bike trips, two ordinary fortnights",
        "Two periods in which nothing special happened.",
        "The numbers differ a little, as they always do, and nothing is reported.",
        ("bikes_may.csv", "bikes_june.csv"),
        (_bikes, lambda: _bikes(seed=52, start="2026-06-01")),
    ),
}


def catalogue() -> dict[str, list[dict[str, object]]]:
    """What the web app needs to list the samples, without making any of them."""
    return {
        "samples": [
            {
                "id": key,
                "title": s.title,
                "about": s.about,
                "look": s.look,
                "file": s.file,
                "rules": s.rules,
                "source": s.source,
            }
            for key, s in SAMPLES.items()
        ],
        "pairs": [
            {
                "id": key,
                "title": p.title,
                "about": p.about,
                "look": p.look,
                "files": list(p.files),
            }
            for key, p in PAIRS.items()
        ],
    }


def files() -> dict[str, Callable[[], pd.DataFrame]]:
    """Every sample file by name."""
    found = {s.file: s.make for s in SAMPLES.values()}
    for p in PAIRS.values():
        found |= dict(zip(p.files, p.make, strict=True))
    return found


def result(name: str) -> dict[str, object]:
    """The report for one sample, or the comparison for a pair."""
    from dqk.core.contract import Contract
    from dqk.core.dataset import DQKDataset
    from dqk.drift import compare_datasets

    if name in PAIRS:
        pair = PAIRS[name]
        before, after = (
            DQKDataset.from_dataframe(_as_read(make()), source=file)
            for make, file in zip(pair.make, pair.files, strict=True)
        )
        return compare_datasets(before, after).to_dict()
    sample = SAMPLES[name]
    contract = Contract.parse(sample.rules) if sample.rules else None
    return (
        DQKDataset.from_dataframe(_as_read(sample.make()), source=sample.file, contract=contract)
        .run_checks()
        .to_dict()
    )


def write_all(folder: Path) -> None:
    """Every sample as a file, with its result next to it. The online demo is served from these."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, make in files().items():
        make().to_csv(folder / name, index=False)
    for name in [*SAMPLES, *PAIRS]:
        (folder / f"{name}.json").write_text(json.dumps(result(name), default=str), "utf-8")


def _as_read(df: pd.DataFrame) -> pd.DataFrame:
    """The table as it looks after a trip through CSV, which is how a user would open it."""
    return pd.read_csv(StringIO(df.to_csv(index=False)))

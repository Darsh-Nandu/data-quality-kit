"""Column profiles and the fault map: the data behind the report's charts."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import numpy as np
from pydantic import BaseModel, Field

from dqk.checks.base import Fault, _plain
from dqk.core.schema import ColumnDtype

if TYPE_CHECKING:
    from dqk.core.dataset import DQKDataset

MAP_BINS = 96
HIST_BINS = 24
TOP_VALUES = 8


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    role: str
    missing_rate: float
    n_unique: int | None = None
    stats: dict[str, Any] = Field(default_factory=dict)
    histogram: dict[str, Any] | None = None
    top_values: list[tuple[str, float]] | None = None


class FaultMap(BaseModel):
    """How many faulty cells each slice of rows holds, per column and kind of fault."""

    n_rows: int
    edges: list[int]
    columns: dict[str, dict[str, list[int]]] = Field(default_factory=dict)
    rows: dict[str, list[int]] = Field(default_factory=dict)  # whole-row faults


def build_profile(dataset: DQKDataset) -> list[ColumnProfile]:
    return [_profile(dataset, name) for name in dataset.columns]


def _profile(dataset: DQKDataset, name: str) -> ColumnProfile:
    meta = dataset.schema.column(name)
    out = ColumnProfile(
        name=name,
        dtype=meta.dtype.value,
        role=meta.role.value,
        missing_rate=round(meta.missing_rate or 0.0, 6),
        n_unique=meta.n_unique,
    )
    if meta.dtype in (ColumnDtype.INTEGER, ColumnDtype.FLOAT):
        values = dataset.numeric(name).mask(dataset.placeholder_mask(name))
        values = values.replace([np.inf, -np.inf], np.nan).dropna()
        if values.empty:
            return out
        q = values.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
        out.stats = {
            "min": float(values.min()),
            "p25": float(q[0.25]),
            "median": float(q[0.5]),
            "p75": float(q[0.75]),
            "max": float(values.max()),
            "mean": float(values.mean()),
            "std": float(values.std()) if len(values) > 1 else 0.0,
        }
        # Reach past the middle 90% by half its width, so that outliers cannot flatten the plot.
        margin = 0.5 * (q[0.95] - q[0.05]) or np.inf
        lo = max(float(values.min()), float(q[0.05] - margin))
        hi = min(float(values.max()), float(q[0.95] + margin))
        counts, edges = np.histogram(values, bins=HIST_BINS, range=(lo, hi if hi > lo else lo + 1))
        out.histogram = {
            "lo": float(edges[0]),
            "hi": float(edges[-1]),
            "counts": counts.tolist(),
            "outside": int(len(values) - counts.sum()),
        }
    elif meta.dtype == ColumnDtype.DATETIME:
        dates = dataset.dates(name).dropna()
        if len(dates):
            out.stats = {"min": str(dates.min().date()), "max": str(dates.max().date())}
    elif meta.dtype in (ColumnDtype.STRING, ColumnDtype.CATEGORY, ColumnDtype.BOOLEAN):
        shares = dataset.df[name].dropna().astype(str).value_counts(normalize=True)
        out.top_values = [
            (str(_plain(k)), round(float(v), 4)) for k, v in shares.head(TOP_VALUES).items()
        ]
    return out


def build_fault_map(dataset: DQKDataset, faults: Iterable[Fault]) -> FaultMap:
    n = len(dataset)
    bins = max(1, min(MAP_BINS, n))
    edges = np.linspace(0, n, bins + 1).round().astype(int)
    out = FaultMap(n_rows=n, edges=edges.tolist())

    # Two checks can flag the same cell, so merge the masks before counting.
    merged: dict[tuple[str | None, str], Any] = {}
    for f in faults:
        key = (f.column, f.kind)
        merged[key] = f.mask if key not in merged else merged[key] | f.mask
    for (column, kind), mask in merged.items():
        counts = np.add.reduceat(mask.astype(int), edges[:-1]).tolist() if n else []
        target = out.rows if column is None else out.columns.setdefault(column, {})
        target[kind] = counts
    return out

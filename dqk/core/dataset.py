"""DQKDataset: a dataframe with its schema and, optionally, the contract it should meet."""

from __future__ import annotations

import html
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from dqk.checks.base import BoolMask, as_mask
from dqk.core.contract import Contract
from dqk.core.loader import infer_schema, load
from dqk.core.schema import ColumnDtype, ColumnRole, DatasetSchema

if TYPE_CHECKING:
    from dqk.scoring.scorer import QualityReport

_PLACEHOLDERS = {
    "", "?", "-", "--", ".", "n/a", "na", "null", "nan", "nil", "missing", "unknown", "unk",
    "tbd", "undefined", "not available", "not applicable", "#n/a", "#ref!", "xxx",
}  # fmt: skip
_SENTINELS = (-99, -999, -9999, -99999, 999, 9999, 99999, 999999, 9999999)


class DQKDataset:
    """
    A dataset ready to be checked::

        ds = DQKDataset.from_csv("train.csv", contract="dqk.yaml")
        report = ds.run_checks()
        report.save("report.html")
    """

    def __init__(
        self,
        df: pd.DataFrame,
        schema: DatasetSchema,
        contract: Contract | str | Path | None = None,
    ) -> None:
        self._df = df
        self.schema = schema
        if contract is None:
            contract = Contract()
        elif not isinstance(contract, Contract):
            contract = Contract.load(contract)
        self.contract = contract
        self._cache: dict[tuple[str, str], Any] = {}
        for name, rule in self.contract.columns.items():
            if name in self.columns:
                meta = self.schema.column(name)
                meta.dtype = rule.type or meta.dtype
                meta.role = rule.role or meta.role

    # ------------------------------------------------------------ constructors
    @classmethod
    def load(
        cls,
        source: Any,
        *,
        contract: Contract | str | Path | None = None,
        name: str | None = None,
        **kwargs: Any,
    ) -> DQKDataset:
        """Load from any supported source, working out the format from the name."""
        df, label, fmt = load(source, **kwargs)
        # Positions are used to report rows, and duplicate names would make df[col] ambiguous.
        df = df.reset_index(drop=True)
        df.columns = _unique_names(df.columns)
        return cls(df, infer_schema(df, source=name or label, fmt=fmt), contract)

    @classmethod
    def from_csv(cls, path: str | Path, **kwargs: Any) -> DQKDataset:
        return cls.load(path, format="csv", **kwargs)

    @classmethod
    def from_json(cls, path: str | Path, **kwargs: Any) -> DQKDataset:
        return cls.load(path, format="json", **kwargs)

    @classmethod
    def from_parquet(cls, path: str | Path, **kwargs: Any) -> DQKDataset:
        return cls.load(path, format="parquet", **kwargs)

    @classmethod
    def from_huggingface(cls, dataset_id: str, split: str = "train", **kwargs: Any) -> DQKDataset:
        return cls.load(dataset_id, format="hf", split=split, **kwargs)

    @classmethod
    def from_sql(cls, url: str, query: str = "SELECT * FROM data", **kwargs: Any) -> DQKDataset:
        return cls.load(url, format="sql", sql_query=query, **kwargs)

    @classmethod
    def from_dataframe(
        cls, df: Any, source: str = "dataframe", contract: Contract | str | Path | None = None
    ) -> DQKDataset:
        """Wrap a pandas or polars dataframe."""
        return cls.load(df, name=source, contract=contract)

    # ------------------------------------------------------------ views of the data
    @property
    def df(self) -> pd.DataFrame:
        return self._df

    @property
    def shape(self) -> tuple[int, int]:
        return len(self._df), self._df.shape[1]

    @property
    def columns(self) -> list[str]:
        return list(self._df.columns)

    def __len__(self) -> int:
        return len(self._df)

    def __repr__(self) -> str:
        rows, cols = self.shape
        return f"DQKDataset({self.schema.source!r}, {rows:,} rows x {cols} columns)"

    def numeric(self, col: str) -> pd.Series:
        """The column as floats, with anything unreadable as NaN."""
        key = ("numeric", col)
        if key not in self._cache:
            values = pd.to_numeric(self._df[col], errors="coerce")
            self._cache[key] = pd.Series(
                values.to_numpy(dtype=float, na_value=np.nan), index=self._df.index
            )
        result: pd.Series = self._cache[key]
        return result

    def dates(self, col: str) -> pd.Series:
        """The column as datetimes, with anything unreadable as NaT."""
        key = ("dates", col)
        if key not in self._cache:
            series = self._df[col]
            if pd.api.types.is_numeric_dtype(series):
                # pandas would read 39 as 39 nanoseconds after 1970
                series = pd.Series(pd.NaT, index=series.index)
            elif not pd.api.types.is_datetime64_any_dtype(series):
                series = pd.to_datetime(series, errors="coerce", format="mixed", utc=True)
            self._cache[key] = series
        result: pd.Series = self._cache[key]
        return result

    def placeholder_mask(self, col: str) -> BoolMask:
        """Cells that hold a stand-in for a missing value, such as '?' or -999."""
        key = ("placeholder", col)
        if key not in self._cache:
            self._cache[key] = self._find_placeholders(col)
        mask: BoolMask = self._cache[key]
        return mask

    def _find_placeholders(self, col: str) -> BoolMask:
        meta, series = self.schema.column(col), self._df[col]
        none = np.zeros(len(series), dtype=bool)
        rule = self.contract.columns.get(col)
        if meta.role == ColumnRole.TEXT:
            return none  # blank texts are the text check's job
        if meta.dtype in (ColumnDtype.STRING, ColumnDtype.CATEGORY):
            allowed = {str(a).strip().lower() for a in (rule.allowed or [])} if rule else set()
            text = series.astype(str).str.strip().str.lower()
            hits = text.isin(_PLACEHOLDERS - allowed) & series.notna()
            if (meta.n_unique or 0) > len(series) / 2:  # a film can be called 'Unknown'
                hits &= text.map(text[hits].value_counts()).fillna(0) >= 3
            return as_mask(hits)
        if meta.dtype in (ColumnDtype.INTEGER, ColumnDtype.FLOAT) and meta.role != ColumnRole.ID:
            values = self.numeric(col)
            present = values.dropna()
            for sentinel in _SENTINELS:
                rest = present[present != sentinel]
                n = len(present) - len(rest)
                if n < 3 or len(rest) < 10:
                    continue
                # A sentinel is repeated and sits alone, far away from the real values.
                gap = (rest.min() - sentinel) if sentinel < 0 else (sentinel - rest.max())
                spread = rest.quantile(0.99) - rest.quantile(0.01)
                if gap > max(spread, 1) * 0.5:
                    none |= as_mask(values == sentinel)
        return none

    # ------------------------------------------------------------ slicing
    def sample(self, n: int = 5, random_state: int = 42) -> DQKDataset:
        rows = self._df.sample(min(n, len(self)), random_state=random_state)
        return self.load(rows, name=self.schema.source, contract=self.contract)

    def select_columns(self, cols: list[str]) -> DQKDataset:
        rules = {k: r for k, r in self.contract.columns.items() if k in cols}
        contract = self.contract.model_copy(update={"columns": rules})
        return self.load(self._df[cols], name=self.schema.source, contract=contract)

    # ------------------------------------------------------------ checks
    def run_checks(
        self, checks: list[str] | None = None, label_col: str | None = None
    ) -> QualityReport:
        """Run the checks (all of them by default) and return a report."""
        from dqk.scoring.scorer import run_all_checks

        return run_all_checks(self, checks=checks, label_col=label_col)

    def summary(self) -> dict[str, Any]:
        return self.schema.model_dump(mode="json") | {
            "columns": [
                {
                    "name": c.name,
                    "dtype": c.dtype.value,
                    "role": c.role.value,
                    "missing_rate": c.missing_rate,
                    "n_unique": c.n_unique,
                }
                for c in self.schema.columns
            ]
        }

    def _repr_html_(self) -> str:
        rows = "".join(
            f"<tr><td><code>{html.escape(c.name)}</code></td><td>{c.dtype.value}</td>"
            f"<td>{c.role.value}</td><td>{(c.missing_rate or 0):.1%}</td>"
            f"<td>{'' if c.n_unique is None else f'{c.n_unique:,}'}</td></tr>"
            for c in self.schema.columns
        )
        return (
            f"<b>{html.escape(self.schema.source)}</b>: {len(self):,} rows"
            "<table><thead><tr><th>column</th><th>type</th><th>role</th><th>missing</th>"
            f"<th>unique</th></tr></thead><tbody>{rows}</tbody></table>"
        )


def _unique_names(columns: Any) -> list[str]:
    seen: dict[str, int] = {}
    names = []
    for c in map(str, columns):
        seen[c] = seen.get(c, 0) + 1
        names.append(c if seen[c] == 1 else f"{c}.{seen[c] - 1}")
    return names

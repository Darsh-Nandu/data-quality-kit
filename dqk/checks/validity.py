"""Validity: does each value fit the type, range, pattern and vocabulary of its column?"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from dqk.checks.base import BaseCheck, BoolMask, CheckResult, CheckSeverity, as_mask, pct
from dqk.core.schema import ColumnDtype, ColumnRole

if TYPE_CHECKING:
    from dqk.core.dataset import DQKDataset

_TYPE_WORD = {
    ColumnDtype.INTEGER: "a number",
    ColumnDtype.FLOAT: "a number",
    ColumnDtype.DATETIME: "a date",
    ColumnDtype.BOOLEAN: "true or false",
}


class ValidityCheck(BaseCheck):
    name = "validity"
    description = "Types, ranges, patterns, allowed values and inconsistent spellings"
    weight = 1.2

    def __init__(
        self,
        range_guards: dict[str, tuple[float | None, float | None]] | None = None,
        regex_guards: dict[str, str] | None = None,
        allowed_values: dict[str, list[Any]] | None = None,
        required_columns: list[str] | None = None,
        fail_threshold: float = 0.01,
        warn_threshold: float = 0.0,
    ) -> None:
        """
        range_guards: ``{column: (min, max)}``; either side may be None.
        regex_guards: ``{column: pattern}``; the whole value has to match.
        allowed_values: ``{column: [values]}``.
        required_columns: columns that must exist.
        fail_threshold: share of bad rows at which a warning becomes a failure.
        """
        self.range_guards = range_guards or {}
        self.regex_guards = regex_guards or {}
        self.allowed_values = allowed_values or {}
        self.required_columns = required_columns or []
        self.fail_threshold = fail_threshold
        self.warn_threshold = warn_threshold

    def run(self, dataset: DQKDataset) -> CheckResult:
        df = dataset.df
        if len(df) == 0:
            return self._no_rows()
        result = self._empty_result()
        rates: dict[str, dict[str, float]] = {"type": {}, "range": {}, "pattern": {}, "allowed": {}}
        constant: list[str] = []

        for col in self.required_columns:
            if col not in df.columns:
                result.add_issue(
                    f"Required column '{col}' is not in the data.",
                    col,
                    CheckSeverity.FAIL,
                    code="missing_column",
                    penalty=0.3,
                    fix="Check for a rename upstream, or remove it from the contract.",
                )

        for meta in dataset.schema.columns:
            col = meta.name
            series = df[col]
            present = as_mask(series.notna())
            numeric = meta.dtype in (ColumnDtype.INTEGER, ColumnDtype.FLOAT)

            wrong = self._wrong_type(dataset, col, meta.dtype) & present
            rates["type"][col] = self._report(
                result,
                wrong,
                series,
                col,
                "wrong_type",
                f"is not {_TYPE_WORD.get(meta.dtype, meta.dtype.value)}",
                "Correct these at the source or convert them to nulls. One bad value makes "
                "pandas read the whole column as text.",
            )

            if col in self.range_guards:
                lo, hi = self.range_guards[col]
                values = dataset.numeric(col)
                bad: BoolMask = np.zeros(len(df), dtype=bool)
                if lo is not None:
                    bad |= as_mask(values < lo)
                if hi is not None:
                    bad |= as_mask(values > hi)
                bad &= ~dataset.placeholder_mask(col)
                if hi is None:
                    limit = f"is below {lo:g}"
                elif lo is None:
                    limit = f"is above {hi:g}"
                else:
                    limit = f"is outside {lo:g} to {hi:g}"
                rates["range"][col] = self._report(
                    result,
                    bad,
                    series,
                    col,
                    "out_of_range",
                    limit,
                    "Look for unit mix-ups and typing errors, then clip, correct or drop.",
                )

            if col in self.regex_guards:
                pattern = re.compile(self.regex_guards[col])
                bad = ~as_mask(series.astype(str).str.fullmatch(pattern)) & present
                rates["pattern"][col] = self._report(
                    result,
                    bad,
                    series,
                    col,
                    "pattern_mismatch",
                    f"does not match {pattern.pattern}",
                    "Normalise the format when the data is collected.",
                )

            if col in self.allowed_values:
                allowed = self.allowed_values[col]
                source = dataset.numeric(col) if numeric else series.astype(str)
                options = allowed if numeric else [str(a) for a in allowed]
                bad = ~as_mask(source.isin(options)) & present & ~wrong
                rates["allowed"][col] = self._report(
                    result,
                    bad,
                    series,
                    col,
                    "unexpected_value",
                    "is not one of the allowed values",
                    "Map it to an allowed value, or add it to the contract if it is legitimate.",
                )
            elif meta.role in (ColumnRole.FEATURE, ColumnRole.LABEL) and not numeric:
                self._spelling(result, series, col)

            if meta.n_unique == 1 and present.all() and len(df) > 1:
                constant.append(col)
                result.add_issue(
                    f"'{col}' has the same value in every row, so it carries no information.",
                    col,
                    CheckSeverity.INFO,  # true and useful, but nothing is wrong
                    code="constant_column",
                    fix="Drop it before training, or check whether a filter removed the variety.",
                )

        result.metrics = {f"{k}_violation_rates": v for k, v in rates.items()}
        result.metrics["constant_cols"] = constant
        return result

    def _report(
        self,
        result: CheckResult,
        bad: BoolMask,
        series: pd.Series,
        col: str,
        code: str,
        problem: str,
        fix: str,
    ) -> float:
        rate = float(bad.mean())
        if not bad.any() or rate < self.warn_threshold:
            return round(rate, 4)
        failed = rate >= self.fail_threshold
        n = int(bad.sum())
        example = _quote(series.iloc[int(np.argmax(bad))])
        if n == 1:
            message = f"'{col}': 1 value {problem}: {example}."
        else:
            plural = problem.replace("is ", "are ", 1).replace("does ", "do ", 1)
            message = f"'{col}': {n:,} values ({pct(rate)}) {plural}, such as {example}."
        result.add_issue(
            message,
            col,
            CheckSeverity.FAIL if failed else CheckSeverity.WARN,
            code=code,
            kind="invalid",
            mask=bad,
            values=series,
            penalty=(0.05 if failed else 0.02) + rate,
            fix=fix,
        )
        return round(rate, 4)

    @staticmethod
    def _wrong_type(dataset: DQKDataset, col: str, dtype: ColumnDtype) -> BoolMask:
        """Rows whose value cannot be read as the column's expected type."""
        if dtype in (ColumnDtype.INTEGER, ColumnDtype.FLOAT):
            return as_mask(dataset.numeric(col).isna())
        if dtype == ColumnDtype.DATETIME:
            return as_mask(dataset.dates(col).isna())
        if dtype == ColumnDtype.BOOLEAN:
            text = dataset.df[col].astype(str).str.strip().str.lower()
            words = {"true", "false", "1", "0", "1.0", "0.0", "yes", "no", "t", "f", "y", "n"}
            return ~as_mask(text.isin(words))
        return np.zeros(len(dataset.df), dtype=bool)

    @staticmethod
    def _spelling(result: CheckResult, series: pd.Series, col: str) -> None:
        """Find categories that differ only by case or spacing, such as 'Delhi' and 'delhi '."""
        counts = series.dropna().astype(str).value_counts()
        if not 1 < len(counts) <= 1000:
            return
        groups: dict[str, list[str]] = {}
        for value in counts.index:  # most common first, so each group leads with its main spelling
            groups.setdefault(re.sub(r"[\s_-]+", " ", value).strip().casefold(), []).append(value)
        variants = {v: g[0] for g in groups.values() if len(g) > 1 for v in g[1:]}
        if not variants:
            return
        mask = as_mask(series.astype(str).isin(variants))
        odd, main = next(iter(variants.items()))
        result.add_issue(
            f"'{col}' spells the same category in different ways, such as {odd!r} and {main!r}.",
            col,
            CheckSeverity.WARN,
            code="inconsistent_spelling",
            kind="invalid",
            mask=mask,
            values=series,
            penalty=0.02 + float(mask.mean()),
            fix="Trim spaces and use one letter case. Otherwise a model sees separate categories.",
            variants=dict(list(variants.items())[:20]),
        )


def _quote(value: object) -> str:
    """Numbers as they are, everything else in quotes so that stray spaces show."""
    if isinstance(value, (int, float, np.number)) and not isinstance(value, bool):
        return f"{value:,.10g}"
    return repr(str(value)[:40])

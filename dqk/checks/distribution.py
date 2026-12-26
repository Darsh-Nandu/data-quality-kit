"""Distribution: extreme values, strong skew and rare categories."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from dqk.checks.base import BaseCheck, BoolMask, CheckResult, CheckSeverity, num, pct
from dqk.core.schema import ColumnDtype, ColumnRole

if TYPE_CHECKING:
    from dqk.core.dataset import DQKDataset

_MIN_ROWS = 20
_CODE_NAME = re.compile(
    r"(^|[\W_])(id|zip|zip_?code|postcode|postal_?code|phone|fax|fips|isbn|issn|ean|sku)$", re.I
)
_MAX_CATEGORIES = 50


class DistributionCheck(BaseCheck):
    """
    Extreme values are found with Tukey's outer fences (3 x IQR). Skewed columns without negative
    values, such as income or counts, are tested on a log scale, so a normal long tail is not
    reported as an error.
    """

    name = "distribution"
    description = "Extreme values, strong skew and rare categories"
    weight = 1.0

    def __init__(
        self,
        iqr_multiplier: float = 3.0,
        outlier_warn: float = 0.001,
        outlier_fail: float = 0.05,
        skew_warn: float = 3.0,
        rare_category_threshold: float = 0.01,
    ) -> None:
        self.iqr_multiplier = iqr_multiplier
        self.outlier_warn = outlier_warn
        self.outlier_fail = outlier_fail
        self.skew_warn = skew_warn
        self.rare_category_threshold = rare_category_threshold

    def run(self, dataset: DQKDataset) -> CheckResult:
        if len(dataset.df) == 0:
            return self._no_rows()
        result = self._empty_result()
        outliers: dict[str, dict[str, Any]] = {}
        skewness: dict[str, float] = {}
        cardinality: dict[str, dict[str, Any]] = {}

        for meta in dataset.schema.columns:
            if meta.role in (ColumnRole.ID, ColumnRole.LABEL, ColumnRole.TIMESTAMP):
                continue
            if meta.dtype in (ColumnDtype.INTEGER, ColumnDtype.FLOAT):
                self._numeric(dataset, meta.name, result, outliers, skewness)
            elif meta.dtype in (ColumnDtype.STRING, ColumnDtype.CATEGORY):
                self._categorical(dataset, meta.name, meta.role, result, cardinality)

        result.metrics = {
            "outlier_summary": outliers,
            "skewness": skewness,
            "cardinality": cardinality,
        }
        return result

    def _numeric(
        self,
        dataset: DQKDataset,
        col: str,
        result: CheckResult,
        outliers: dict[str, dict[str, Any]],
        skewness: dict[str, float],
    ) -> None:
        values = dataset.numeric(col).mask(dataset.placeholder_mask(col))
        clean = values.replace([np.inf, -np.inf], np.nan).dropna()
        if len(clean) < 4 or _is_code(col, clean, dataset.schema.column(col).dtype):
            return
        skew = float(clean.skew()) if clean.nunique() > 1 else 0.0
        skewness[col] = round(skew, 4)

        mask, lo, hi, log_scale = self._extreme(values, clean)
        rate = float(mask.mean())
        outliers[col] = {
            "n_outliers": int(mask.sum()),
            "outlier_rate": round(rate, 4),
            "lower_fence": lo,
            "upper_fence": hi,
            "log_scale": log_scale,
        }
        if mask.any() and rate >= self.outlier_warn and len(clean) >= _MIN_ROWS:
            failed = rate >= self.outlier_fail
            result.add_issue(
                f"'{col}' has {int(mask.sum()):,} extreme values ({pct(rate)}) "
                + (f"above {num(hi)}." if log_scale else f"outside {num(lo)} to {num(hi)}."),
                col,
                CheckSeverity.FAIL if failed else CheckSeverity.WARN,
                code="outliers",
                kind="outlier",
                mask=mask,
                values=dataset.df[col],
                penalty=(0.05 if failed else 0.02) + rate,
                fix="Check these rows first: they are often unit errors or extra zeros. "
                "If they are real, use a robust scaler.",
                lower_fence=lo,
                upper_fence=hi,
            )
        # Outliers are reported above. Only a skew that remains without them is worth a note.
        ordinary = values[~mask].replace([np.inf, -np.inf], np.nan).dropna()
        skew = float(ordinary.skew()) if ordinary.nunique() > 1 else 0.0
        if abs(skew) >= self.skew_warn and len(ordinary) >= _MIN_ROWS:
            result.add_issue(
                f"'{col}' is strongly skewed ({skew:.1f}).",
                col,
                CheckSeverity.INFO,
                code="skewed",
                fix="A log transform often helps linear models.",
                skewness=round(skew, 3),
            )

    def _extreme(self, values: pd.Series, clean: pd.Series) -> tuple[BoolMask, float, float, bool]:
        # Judge skew on the middle 98% so that the outliers do not choose their own scale.
        middle = clean[clean.between(clean.quantile(0.01), clean.quantile(0.99))]
        log_scale = bool(clean.min() >= 0 and len(middle) > 2 and middle.skew() > 0.5)
        # log(x) suits amounts; log(1 + x) suits counts and durations, which include zeros.
        shift = 0.0 if clean.quantile(0.01) > 0 else 1.0
        scaled = np.log(clean[clean + shift > 0] + shift) if log_scale else clean
        q1, q3 = float(scaled.quantile(0.25)), float(scaled.quantile(0.75))
        reach = self.iqr_multiplier * (q3 - q1)
        if reach == 0:  # at least half of the values are identical, so fences mean nothing
            return np.zeros(len(values), dtype=bool), q1, q3, log_scale
        lo, hi = q1 - reach, q3 + reach
        if log_scale:
            # Tiny values are normal in such data, so only the upper end is tested.
            lo, hi = float(clean.min()), float(np.exp(hi) - shift)
        mask = ((values < lo) | (values > hi)).to_numpy(dtype=bool)
        return mask, round(lo, 6), round(hi, 6), log_scale

    def _categorical(
        self,
        dataset: DQKDataset,
        col: str,
        role: ColumnRole,
        result: CheckResult,
        cardinality: dict[str, dict[str, Any]],
    ) -> None:
        shares = dataset.df[col].dropna().astype(str).value_counts(normalize=True)
        if shares.empty:
            return
        cardinality[col] = {
            "n_unique": len(shares),
            "top_category_rate": round(float(shares.iloc[0]), 4),
        }
        if role == ColumnRole.TEXT or len(shares) > _MAX_CATEGORIES:
            return
        rare = shares[shares < self.rare_category_threshold]
        if len(rare) == 0:
            return
        names = ", ".join(repr(v) for v in rare.index[:3])
        more = f" and {len(rare) - 3} more" if len(rare) > 3 else ""
        result.add_issue(
            f"'{col}' has {len(rare)} rare categor{'y' if len(rare) == 1 else 'ies'} "
            f"(under {self.rare_category_threshold:.0%} of rows): {names}{more}.",
            col,
            CheckSeverity.INFO,
            code="rare_categories",
            fix="Look for typing errors, or group these into 'other'.",
            categories=list(rare.index[:20]),
        )


def _is_code(name: str, values: pd.Series, dtype: ColumnDtype) -> bool:
    """Zip codes, phone and account numbers are names made of digits. None of them is extreme."""
    if _CODE_NAME.search(name):
        return True
    if dtype != ColumnDtype.INTEGER or values.min() < 10_000:
        return False
    return len(str(int(values.min()))) == len(str(int(values.max())))

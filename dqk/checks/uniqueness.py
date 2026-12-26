"""Uniqueness: repeated rows, repeated keys and, optionally, near-duplicate text."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from dqk.checks.base import BaseCheck, BoolMask, CheckResult, CheckSeverity, false_mask, pct
from dqk.core.schema import ColumnDtype, ColumnRole

if TYPE_CHECKING:
    from dqk.core.dataset import DQKDataset


class UniquenessCheck(BaseCheck):
    name = "uniqueness"
    description = "Repeated rows, repeated IDs and near-duplicate text"
    weight = 1.0

    def __init__(
        self,
        key_columns: list[str] | None = None,
        text_columns: list[str] | None = None,
        fuzzy: bool = False,
        fuzzy_threshold: float = 0.85,
        fail_threshold: float = 0.05,
        warn_threshold: float = 0.0,
    ) -> None:
        """
        key_columns: columns whose values must be unique. Any repeat is a failure. When this is
            not given, ID columns are found from the schema.
        fuzzy: also look for near-duplicate text (needs ``dataqualitykit[fuzzy]``).
        fuzzy_threshold: word overlap (Jaccard) at which two texts count as near-duplicates.
        """
        self.key_columns = key_columns
        self.text_columns = text_columns
        self.fuzzy = fuzzy
        self.fuzzy_threshold = fuzzy_threshold
        self.fail_threshold = fail_threshold
        self.warn_threshold = warn_threshold

    def run(self, dataset: DQKDataset) -> CheckResult:
        df = dataset.df
        n_rows = len(df)
        if n_rows == 0:
            return self._no_rows()
        result = self._empty_result()

        # Lists and arrays cannot be hashed, so compare their text form instead.
        nested = [c.name for c in dataset.schema.columns if c.dtype == ColumnDtype.EMBEDDING]
        hashable = df.assign(**{c: df[c].astype(str) for c in nested}) if nested else df

        repeats = hashable.duplicated().to_numpy(dtype=bool)
        row_rate = float(repeats.mean())
        if repeats.any() and row_rate >= self.warn_threshold:
            failed = row_rate >= self.fail_threshold
            result.add_issue(
                f"{int(repeats.sum()):,} rows ({pct(row_rate)}) are exact copies of earlier rows.",
                severity=CheckSeverity.FAIL if failed else CheckSeverity.WARN,
                code="duplicate_rows",
                kind="duplicate",
                mask=repeats,
                penalty=(0.05 if failed else 0.02) + row_rate,
                fix="Drop them. Copies that land in both train and test inflate your metrics.",
            )

        declared = self.key_columns is not None
        keys = self.key_columns or [
            c.name for c in dataset.schema.columns if c.role == ColumnRole.ID
        ]
        key_rates: dict[str, float] = {}
        for col in keys:
            if col not in df.columns:
                continue
            repeated = (hashable[col].duplicated() & df[col].notna()).to_numpy(dtype=bool)
            key_rates[col] = round(float(repeated.mean()), 4)
            # Full copies are already reported above, so only a declared key counts them again.
            clash = repeated if declared else repeated & ~repeats
            if not clash.any():
                continue
            rate = float(clash.mean())
            failed = declared or rate >= self.fail_threshold
            result.add_issue(
                f"'{col}' has to be unique, but {int(clash.sum()):,} rows ({pct(rate)}) "
                "repeat an earlier value.",
                col,
                CheckSeverity.FAIL if failed else CheckSeverity.WARN,
                code="duplicate_key",
                kind="duplicate",
                mask=clash,
                values=df[col],
                penalty=(0.05 if failed else 0.02) + rate,
                fix="Decide which record wins (usually the latest) and drop the rest.",
            )

        fuzzy_rate = 0.0
        text_cols = self.text_columns or [
            c.name for c in dataset.schema.columns if c.role == ColumnRole.TEXT
        ]
        if self.fuzzy and text_cols:
            fuzzy_rate = self._near_duplicates(df, text_cols, result)

        result.metrics = {
            "exact_duplicate_rate": round(row_rate, 4),
            "exact_duplicate_count": int(repeats.sum()),
            "key_duplicate_rates": key_rates,
            "fuzzy_duplicate_rate": round(fuzzy_rate, 4),
        }
        return result

    def _near_duplicates(self, df: pd.DataFrame, cols: list[str], result: CheckResult) -> float:
        try:
            from datasketch import MinHash, MinHashLSH
        except ImportError:
            result.add_issue(
                "Near-duplicate search needs an extra: pip install 'dataqualitykit[fuzzy]'.",
                severity=CheckSeverity.INFO,
                code="missing_extra",
            )
            return 0.0

        total: BoolMask = false_mask(len(df))
        for col in cols:
            if col not in df.columns:
                continue
            lsh = MinHashLSH(threshold=self.fuzzy_threshold, num_perm=128)
            hits = false_mask(len(df))
            for pos, value in enumerate(df[col]):
                words = set(str(value).lower().split()) if isinstance(value, str) else set()
                if not words:
                    continue
                signature: Any = MinHash(num_perm=128)
                signature.update_batch([w.encode() for w in words])
                hits[pos] = bool(lsh.query(signature))  # similar to a row already seen
                lsh.insert(pos, signature)
            if hits.any():
                rate = float(hits.mean())
                failed = rate >= self.fail_threshold
                result.add_issue(
                    f"'{col}': {int(hits.sum()):,} texts ({pct(rate)}) nearly repeat an "
                    "earlier one.",
                    col,
                    CheckSeverity.FAIL if failed else CheckSeverity.WARN,
                    code="near_duplicate_text",
                    kind="duplicate",
                    mask=hits,
                    values=df[col],
                    penalty=0.02 + rate * 0.8,
                    fix="Keep one text from each group before splitting into train and test.",
                )
            total = np.logical_or(total, hits)
        return float(total.mean())

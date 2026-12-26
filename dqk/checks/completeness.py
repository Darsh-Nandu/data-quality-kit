"""Completeness: missing cells, placeholders that hide missing cells, and empty columns."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from dqk.checks.base import BaseCheck, CheckResult, CheckSeverity, pct

if TYPE_CHECKING:
    from dqk.core.dataset import DQKDataset


class CompletenessCheck(BaseCheck):
    name = "completeness"
    description = "Missing cells, placeholders such as '?' or -999, and empty columns"
    weight = 1.5

    def __init__(
        self,
        warn_threshold: float = 0.05,
        fail_threshold: float = 0.20,
        max_missing: dict[str, float] | None = None,
    ) -> None:
        """
        warn_threshold / fail_threshold: missing rate at which a column warns or fails.
        max_missing: per-column limits. Going over one is a failure.
        """
        self.warn_threshold = warn_threshold
        self.fail_threshold = fail_threshold
        self.max_missing = max_missing or {}

    def run(self, dataset: DQKDataset) -> CheckResult:
        df = dataset.df
        n_rows, n_cols = df.shape
        if n_rows == 0:
            return self._no_rows()
        result = self._empty_result()

        rates: dict[str, float] = {}
        empty: list[str] = []
        nulls = {col: df[col].isna().to_numpy(dtype=bool) for col in df.columns}
        incomplete = np.zeros(n_rows, dtype=bool)

        for col, mask in nulls.items():
            rate = float(mask.mean())
            rates[col] = round(rate, 4)
            incomplete |= mask
            limit = self.max_missing.get(col)
            fix = "Fill the gaps, drop these rows, or fix the source that stopped sending them."

            if rate == 1.0:
                empty.append(col)
                result.add_issue(
                    f"'{col}' is completely empty.",
                    col,
                    CheckSeverity.FAIL,
                    code="empty_column",
                    kind="missing",
                    mask=mask,
                    penalty=3 / n_cols,
                    fix="Drop the column, or fix the export that should fill it.",
                )
            elif limit is not None:
                if rate > limit:
                    result.add_issue(
                        f"'{col}' is {pct(rate)} missing. The contract allows {pct(limit)}.",
                        col,
                        CheckSeverity.FAIL,
                        code="missing_values",
                        kind="missing",
                        mask=mask,
                        penalty=0.05 + 2 * rate / n_cols,
                        fix=fix,
                    )
            elif rate > 0:
                severity = CheckSeverity.INFO
                if rate >= self.fail_threshold:
                    severity = CheckSeverity.FAIL
                elif rate >= self.warn_threshold:
                    severity = CheckSeverity.WARN
                result.add_issue(
                    f"'{col}' is {pct(rate)} missing.",
                    col,
                    severity,
                    code="missing_values",
                    kind="missing",
                    mask=mask,
                    penalty=2 * rate / n_cols,
                    fix=fix,
                )

            hidden = dataset.placeholder_mask(col)
            if hidden.any():
                hidden_rate = float(hidden.mean())
                found = sorted({str(v).removesuffix(".0") for v in df[col][hidden].head(1000)})[:3]
                shown = ", ".join(repr(v) for v in found)
                result.add_issue(
                    f"'{col}' uses {shown} in {pct(hidden_rate)} of rows, "
                    "which looks like a missing value in disguise.",
                    col,
                    CheckSeverity.WARN,
                    code="placeholder_values",
                    kind="missing",
                    mask=hidden,
                    values=df[col],
                    penalty=0.02 + 2 * hidden_rate / n_cols,
                    fix="Convert these to real nulls when loading, so that models do not "
                    "learn from them.",
                )

        pairs = self._missing_together(nulls)
        for a, b, r in pairs:
            result.add_issue(
                f"'{a}' and '{b}' go missing in the same rows (r={r:.2f}), "
                "so they probably share one upstream cause.",
                a,
                CheckSeverity.INFO,
                code="missing_together",
                other_column=b,
                correlation=round(r, 3),
            )

        result.metrics = {
            "null_rates": rates,
            "overall_null_rate": round(float(np.mean(list(rates.values()))) if rates else 0.0, 4),
            "empty_cols": empty,
            "n_complete_rows": int((~incomplete).sum()),
            "complete_row_rate": round(float((~incomplete).mean()), 4),
        }
        return result

    @staticmethod
    def _missing_together(nulls: dict[str, Any]) -> list[tuple[str, str, float]]:
        partial = [c for c, m in nulls.items() if 0.01 <= m.mean() < 1][:60]
        if len(partial) < 2:
            return []
        corr = np.corrcoef(np.array([nulls[c] for c in partial], dtype=float))
        return [
            (partial[i], partial[j], float(corr[i, j]))
            for i in range(len(partial))
            for j in range(i + 1, len(partial))
            if corr[i, j] > 0.7
        ]

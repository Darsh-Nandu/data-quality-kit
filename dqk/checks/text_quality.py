"""Text quality: blank, very short, very long, shouting and repeated texts."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd

from dqk.checks.base import BaseCheck, CheckResult, CheckSeverity, pct
from dqk.core.schema import ColumnRole

if TYPE_CHECKING:
    from dqk.core.dataset import DQKDataset


class TextQualityCheck(BaseCheck):
    name = "text_quality"
    description = "Blank, very short, very long, all-caps and repeated texts"
    weight = 0.8

    def __init__(
        self,
        text_columns: list[str] | None = None,
        min_length: int = 3,
        max_length: int = 50_000,
        empty_warn_threshold: float = 0.0,
        empty_fail_threshold: float = 0.10,
        short_warn_threshold: float = 0.05,
        allcaps_warn_threshold: float = 0.10,
        dup_warn_threshold: float = 0.05,
        check_language: bool = False,
    ) -> None:
        self.text_columns = text_columns
        self.min_length = min_length
        self.max_length = max_length
        self.empty_warn_threshold = empty_warn_threshold
        self.empty_fail_threshold = empty_fail_threshold
        self.short_warn_threshold = short_warn_threshold
        self.allcaps_warn_threshold = allcaps_warn_threshold
        self.dup_warn_threshold = dup_warn_threshold
        self.check_language = check_language

    def run(self, dataset: DQKDataset) -> CheckResult:
        df = dataset.df
        if len(df) == 0:
            return self._no_rows()
        cols = self.text_columns or [
            c.name for c in dataset.schema.columns if c.role == ColumnRole.TEXT
        ]
        cols = [c for c in cols if c in df.columns]
        if not cols:
            return self._skip("No free-text columns found.")
        result = self._empty_result()
        # Repeats only leak from train to test when there is something to train on.
        trains = any(c.role == ColumnRole.LABEL for c in dataset.schema.columns)
        metrics = {col: self._one_column(df[col], col, result, trains) for col in cols}
        result.metrics = {"text_columns_checked": cols, "column_metrics": metrics}
        return result

    def _one_column(
        self, series: pd.Series, col: str, result: CheckResult, trains: bool
    ) -> dict[str, Any]:
        present = series.notna()
        text = series.where(present, "").astype(str)
        stripped = text.str.strip()
        blank = present & (stripped == "")
        length = stripped.str.len()
        filled = present & ~blank
        short = filled & (length < self.min_length)
        long = filled & (length > self.max_length)
        has_letters = text.str.contains(r"[A-Za-z]{2}", regex=True)
        shouting = filled & has_letters & (text == text.str.upper())
        repeated = filled & stripped.where(filled).duplicated()

        def report(
            mask: pd.Series,
            limit: float,
            code: str,
            what: str,
            weight: float,
            fix: str,
            fail_at: float = 2.0,
            minor: bool = False,
        ) -> float:
            rate = float(mask.mean())
            if mask.any() and rate >= limit:
                result.add_issue(
                    f"'{col}': {int(mask.sum()):,} texts ({pct(rate)}) {what}.",
                    col,
                    CheckSeverity.INFO
                    if minor
                    else CheckSeverity.FAIL
                    if rate >= fail_at
                    else CheckSeverity.WARN,
                    code=code,
                    kind=None if minor else "duplicate" if code == "repeated_text" else "invalid",
                    mask=mask.to_numpy(dtype=bool),
                    values=series,
                    penalty=0.02 + rate * weight,
                    fix=fix,
                )
            return round(rate, 4)

        empty_rate = report(
            blank,
            self.empty_warn_threshold,
            "empty_text",
            "are empty or only spaces",
            1.0,
            "Treat them as missing.",
            self.empty_fail_threshold,
        )
        short_rate = report(
            short,
            self.short_warn_threshold,
            "short_text",
            f"are shorter than {self.min_length} characters",
            0.3,
            "Check whether these are placeholders such as 'ok' or '-'.",
        )
        long_rate = report(
            long,
            0.001,
            "long_text",
            f"are longer than {self.max_length:,} characters",
            0.3,
            "Truncate or split them, or your tokenizer will do it silently.",
        )
        caps_rate = report(
            shouting,
            self.allcaps_warn_threshold,
            "all_caps_text",
            "are entirely uppercase",
            0.2,
            "Lowercase them if letter case carries no meaning.",
        )
        dup_rate = report(
            repeated,
            self.dup_warn_threshold,
            "repeated_text",
            "repeat an earlier text",
            0.3,
            "Deduplicate before you split into train and test.",
            minor=not trains or float(repeated.mean()) > 0.5,  # mostly repeats: a category
        )
        lengths = length[filled]
        stats = (
            {
                "mean_length": round(float(lengths.mean()), 1),
                "median_length": round(float(lengths.median()), 1),
                "p95_length": round(float(lengths.quantile(0.95)), 1),
            }
            if len(lengths)
            else {"mean_length": 0.0, "median_length": 0.0, "p95_length": 0.0}
        )
        languages = self._languages(text[filled], col, result) if self.check_language else {}
        return {
            **stats,
            "empty_rate": empty_rate,
            "short_rate": short_rate,
            "long_rate": long_rate,
            "allcaps_rate": caps_rate,
            "dup_rate": dup_rate,
            "languages": languages,
        }

    @staticmethod
    def _languages(texts: pd.Series, col: str, result: CheckResult) -> dict[str, float]:
        try:
            from langdetect import DetectorFactory, LangDetectException, detect
        except ImportError:
            result.add_issue(
                "Language detection needs an extra: pip install 'dataqualitykit[lang]'.",
                severity=CheckSeverity.INFO,
                code="missing_extra",
            )
            return {}
        DetectorFactory.seed = 0  # langdetect is random unless seeded
        found: list[str] = []
        for text in texts.sample(min(200, len(texts)), random_state=0):
            try:
                found.append(detect(text))
            except LangDetectException:
                continue
        if not found:
            return {}
        shares = pd.Series(found).value_counts(normalize=True).round(3)
        if shares.iloc[0] < 0.9:
            result.add_issue(
                f"'{col}' mixes languages: only {shares.iloc[0]:.0%} of a sample is "
                f"'{shares.index[0]}'.",
                col,
                CheckSeverity.WARN,
                code="mixed_languages",
                penalty=0.05,
                fix="Split by language, or confirm that your model is multilingual.",
            )
        return {str(k): float(v) for k, v in shares.items()}

"""Label quality: imbalance, missing labels, conflicting labels and leaking features."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from dqk.checks.base import BaseCheck, CheckResult, CheckSeverity, pct
from dqk.core.schema import ColumnDtype, ColumnRole

if TYPE_CHECKING:
    from dqk.core.dataset import DQKDataset

_MAX_CLASSES = 200
_LEAK_LIMIT = 0.995


class LabelQualityCheck(BaseCheck):
    name = "label_quality"
    description = "Class balance, missing or conflicting labels, and features that leak the label"
    weight = 1.3

    def __init__(
        self,
        label_columns: list[str] | None = None,
        imbalance_warn: float = 10.0,
        imbalance_fail: float = 100.0,
        rare_threshold: float = 0.01,
        missing_warn: float = 0.0,
        missing_fail: float = 0.05,
        conflict_fail: float = 0.05,
    ) -> None:
        """
        imbalance_warn / imbalance_fail: largest class divided by smallest class.
        rare_threshold: share below which a class counts as rare.
        missing_warn / missing_fail: share of rows without a label.
        conflict_fail: share of rows with the same features but another label.
        """
        self.label_columns = label_columns
        self.imbalance_warn = imbalance_warn
        self.imbalance_fail = imbalance_fail
        self.rare_threshold = rare_threshold
        self.missing_warn = missing_warn
        self.missing_fail = missing_fail
        self.conflict_fail = conflict_fail

    def run(self, dataset: DQKDataset) -> CheckResult:
        if len(dataset.df) == 0:
            return self._no_rows()
        cols = self.label_columns or [
            c.name for c in dataset.schema.columns if c.role == ColumnRole.LABEL
        ]
        cols = [c for c in cols if c in dataset.df.columns]
        if not cols:
            return self._skip("No label column found. Set one with --label or in the contract.")

        result = self._empty_result()
        metrics = {col: self._one_label(dataset, col, result) for col in cols}
        result.metrics = {"label_columns_checked": cols, "column_metrics": metrics}
        return result

    def _one_label(self, dataset: DQKDataset, col: str, result: CheckResult) -> dict[str, Any]:
        labels = dataset.df[col]
        missing = labels.isna().to_numpy(dtype=bool)
        missing_rate = float(missing.mean())
        if missing.any() and missing_rate >= self.missing_warn:
            failed = missing_rate >= self.missing_fail
            result.add_issue(
                f"{int(missing.sum()):,} rows ({pct(missing_rate)}) have no '{col}' label.",
                col,
                CheckSeverity.FAIL if failed else CheckSeverity.WARN,
                code="missing_labels",
                kind="missing",
                mask=missing,
                penalty=(0.05 if failed else 0.02) + missing_rate,
                fix="Label these rows or leave them out of training. Never fill in a label.",
            )

        counts = labels.dropna().value_counts()
        if counts.empty:
            return {"n_classes": 0, "missing_rate": round(missing_rate, 4)}
        shares = counts / counts.sum()
        numeric_target = len(counts) > 20 and pd.api.types.is_float_dtype(labels)
        ratio = float(counts.iloc[0] / counts.iloc[-1])
        rare = [str(k) for k, v in shares.items() if v < self.rare_threshold]

        if len(counts) <= _MAX_CLASSES and not numeric_target:
            if ratio >= self.imbalance_warn:
                failed = ratio >= self.imbalance_fail
                result.add_issue(
                    f"'{col}' is imbalanced: {counts.index[0]!s} appears {ratio:,.0f} times as "
                    f"often as {counts.index[-1]!s}.",
                    col,
                    CheckSeverity.FAIL if failed else CheckSeverity.WARN,
                    code="class_imbalance",
                    penalty=0.15 if failed else 0.05,
                    fix="Use stratified splits and class weights, and report precision and "
                    "recall instead of accuracy.",
                    imbalance_ratio=round(ratio, 2),
                )
            if rare:
                result.add_issue(
                    f"'{col}' has {len(rare)} rare class{'' if len(rare) == 1 else 'es'} "
                    f"(under {self.rare_threshold:.0%} of rows): {', '.join(rare[:3])}.",
                    col,
                    CheckSeverity.WARN,
                    code="rare_classes",
                    penalty=min(0.02 * len(rare), 0.1),
                    fix="Check for typing errors. Otherwise collect more examples or merge them.",
                    rare_classes=rare[:20],
                )
            self._conflicts(dataset, col, result)
            self._leaks(dataset, col, result)

        p = shares.to_numpy(dtype=float)
        entropy = float(-(p * np.log2(p)).sum())
        return {
            "n_classes": len(counts),
            "class_distribution": {str(k): round(float(v), 4) for k, v in shares.head(50).items()},
            "majority_class": str(counts.index[0]),
            "majority_rate": round(float(shares.iloc[0]), 4),
            "imbalance_ratio": round(ratio, 2),
            "rare_classes": rare[:50],
            "entropy_bits": round(entropy, 4),
            "normalized_entropy": round(entropy / np.log2(len(p)), 4) if len(p) > 1 else 0.0,
            "missing_rate": round(missing_rate, 4),
        }

    @staticmethod
    def _features(dataset: DQKDataset, label: str) -> list[str]:
        skip = (ColumnRole.ID, ColumnRole.LABEL, ColumnRole.TIMESTAMP)
        return [
            c.name
            for c in dataset.schema.columns
            if c.name != label and c.role not in skip and c.dtype != ColumnDtype.EMBEDDING
        ]

    def _conflicts(self, dataset: DQKDataset, label: str, result: CheckResult) -> None:
        """Rows with identical features but different labels: no model can get these right."""
        features = self._features(dataset, label)
        df = dataset.df
        texts = [f for f in features if dataset.schema.column(f).role == ColumnRole.TEXT]
        filled = np.ones(len(df), dtype=bool)
        if texts:  # the same text with two labels is a conflict, whatever else differs
            features = texts
            filled = (df[texts].astype(str).apply(lambda s: s.str.strip()) != "").all(axis=1)
            filled &= df[texts].notna().all(axis=1)
        elif len(features) < 3:  # with few or coarse features, honest rows collide by chance
            return
        if df[features].drop_duplicates().shape[0] < 0.5 * len(df):
            return
        n_labels = df.groupby(features, dropna=False, sort=False)[label].transform("nunique")
        mask = (n_labels > 1).to_numpy(dtype=bool) & np.asarray(filled)
        if not mask.any():
            return
        rate = float(mask.mean())
        failed = rate >= self.conflict_fail
        same = "text" if texts else "features"
        result.add_issue(
            f"{int(mask.sum()):,} rows ({pct(rate)}) have the same {same} but different "
            f"'{label}' labels.",
            label,
            CheckSeverity.FAIL if failed else CheckSeverity.WARN,
            code="conflicting_labels",
            kind="invalid",
            mask=mask,
            values=df[label],
            penalty=(0.05 if failed else 0.02) + rate,
            fix="Have someone review these rows. No model can learn from a contradiction.",
        )

    def _leaks(self, dataset: DQKDataset, label: str, result: CheckResult) -> None:
        """Single features that give the label away almost perfectly."""
        y = dataset.df[label]
        shares = y.value_counts(normalize=True)
        if len(shares) < 2 or len(y) < 100 or shares.iloc[0] > 0.98:
            return
        for meta in dataset.schema.columns:
            col = meta.name
            if col not in self._features(dataset, label) or (meta.n_unique or 0) < 2:
                continue
            x = dataset.df[col]
            if meta.n_unique is not None and meta.n_unique <= 50:
                table = pd.crosstab(x, y)
                strength = float(table.max(axis=1).sum() / max(table.to_numpy().sum(), 1))
            elif meta.dtype in (ColumnDtype.INTEGER, ColumnDtype.FLOAT) and len(shares) == 2:
                strength = _auc(dataset.numeric(col), y == shares.index[0])
            else:
                continue
            if strength >= _LEAK_LIMIT:
                result.add_issue(
                    f"'{col}' alone separates '{label}' almost perfectly ({strength:.1%}), "
                    "so it may leak the answer.",
                    col,
                    CheckSeverity.WARN,
                    code="label_leak",
                    penalty=0.1,
                    fix="Check whether this value is known at prediction time. If not, drop it.",
                    strength=round(strength, 4),
                )


def _auc(values: pd.Series, positive: pd.Series) -> float:
    """How well one numeric column separates two classes, from 0.5 (not at all) to 1."""
    keep = values.notna()
    ranks, pos = values[keep].rank(), positive[keep]
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    auc = (float(ranks[pos].sum()) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return max(auc, 1 - auc)

"""
Drift: has the data changed since the model was trained?

Severity comes from the size of the change, not from the p-value. With enough rows every change is
statistically significant, however small, so the p-value is only used to rule out sampling noise.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from dqk.checks.base import num
from dqk.core.contract import DriftRules
from dqk.core.schema import ColumnDtype, ColumnRole

if TYPE_CHECKING:
    from dqk.core.dataset import DQKDataset

Vector = npt.NDArray[np.float64]
_MIN_ROWS = 30
_PLOT_BINS = 24


class DriftSeverity(str, Enum):
    NONE = "none"
    MODERATE = "moderate"
    SEVERE = "severe"


_ORDER = [DriftSeverity.NONE, DriftSeverity.MODERATE, DriftSeverity.SEVERE]


@dataclass
class ColumnDriftResult:
    column: str
    dtype: str
    severity: DriftSeverity = DriftSeverity.NONE
    psi: float | None = None
    js_distance: float | None = None
    p_value: float | None = None
    missing_ref: float = 0.0
    missing_cur: float = 0.0
    new_categories: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    plot: dict[str, Any] | None = None

    @property
    def note(self) -> str:
        return "; ".join(self.reasons)

    def raise_to(self, severity: DriftSeverity, reason: str) -> None:
        if _ORDER.index(severity) > _ORDER.index(self.severity):
            self.severity = severity
        self.reasons.append(reason)


@dataclass
class DriftReport:
    reference_source: str
    current_source: str
    n_ref_rows: int
    n_cur_rows: int
    column_results: list[ColumnDriftResult] = field(default_factory=list)
    schema_diff: dict[str, Any] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)
    fail_on: str = "severe"

    @property
    def drifted_columns(self) -> list[ColumnDriftResult]:
        return [r for r in self.column_results if r.severity != DriftSeverity.NONE]

    @property
    def overall_severity(self) -> DriftSeverity:
        found = [r.severity for r in self.column_results]
        if self.schema_diff.get("removed") or self.schema_diff.get("type_changed"):
            found.append(DriftSeverity.SEVERE)
        return max(found, key=_ORDER.index, default=DriftSeverity.NONE)

    @property
    def passed(self) -> bool:
        if self.fail_on == "never":
            return True
        return _ORDER.index(self.overall_severity) < _ORDER.index(DriftSeverity(self.fail_on))

    def to_dict(self) -> dict[str, Any]:
        columns = sorted(self.column_results, key=lambda r: _ORDER.index(r.severity), reverse=True)
        return {
            "reference_source": self.reference_source,
            "current_source": self.current_source,
            "n_ref_rows": self.n_ref_rows,
            "n_cur_rows": self.n_cur_rows,
            "overall_severity": self.overall_severity.value,
            "passed": self.passed,
            "n_drifted_columns": len(self.drifted_columns),
            "schema_diff": self.schema_diff,
            "skipped": self.skipped,
            "column_results": [
                asdict(r) | {"severity": r.severity.value, "note": r.note} for r in columns
            ],
        }

    def save(self, path: str | Path) -> None:
        """Save as a self-contained web page (.html) or JSON (.json)."""
        import json

        from dqk.report import render_html

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() == ".json":
            text = json.dumps(self.to_dict(), indent=2, default=str, ensure_ascii=False)
        elif path.suffix.lower() in (".html", ".htm"):
            text = render_html(drift=self.to_dict())
        else:
            raise ValueError(f"Cannot save a drift report as '{path.name}'. Use .html or .json.")
        path.write_text(text, encoding="utf-8")


def _shares(counts: Vector) -> Vector:
    """Counts to proportions, adding half a row to each bin so that empty ones stay finite."""
    smoothed: Vector = (counts + 0.5) / (counts.sum() + 0.5 * len(counts))
    return smoothed


def _psi(reference: pd.Series, current: pd.Series, n_bins: int = 10) -> float:
    """Population Stability Index over the reference's own deciles."""
    ref, cur = reference.dropna().to_numpy(float), current.dropna().to_numpy(float)
    if len(ref) == 0 or len(cur) == 0:
        return 0.0
    inner = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)[1:-1]))
    edges = np.concatenate([[-np.inf], inner, [np.inf]])
    # Bins are (a, b], so that a value sitting on a decile is not pushed into the next bin.
    p, q = (
        _shares(np.bincount(np.searchsorted(inner, x), minlength=len(edges) - 1).astype(float))
        for x in (ref, cur)
    )
    return round(float(np.sum((q - p) * np.log(q / p))), 6)


def _js_distance(p: Vector, q: Vector) -> float:
    """Jensen-Shannon distance in base 2: 0 means identical, 1 means nothing in common."""
    m = (p + q) / 2

    def kl(a: Vector) -> float:
        keep = a > 0
        return float(np.sum(a[keep] * np.log2(a[keep] / m[keep])))

    return float(np.sqrt(max(0.0, (kl(p) + kl(q)) / 2)))


def _numeric(result: ColumnDriftResult, ref: pd.Series, cur: pd.Series, rules: DriftRules) -> None:
    r, c = ref.dropna(), cur.dropna()
    from scipy import stats  # slow to import, and only drift needs it

    result.psi = _psi(r, c)
    result.p_value = float(stats.ks_2samp(r, c, method="asymp").pvalue)
    if result.p_value < rules.alpha and result.psi >= rules.psi_moderate:
        severe = result.psi >= rules.psi_severe
        result.raise_to(
            DriftSeverity.SEVERE if severe else DriftSeverity.MODERATE,
            f"median moved from {num(r.median())} to {num(c.median())} (PSI {result.psi:.2f})",
        )
    lo, hi = (float(r.quantile(q)) for q in (0.005, 0.995))
    lo, hi = min(lo, float(c.quantile(0.05))), max(hi, float(c.quantile(0.95)))
    span = (lo, hi if hi > lo else lo + 1)
    result.plot = {
        "kind": "histogram",
        "lo": span[0],
        "hi": span[1],
        "ref": (np.histogram(r, _PLOT_BINS, span)[0] / len(r)).round(5).tolist(),
        "cur": (np.histogram(c, _PLOT_BINS, span)[0] / len(c)).round(5).tolist(),
    }


def _as_text(values: pd.Series) -> pd.Series:
    """Values as text, with whole numbers written as 3 rather than 3.0."""
    if pd.api.types.is_float_dtype(values) and bool((values % 1 == 0).all()):
        values = values.astype("int64")
    return values.astype(str)


def _categorical(
    result: ColumnDriftResult, ref: pd.Series, cur: pd.Series, rules: DriftRules
) -> None:
    r, c = (_as_text(s.dropna()).value_counts() for s in (ref, cur))
    names = r.index.union(c.index)
    from scipy import stats

    a, b = (s.reindex(names, fill_value=0).to_numpy(float) for s in (r, c))
    p, q = a / a.sum(), b / b.sum()
    result.js_distance = round(_js_distance(p, q), 6)
    result.p_value = float(stats.chi2_contingency(np.array([a, b])).pvalue) if len(a) > 1 else 1.0
    if result.p_value < rules.alpha and result.js_distance >= rules.js_moderate:
        severe = result.js_distance >= rules.js_severe
        shift = q - p
        top = int(np.argmax(np.abs(shift)))
        result.raise_to(
            DriftSeverity.SEVERE if severe else DriftSeverity.MODERATE,
            f"{str(names[top])!r} went from {p[top]:.0%} to {q[top]:.0%} "
            f"(JS distance {result.js_distance:.2f})",
        )
    fresh = [(str(n), y) for n, x, y in zip(names, a, q, strict=True) if x == 0 and y > 0]
    fresh.sort(key=lambda t: -t[1])
    result.new_categories = [n for n, _ in fresh[:20]]
    share = float(sum(y for _, y in fresh))
    if share >= 0.01:
        shown = ", ".join(repr(n) for n, _ in fresh[:3])
        result.raise_to(
            DriftSeverity.SEVERE if share >= 0.10 else DriftSeverity.MODERATE,
            f"{share:.0%} of rows hold values never seen before: {shown}",
        )
    order = np.argsort(-(p + q))[:8]
    if pd.to_numeric(pd.Series(names), errors="coerce").notna().all():
        order = np.array(sorted(order, key=lambda i: float(names[i])))  # ratings read in order
    result.plot = {
        "kind": "categories",
        "names": [str(names[i]) for i in order],
        "ref": [round(float(p[i]), 5) for i in order],
        "cur": [round(float(q[i]), 5) for i in order],
    }


def _schema_diff(ref: DQKDataset, cur: DQKDataset) -> dict[str, Any]:
    before = {c.name: c.dtype for c in ref.schema.columns}
    after = {c.name: c.dtype for c in cur.schema.columns}
    # Integer against float, or a column that is entirely empty, is not a change of type.
    loose = {ColumnDtype.INTEGER: "number", ColumnDtype.FLOAT: "number"}
    return {
        "added": [c for c in after if c not in before],
        # New data has no labels yet, so a missing label column is expected.
        "removed": [
            c.name for c in ref.schema.columns if c.name not in after and c.role != ColumnRole.LABEL
        ],
        "type_changed": {
            c: {"from": before[c].value, "to": after[c].value}
            for c in before
            if c in after
            and ColumnDtype.UNKNOWN not in (before[c], after[c])
            and loose.get(before[c], before[c]) != loose.get(after[c], after[c])
        },
    }


def compare_datasets(
    reference: DQKDataset,
    current: DQKDataset,
    columns: list[str] | None = None,
    rules: DriftRules | None = None,
) -> DriftReport:
    """
    Compare new data with the data a model was trained on.

    reference: the baseline, usually the training set.
    current: the new data, usually a production batch.
    columns: limit the comparison to these columns.
    rules: thresholds. Taken from the reference's contract when not given.
    """
    rules = rules or reference.contract.drift
    shared = [c for c in reference.columns if c in current.columns]
    if columns:
        unknown = [c for c in columns if c not in shared]
        if unknown:
            raise KeyError(f"Column '{unknown[0]}' is not in both datasets.")
        shared = [c for c in shared if c in columns]

    report = DriftReport(
        reference_source=reference.schema.source,
        current_source=current.schema.source,
        n_ref_rows=len(reference),
        n_cur_rows=len(current),
        schema_diff=_schema_diff(reference, current),
        fail_on=rules.fail_on,
    )
    changed = report.schema_diff["type_changed"]
    skip_roles = {
        ColumnRole.ID: "IDs are new in every batch",
        ColumnRole.TIMESTAMP: "dates move forward by nature",
        ColumnRole.TEXT: "free text has no fixed set of values",
    }
    for col in shared:
        meta = reference.schema.column(col)
        if col in rules.ignore:
            report.skipped[col] = "ignored in the contract"
            continue
        if meta.role in skip_roles and not (columns and col in columns):
            report.skipped[col] = skip_roles[meta.role]
            continue
        if col in changed or meta.dtype == ColumnDtype.EMBEDDING:
            report.skipped[col] = "its type changed" if col in changed else "it holds lists"
            continue

        ref, cur = reference.df[col], current.df[col]
        numeric = meta.dtype in (ColumnDtype.INTEGER, ColumnDtype.FLOAT)
        # A 0/1 flag or a rating is stored as a number but behaves like a category.
        few = (meta.n_unique or 0) <= 10 and len(ref) >= 100
        if numeric:
            ref, cur = reference.numeric(col), current.numeric(col)
            ref = ref.mask(reference.placeholder_mask(col))
            cur = cur.mask(current.placeholder_mask(col))
        result = ColumnDriftResult(
            column=col,
            dtype="numeric" if numeric and not few else "categorical",
            missing_ref=round(float(ref.isna().mean()), 5) if len(ref) else 0.0,
            missing_cur=round(float(cur.isna().mean()), 5) if len(cur) else 0.0,
        )
        jump = abs(result.missing_cur - result.missing_ref)
        if jump >= rules.missing_moderate:
            result.raise_to(
                DriftSeverity.SEVERE if jump >= rules.missing_severe else DriftSeverity.MODERATE,
                f"missing values went from {result.missing_ref:.0%} to {result.missing_cur:.0%}",
            )
        if min(ref.notna().sum(), cur.notna().sum()) == 0:
            result.dtype = "empty"
        elif result.dtype == "numeric":
            _numeric(result, ref, cur, rules)
        else:
            _categorical(result, ref, cur, rules)
        if min(len(ref), len(cur)) < _MIN_ROWS:
            result.reasons.append(f"fewer than {_MIN_ROWS} rows, so small changes cannot be seen")
        report.column_results.append(result)
    return report

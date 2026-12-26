"""Running checks, scoring them and deciding whether the data passes."""

from __future__ import annotations

import html
import json
import math
from datetime import datetime, timezone
from fnmatch import fnmatchcase
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from pydantic import BaseModel, Field

from dqk.checks.base import (
    CheckIssue,
    CheckResult,
    CheckSeverity,
    Fault,
    pct,
    score_issues,
    severity_rank,
)
from dqk.checks.registry import available_checks, build_checks, register_check, registry
from dqk.core.profile import ColumnProfile, FaultMap, build_fault_map, build_profile
from dqk.core.schema import ColumnRole

if TYPE_CHECKING:
    from dqk.core.contract import Gate
    from dqk.core.dataset import DQKDataset

__all__ = [
    "GateResult",
    "QualityReport",
    "QualityScore",
    "available_checks",
    "register_check",
    "run_all_checks",
]


class QualityScore(BaseModel):
    overall: float = Field(ge=0.0, le=100.0)
    breakdown: dict[str, float] = Field(default_factory=dict)
    severity: CheckSeverity = CheckSeverity.PASS

    @property
    def grade(self) -> str:
        for limit, letter in ((90, "A"), (75, "B"), (60, "C"), (40, "D")):
            if self.overall >= limit:
                return letter
        return "F"


class GateResult(BaseModel):
    """Whether the data may move on, and why not."""

    passed: bool = True
    reasons: list[str] = Field(default_factory=list)


class QualityReport(BaseModel):
    """Everything one run found."""

    dataset_source: str
    n_rows: int
    n_cols: int
    n_rows_affected: int = 0
    score: QualityScore
    results: list[CheckResult] = Field(default_factory=list)
    gate: GateResult = Field(default_factory=GateResult)
    waived: list[CheckIssue] = Field(default_factory=list)
    profile: list[ColumnProfile] = Field(default_factory=list)
    fault_map: FaultMap | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.gate.passed

    @property
    def issues(self) -> list[CheckIssue]:
        """Every issue, most serious first."""
        order = sorted(
            (i for r in self.results for i in r.issues),
            key=lambda i: (severity_rank(i.severity), i.severity != CheckSeverity.INFO, i.penalty),
            reverse=True,
        )
        return order

    @property
    def n_issues(self) -> int:
        return sum(r.n_issues for r in self.results)

    def failed_checks(self) -> list[CheckResult]:
        return [r for r in self.results if r.severity == CheckSeverity.FAIL]

    def warned_checks(self) -> list[CheckResult]:
        return [r for r in self.results if r.severity == CheckSeverity.WARN]

    def without_samples(self) -> QualityReport:
        """A copy with no cell values, for sharing reports about sensitive data."""
        copy = self.model_copy(deep=True)
        for issue in [*(i for r in copy.results for i in r.issues), *copy.waived]:
            # Messages quote values, so write a plain one from the parts that never do.
            where = f"'{issue.column}'" if issue.column else "Whole data"
            size = f" in {issue.count:,} rows ({pct(issue.rate or 0)})" if issue.count else ""
            issue.message = f"{where}: {issue.code.replace('_', ' ')}{size}."
            issue.samples = []
            issue.extra = {}
        for p in copy.profile:
            p.top_values = None
            p.histogram = None  # its ends are the lowest and highest value
            p.stats = {k: v for k, v in p.stats.items() if k not in ("min", "max")}
        for r in copy.results:
            r.metrics = {}
        copy.metadata["samples_removed"] = True
        return copy

    def to_dict(self) -> dict[str, Any]:
        data = self.model_dump(mode="json")
        data["score"]["grade"] = self.score.grade
        return data

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str, ensure_ascii=False)

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    def save(self, path: str | Path) -> None:
        """Save as a self-contained web page (.html), JSON (.json) or Markdown (.md)."""
        from dqk.report import render_html, render_markdown

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        kind = path.suffix.lower()
        if kind == ".json":
            self.save_json(path)
        elif kind == ".md":
            path.write_text(render_markdown(self), encoding="utf-8")
        elif kind in (".html", ".htm"):
            path.write_text(render_html(report=self.to_dict()), encoding="utf-8")
        else:
            raise ValueError(f"Cannot save a report as '{path.name}'. Use .html, .json or .md.")

    def _repr_html_(self) -> str:
        items = "".join(
            f"<li><b>{i.severity.value}</b> {html.escape(i.message)}</li>" for i in self.issues[:20]
        )
        verdict = "passed" if self.passed else "blocked"
        return (
            f"<b>{html.escape(self.dataset_source)}</b>: {self.score.overall:.0f}/100, {verdict}"
            f"<ul>{items}</ul>"
        )


def _aggregate_score(results: list[CheckResult], n_cols: int = 1) -> QualityScore:
    checks = registry()
    active = [r for r in results if r.severity != CheckSeverity.SKIP]
    weights = {
        id(i): float(getattr(checks.get(r.check_name), "weight", 1.0))
        for r in active
        for i in r.issues
    }
    # One bad column out of a hundred is not as bad as one out of five.
    width = math.sqrt(max(1.0, n_cols / 10))
    overall = score_issues((i for r in active for i in r.issues), lambda i: weights[id(i)] / width)
    worst = max((r.severity for r in active), key=severity_rank, default=CheckSeverity.PASS)
    return QualityScore(
        overall=round(overall * 100, 1) if active else 0.0,
        breakdown={r.check_name: round(r.score * 100, 1) for r in active},
        severity=worst if severity_rank(worst) else CheckSeverity.PASS,
    )


def _rows_affected(faults: list[Fault], n_rows: int) -> int:
    """Rows with at least one failure or warning, however many each row has."""
    hit = np.zeros(n_rows, dtype=bool)
    for f in faults:
        if severity_rank(f.severity) > 0:
            hit |= f.mask
    return int(hit.sum())


def _waive(results: list[CheckResult], ignore: list[str]) -> list[CheckIssue]:
    """Take accepted issues out of the results and give their penalty back."""
    waived: list[CheckIssue] = []
    for r in results:
        hits = [
            i
            for i in r.issues
            if any(fnmatchcase(f"{i.column or '*'}.{i.code}", pattern) for pattern in ignore)
        ]
        if not hits:
            continue
        r.issues = [i for i in r.issues if i not in hits]
        accepted = {(i.column, i.code) for i in hits}
        r.faults[:] = [f for f in r.faults if (f.column, f.code) not in accepted]
        r.score = score_issues(r.issues)
        r.severity = max(
            (i.severity for i in r.issues if severity_rank(i.severity)),
            key=severity_rank,
            default=CheckSeverity.PASS,
        )
        waived += hits
    return waived


def _judge(gate: Gate, score: QualityScore, results: list[CheckResult]) -> GateResult:
    reasons = []
    if gate.fail_on != "never":
        limit = severity_rank(CheckSeverity(gate.fail_on))
        bad = [r.check_name for r in results if severity_rank(r.severity) >= limit]
        if bad:
            word = "failed" if gate.fail_on == "fail" else "did not pass cleanly"
            names = " and ".join(filter(None, [", ".join(bad[:-1]), bad[-1]]))
            reasons.append(f"{names.replace('_', ' ')} {word}")
    if score.overall < gate.min_score:
        reasons.append(f"score {score.overall:g} is below the minimum of {gate.min_score:g}")
    return GateResult(passed=not reasons, reasons=reasons)


def run_all_checks(
    dataset: DQKDataset, checks: list[str] | None = None, label_col: str | None = None
) -> QualityReport:
    if label_col:
        dataset.schema.column(label_col).role = ColumnRole.LABEL  # raises if it does not exist

    results: list[CheckResult] = []
    for check in build_checks(checks, dataset.contract):
        try:
            results.append(check.run(dataset))
        except Exception as e:  # one broken check, often a plugin, must not hide the others
            broken = CheckResult(check_name=check.name, score=1.0, description=check.description)
            broken.add_issue(
                f"This check crashed: {type(e).__name__}: {e}",
                severity=CheckSeverity.FAIL,
                code="check_crashed",
                penalty=1.0,
                fix="This is a bug in the check, not in your data.",
            )
            results.append(broken)

    gate = dataset.contract.gate
    waived = _waive(results, gate.ignore)
    score = _aggregate_score(results, len(dataset.columns))
    faults: list[Fault] = [f for r in results for f in r.faults]
    return QualityReport(
        dataset_source=dataset.schema.source,
        n_rows=len(dataset),
        n_cols=len(dataset.columns),
        n_rows_affected=_rows_affected(faults, len(dataset)),
        score=score,
        results=results,
        gate=_judge(gate, score, results),
        waived=waived,
        profile=build_profile(dataset),
        fault_map=build_fault_map(dataset, faults),
        metadata={
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "format": dataset.schema.format,
            "has_contract": bool(dataset.contract.columns),
            "min_score": gate.min_score,
        },
    )

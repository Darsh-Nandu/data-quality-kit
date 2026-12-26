"""Shared building blocks for every check: severities, issues, results and the check interface."""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import BaseModel, Field, PrivateAttr

if TYPE_CHECKING:
    from dqk.core.dataset import DQKDataset

BoolMask = npt.NDArray[np.bool_]
FaultKind = Literal["missing", "invalid", "duplicate", "outlier"]

MAX_SAMPLES = 5


class CheckSeverity(str, Enum):
    PASS = "pass"
    INFO = "info"  # worth knowing, never affects the verdict
    WARN = "warn"
    FAIL = "fail"
    SKIP = "skip"


_RANK = {
    CheckSeverity.PASS: 0,
    CheckSeverity.SKIP: 0,
    CheckSeverity.INFO: 0,
    CheckSeverity.WARN: 1,
    CheckSeverity.FAIL: 2,
}


def severity_rank(severity: CheckSeverity) -> int:
    return _RANK[severity]


class RowSample(BaseModel):
    """One offending row: its position in the data and the value found there."""

    row: int
    value: Any = None


class CheckIssue(BaseModel):
    """A single problem, with enough evidence to find it in the data and fix it."""

    column: str | None = None
    message: str
    severity: CheckSeverity = CheckSeverity.WARN
    code: str = ""
    kind: FaultKind | None = None
    count: int | None = None
    rate: float | None = None
    penalty: float = 0.0
    samples: list[RowSample] = Field(default_factory=list)
    fix: str = ""
    extra: dict[str, Any] = Field(default_factory=dict)


class Fault:
    """Which cells an issue covers. Kept in memory only, to draw the fault map."""

    __slots__ = ("column", "kind", "mask")

    def __init__(self, column: str | None, kind: FaultKind, mask: BoolMask) -> None:
        self.column = column
        self.kind = kind
        self.mask = mask


class CheckResult(BaseModel):
    """Output of one check. The score starts at 1 and every penalty comes from a listed issue."""

    check_name: str
    score: float = Field(ge=0.0, le=1.0, description="0 to 1; higher is better")
    severity: CheckSeverity = CheckSeverity.PASS
    issues: list[CheckIssue] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    description: str = ""

    _faults: list[Fault] = PrivateAttr(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.severity in (CheckSeverity.PASS, CheckSeverity.INFO)

    @property
    def n_issues(self) -> int:
        return len(self.issues)

    @property
    def faults(self) -> list[Fault]:
        return self._faults

    def add_issue(
        self,
        message: str,
        column: str | None = None,
        severity: CheckSeverity = CheckSeverity.WARN,
        *,
        code: str = "",
        kind: FaultKind | None = None,
        mask: BoolMask | None = None,
        values: pd.Series | None = None,
        penalty: float = 0.0,
        fix: str = "",
        **extra: Any,
    ) -> None:
        """Record an issue and take its penalty off the score.

        ``mask`` marks the affected rows by position. With ``values`` it also provides the
        examples shown to the user.
        """
        count: int | None = None
        rate: float | None = None
        samples: list[RowSample] = []
        if mask is not None:
            count = int(mask.sum())
            rate = count / len(mask) if len(mask) else 0.0
            for pos in np.flatnonzero(mask)[:MAX_SAMPLES]:
                value = None if values is None else _plain(values.iloc[int(pos)])
                samples.append(RowSample(row=int(pos), value=value))
            if kind is not None:
                self._faults.append(Fault(column, kind, mask))

        self.issues.append(
            CheckIssue(
                column=column,
                message=message,
                severity=severity,
                code=code,
                kind=kind,
                count=count,
                rate=None if rate is None else round(rate, 6),
                penalty=round(penalty, 4),
                samples=samples,
                fix=fix,
                extra=extra,
            )
        )
        self.score = round(max(0.0, self.score - penalty), 4)
        if severity_rank(severity) > severity_rank(self.severity):
            self.severity = severity


def _plain(value: Any) -> Any:
    """Turn a cell into something JSON can hold."""
    if value is None or value is pd.NaT or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (bool, int, float)):
        return value
    text = str(value)
    return text if len(text) <= 120 else text[:117] + "..."


class BaseCheck:
    """Interface for checks. Subclass it, set ``name`` and implement ``run``."""

    name: str = "base_check"
    description: str = ""
    weight: float = 1.0

    def run(self, dataset: DQKDataset) -> CheckResult:
        raise NotImplementedError

    def _empty_result(self) -> CheckResult:
        return CheckResult(check_name=self.name, score=1.0, description=self.description)

    def _no_rows(self) -> CheckResult:
        result = self._empty_result()
        result.add_issue(
            "The dataset has no rows.",
            severity=CheckSeverity.FAIL,
            code="empty_dataset",
            penalty=1.0,
            fix="Check the export or query that produced this file.",
        )
        return result

    def _skip(self, reason: str) -> CheckResult:
        result = self._empty_result()
        result.severity = CheckSeverity.SKIP
        result.description = reason
        return result


def pct(rate: float) -> str:
    """Format a rate so that small but real problems never read as 0.0%."""
    if 0 < rate < 0.001:
        return "<0.1%"
    return f"{rate:.1%}"


def num(value: float) -> str:
    """Format a number for a sentence: 21,910 instead of 2.191e+04."""
    return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.4g}"


def as_mask(flags: pd.Series) -> BoolMask:
    """A boolean Series as a plain array; missing answers count as False."""
    mask: BoolMask = flags.to_numpy(dtype=bool, na_value=False)
    return mask


def false_mask(n: int) -> BoolMask:
    return np.zeros(n, dtype=bool)

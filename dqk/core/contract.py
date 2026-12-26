"""Data contracts: a YAML file that says what good data looks like and when to block a pipeline."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from dqk.core.schema import ColumnDtype, ColumnRole

if TYPE_CHECKING:
    from dqk.core.dataset import DQKDataset


class ContractError(ValueError):
    """The contract is not usable. The message lists every problem found."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a typo should be an error, not a skipped rule


class ColumnRule(_Strict):
    type: ColumnDtype | None = None
    role: ColumnRole | None = None
    required: bool = True
    unique: bool = False
    max_missing: float | None = Field(default=None, ge=0, le=1)
    min: float | None = None
    max: float | None = None
    pattern: str | None = None
    allowed: list[Any] | None = None

    @model_validator(mode="after")
    def _ordered(self) -> ColumnRule:
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError(f"min ({self.min:g}) is larger than max ({self.max:g})")
        if self.pattern is not None:
            import re

            try:
                re.compile(self.pattern)
            except re.error as e:
                raise ValueError(f"pattern is not a valid regular expression: {e}") from e
        return self


class Gate(_Strict):
    """When a dataset is blocked."""

    min_score: float = Field(default=0, ge=0, le=100)
    fail_on: Literal["fail", "warn", "never"] = "fail"
    ignore: list[str] = Field(
        default_factory=list, description="Accepted issues, as 'column.code'. Wildcards work."
    )


class DriftRules(_Strict):
    fail_on: Literal["severe", "moderate", "never"] = "severe"
    psi_moderate: float = 0.10
    psi_severe: float = 0.25
    js_moderate: float = 0.10
    js_severe: float = 0.20
    missing_moderate: float = 0.05
    missing_severe: float = 0.20
    alpha: float = 0.01
    ignore: list[str] = Field(default_factory=list)


class Contract(_Strict):
    version: Literal[1] = 1
    columns: dict[str, ColumnRule] = Field(default_factory=dict)
    checks: dict[str, bool | dict[str, Any]] = Field(default_factory=dict)
    gate: Gate = Field(default_factory=Gate)
    drift: DriftRules = Field(default_factory=DriftRules)
    plugins: list[str] = Field(default_factory=list)

    @classmethod
    def parse(cls, text: str) -> Contract:
        try:
            raw = yaml.safe_load(text)
        except yaml.YAMLError as e:
            raise ContractError(f"This is not valid YAML: {e}") from e
        if raw is None:
            return cls()
        if not isinstance(raw, dict):
            raise ContractError("A contract has to be a mapping with keys such as 'columns'.")
        try:
            return cls.model_validate(raw)
        except ValidationError as e:
            problems = "\n".join(
                f"  {'.'.join(str(p) for p in err['loc']) or 'contract'}: "
                + ("unknown setting" if err["type"] == "extra_forbidden" else err["msg"])
                for err in e.errors()
            )
            raise ContractError(f"The contract has problems:\n{problems}") from e

    @classmethod
    def load(cls, path: str | Path) -> Contract:
        try:
            return cls.parse(Path(path).read_text(encoding="utf-8"))
        except OSError as e:
            raise ContractError(f"Cannot read the contract: {e}") from e

    @classmethod
    def infer(cls, dataset: DQKDataset) -> Contract:
        """Draft a contract from data you trust. Review it before relying on it."""
        columns: dict[str, ColumnRule] = {}
        for meta in dataset.schema.columns:
            rule = ColumnRule(type=meta.dtype)
            if meta.dtype == ColumnDtype.UNKNOWN:
                rule.type = None
            if meta.role not in (ColumnRole.FEATURE, ColumnRole.UNKNOWN):
                rule.role = meta.role
            rule.unique = meta.role == ColumnRole.ID
            missing = meta.missing_rate or 0.0
            rule.max_missing = 0.0 if missing == 0 else min(1.0, math.ceil(missing * 120) / 100)
            series = dataset.df[meta.name]
            if meta.dtype in (ColumnDtype.INTEGER, ColumnDtype.FLOAT):
                if meta.role == ColumnRole.LABEL and (meta.n_unique or 0) <= 20:
                    values = dataset.numeric(meta.name).dropna().unique()
                    rule.allowed = sorted(int(v) if v % 1 == 0 else float(v) for v in values)
                elif meta.role != ColumnRole.ID:
                    clean = dataset.numeric(meta.name).mask(dataset.placeholder_mask(meta.name))
                    if clean.notna().any():
                        lo, hi = float(clean.min()), float(clean.max())
                        rule.min = 0.0 if lo >= 0 else _round_out(lo, down=True)
                        rule.max = _round_out(hi, down=False)
            elif meta.dtype in (ColumnDtype.STRING, ColumnDtype.CATEGORY):
                few = (meta.n_unique or 0) <= 20 and len(series) >= 5 * (meta.n_unique or 1)
                if few and meta.role in (ColumnRole.FEATURE, ColumnRole.LABEL):
                    rule.allowed = sorted(series.dropna().astype(str).unique().tolist())
            columns[meta.name] = rule
        return cls(columns=columns, gate=Gate(min_score=80))

    def to_yaml(self) -> str:
        """Write the contract, one compact line per column."""
        body = self.model_dump(mode="json", exclude_defaults=True)
        lines = ["version: 1"]
        if self.columns:
            lines.append("columns:")
            for name, rule in self.columns.items():
                fields = rule.model_dump(mode="json", exclude_defaults=True)
                flow = yaml.safe_dump(
                    {name: fields},
                    default_flow_style=None,
                    sort_keys=False,
                    width=10_000,
                    allow_unicode=True,
                )
                lines += [f"  {line}" for line in flow.rstrip().split("\n")]
        rest = {k: v for k, v in body.items() if k not in ("version", "columns")}
        text = "\n".join(lines) + "\n"
        if rest:
            text += yaml.safe_dump(rest, sort_keys=False, allow_unicode=True)
        return text

    def check_options(self) -> dict[str, dict[str, Any]]:
        """Translate column rules into constructor arguments for the built-in checks."""
        c = self.columns
        options: dict[str, dict[str, Any]] = {
            "completeness": {
                "max_missing": {k: r.max_missing for k, r in c.items() if r.max_missing is not None}
            },
            "validity": {
                "range_guards": {
                    k: (r.min, r.max)
                    for k, r in c.items()
                    if r.min is not None or r.max is not None
                },
                "regex_guards": {k: r.pattern for k, r in c.items() if r.pattern},
                "allowed_values": {k: r.allowed for k, r in c.items() if r.allowed},
                "required_columns": [k for k, r in c.items() if r.required],
            },
        }
        keys = [k for k, r in c.items() if r.unique]
        if keys:
            options["uniqueness"] = {"key_columns": keys}
        for name, extra in self.checks.items():
            if isinstance(extra, dict):
                options[name] = {**options.get(name, {}), **extra}
        return options


def _round_out(value: float, *, down: bool) -> float:
    """Round away from the data to two significant digits, so the limit reads like a rule."""
    if value == 0:
        return 0.0
    step = 10.0 ** (math.floor(math.log10(abs(value))) - 1)
    return round((math.floor if down else math.ceil)(value / step) * step, 10)

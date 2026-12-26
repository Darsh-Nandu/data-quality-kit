"""Consistency: do the values of a column agree with each other, and with the other columns?"""

from __future__ import annotations

import re
from collections import Counter
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pandas as pd

from dqk.checks.base import BaseCheck, BoolMask, CheckResult, CheckSeverity, as_mask, pct
from dqk.core.schema import ColumnDtype, ColumnRole

if TYPE_CHECKING:
    from dqk.core.dataset import DQKDataset

Codes = npt.NDArray[np.int64]

# What reading a file with the wrong encoding leaves behind.
_GARBLED = re.compile("\ufffd|\u00c3[\u0080-\u00bf]|\u00e2\u20ac|\u00c2[\u00a0-\u00bf]")
_AMOUNT = re.compile(
    r"^([^\w\s.,+-]?)\s*[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)?(?:\.\d+)?"  # currency sign, number
    r"\s*([^\d\s,.+-][^\d]{0,11})?$"  # unit
)
_WORDS = re.compile(r"[^\W\d_]+")

_MAX_VALUES = 20_000  # different values of one column to look at
_MAX_COLUMNS = 30  # columns to test against each other
_SAMPLE = 20_000  # rows used to find out which columns depend on each other


class ConsistencyCheck(BaseCheck):
    """
    Four questions about each text column (units, formats, misspellings, broken characters), and one
    about pairs: when one column nearly always decides another, as a zip code decides the city, the
    rows that break the habit are reported.
    """

    name = "consistency"
    description = "Mixed units and formats, misspellings, and columns that contradict each other"
    weight = 1.0

    def __init__(
        self,
        misspellings: bool = True,
        contradictions: bool = True,
        min_agreement: float = 0.95,
        odd_format_share: float = 0.05,
    ) -> None:
        """
        min_agreement: how often one column has to decide another before exceptions are reported.
        odd_format_share: a format is only odd when it is rarer than this.
        """
        self.misspellings = misspellings
        self.contradictions = contradictions
        self.min_agreement = min_agreement
        self.odd_format_share = odd_format_share

    def run(self, dataset: DQKDataset) -> CheckResult:
        df = dataset.df
        if len(df) == 0:
            return self._no_rows()
        result = self._empty_result()
        for meta in dataset.schema.columns:
            if meta.dtype not in (ColumnDtype.STRING, ColumnDtype.CATEGORY):
                continue
            col, series = meta.name, df[meta.name]
            rule = dataset.contract.columns.get(col)
            hidden = dataset.placeholder_mask(col)
            text = series.where(series.notna() & ~hidden).astype("string").str.strip()
            counts = text[text != ""].value_counts()
            if counts.empty:
                continue
            self._garbled(result, series, text, counts, col)
            if meta.role == ColumnRole.TEXT and len(counts) > len(df) / 2:
                continue  # sentences, not categories
            if not (rule and rule.pattern) and not self._units(result, series, text, counts, col):
                self._formats(result, series, text, counts, col)
            if self.misspellings and not (rule and rule.allowed):
                self._misspelled(result, series, text, counts, col)
        if self.contradictions:
            result.metrics["depends_on"] = self._contradictions(result, dataset)
        return result

    # ------------------------------------------------------------ one column
    @staticmethod
    def _garbled(
        result: CheckResult, series: pd.Series, text: pd.Series, counts: pd.Series, col: str
    ) -> None:
        broken = [v for v in counts.index if _GARBLED.search(v)]
        if broken:
            mask = as_mask(text.isin(broken))
            result.add_issue(
                f"'{col}' has broken characters in {_rows(mask)}, such as {broken[0][:40]!r}.",
                col,
                CheckSeverity.WARN,
                code="garbled_text",
                kind="invalid",
                mask=mask,
                values=series,
                penalty=0.02 + float(mask.mean()),
                fix="The file was read or saved with the wrong encoding at some point. Export it "
                "again as UTF-8.",
            )

    @staticmethod
    def _units(
        result: CheckResult, series: pd.Series, text: pd.Series, counts: pd.Series, col: str
    ) -> bool:
        """Numbers with a unit, such as '12 oz'. Returns whether the column is one of those."""
        units: dict[str, str] = {}
        for value in counts.index[:_MAX_VALUES]:
            found = _AMOUNT.match(value)
            if found and any(ch.isdigit() for ch in value):
                units[value] = (found[1] + " " + (found[2] or "")).strip()
        known = counts.reindex(list(units))
        if known.sum() < 0.9 * counts.sum():
            return False
        shares = known.groupby(units).sum().sort_values(ascending=False)
        if len(shares) == 1:
            if shares.index[0]:
                result.add_issue(
                    f"'{col}' holds numbers written as text, such as {counts.index[0]!r}.",
                    col,
                    CheckSeverity.INFO,
                    code="number_as_text",
                    fix="Move the unit into the column name and store plain numbers.",
                )
            return True
        if len(shares) > 12:
            return False  # part numbers and the like
        mask = as_mask(text.map(units).ne(shares.index[0]) & text.isin(list(units)))
        names = ", ".join(repr(u) if u else "no unit" for u in shares.index[:3])
        result.add_issue(
            f"'{col}' mixes units or ways to write them: {names}.",
            col,
            CheckSeverity.WARN,
            code="mixed_units",
            kind="invalid",
            mask=mask,
            values=series,
            penalty=0.02 + float(mask.mean()) / 2,
            fix="Convert everything to one unit and store plain numbers.",
        )
        return True

    def _formats(
        self, result: CheckResult, series: pd.Series, text: pd.Series, counts: pd.Series, col: str
    ) -> None:
        """Codes, times and the like follow a few formats. Report the values that follow none."""
        if len(counts) > _MAX_VALUES or counts.sum() < 20:
            return
        shape = {v: _shape(v) for v in counts.index}
        shares = counts.groupby(shape).sum().sort_values(ascending=False) / counts.sum()
        usual = shares[shares >= self.odd_format_share]
        if len(usual) > 3 or usual.sum() < 1 - self.odd_format_share or usual.sum() == 1:
            return
        if not all("9" in s for s in usual.index):
            return  # names come in every shape
        odd = [v for v, s in shape.items() if s not in usual.index]
        mask = as_mask(text.isin(odd))
        typical = next(v for v, s in shape.items() if s == usual.index[0])
        result.add_issue(
            f"'{col}': {_rows(mask, 'does', 'do')} not look like the rest, such as "
            f"{odd[0][:40]!r}. Most look like {typical[:40]!r}.",
            col,
            CheckSeverity.WARN,
            code="odd_format",
            kind="invalid",
            mask=mask,
            values=series,
            penalty=0.02 + float(mask.mean()),
            fix="Bring them into the usual format, or correct them if they are typing errors.",
        )

    @staticmethod
    def _misspelled(
        result: CheckResult, series: pd.Series, text: pd.Series, counts: pd.Series, col: str
    ) -> None:
        """Rare values that are a letter or two away from a common one."""
        wrong = find_misspellings(counts)
        if not wrong:
            return
        mask = as_mask(text.isin(list(wrong)))
        odd, right = max(wrong.items(), key=lambda kv: int(counts[kv[1]]))
        result.add_issue(
            f"'{col}': {_rows(mask, 'looks', 'look')} misspelled, such as "
            f"{odd[:40]!r} for {right[:40]!r}.",
            col,
            CheckSeverity.WARN,
            code="misspelling",
            kind="invalid",
            mask=mask,
            values=series,
            penalty=0.02 + float(mask.mean()),
            fix="Correct them, or a model will treat each spelling as a category of its own.",
            corrections=dict(list(wrong.items())[:20]),
        )

    # ------------------------------------------------------------ pairs of columns
    def _contradictions(self, result: CheckResult, dataset: DQKDataset) -> dict[str, list[str]]:
        df, n = dataset.df, len(dataset.df)
        codes: dict[str, Codes] = {}
        for meta in dataset.schema.columns:
            plain = meta.dtype in (ColumnDtype.STRING, ColumnDtype.CATEGORY, ColumnDtype.INTEGER)
            if not plain or not meta.n_unique or not 2 <= meta.n_unique <= n / 2:
                continue
            series = df[meta.name]
            values = series.where(~dataset.placeholder_mask(meta.name))
            codes[meta.name] = pd.factorize(values)[0].astype(np.int64)
            if len(codes) == _MAX_COLUMNS:
                break
        rows: Codes = np.arange(n, dtype=np.int64)
        if n > _SAMPLE:
            rows = np.sort(np.random.default_rng(0).choice(n, _SAMPLE, replace=False))
        sample = {c: v[rows] for c, v in codes.items()}

        depends: dict[str, list[str]] = {}
        for b in codes:
            deciders = [a for a in codes if a != b and self._decides(sample[a], sample[b])]
            if not deciders:
                continue
            against, votes = np.zeros(n, dtype=np.int32), np.zeros(n, dtype=np.int32)
            expected: Codes = np.full(n, -1, dtype=np.int64)
            for a in deciders:
                usual = _usual_partner(codes[a], codes[b])
                has_say = (usual >= 0) & (codes[b] >= 0)
                votes += has_say
                # An exception that keeps coming back is a real one, not an error.
                breaks = has_say & (usual != codes[b]) & (_pair_counts(codes[a], codes[b]) < 3)
                against += breaks
                expected = np.where(breaks, usual, expected)
            mask = (against > 0) & (against * 2 > votes)
            if float(mask.mean()) > 1 - self.min_agreement:
                continue
            for fault in result.faults:  # already reported as misspelled or in an odd format
                if fault.column == b:
                    mask &= ~fault.mask
            share = float(mask.mean())
            if not mask.any():
                continue
            depends[b] = deciders
            first = int(np.argmax(mask))
            should = df[b].iloc[int(np.argmax(codes[b] == expected[first]))]
            named = " and ".join(f"'{a}'" for a in deciders[:2])
            result.add_issue(
                f"'{b}' normally follows from {named}. {_rows(mask, 'breaks', 'break')} "
                f"the habit, such as {str(df[b].iloc[first])[:40]!r} "
                f"where {str(should)[:40]!r} is usual.",
                b,
                # One or two exceptions can easily be real.
                CheckSeverity.WARN if mask.sum() > 2 else CheckSeverity.INFO,
                code="contradiction",
                kind="invalid",
                mask=mask,
                values=df[b],
                penalty=0.02 + share,
                fix="Compare these rows with others that share the same "
                f"{deciders[0]}. One of the two columns is probably wrong.",
            )
        return depends

    def _decides(self, a: Codes, b: Codes) -> bool:
        """Does knowing ``a`` nearly always tell you ``b``, much better than guessing would?"""
        usual = _usual_partner(a, b)
        both = (usual >= 0) & (b >= 0)
        if both.sum() < max(20, 0.3 * len(a)):
            return False
        agree = float((usual[both] == b[both]).mean())
        guess = float(np.max(np.bincount(b[both]))) / float(both.sum())
        return self.min_agreement <= agree < 1 and (1 - agree) < 0.2 * (1 - guess)


def _n_codes(codes: Codes) -> int:
    return int(np.max(codes)) + 1 if len(codes) else 0


def _usual_partner(a: Codes, b: Codes) -> Codes:
    """For each row, the value of ``b`` that clearly goes with its ``a``, or -1 if none does."""
    out = np.full(len(a), -1, dtype=np.int64)
    both = (a >= 0) & (b >= 0)
    if not both.any():
        return out
    size, width = _n_codes(a), _n_codes(b)
    pairs, counts = np.unique(a[both] * width + b[both], return_counts=True)
    left, right = pairs // width, pairs % width
    order = np.lexsort((counts, left))
    left, right, counts = left[order], right[order], counts[order]
    last = np.append(left[1:] != left[:-1], True)  # the most common partner of each value
    total = np.bincount(left, weights=counts, minlength=size)
    clear = (counts[last] >= 3) & (counts[last] >= 0.75 * total[left[last]])
    best = np.full(size, -1, dtype=np.int64)
    best[left[last][clear]] = right[last][clear]
    out[a >= 0] = best[a[a >= 0]]
    return out


def _pair_counts(a: Codes, b: Codes) -> Codes:
    """For each row, how many rows have the same two values."""
    pairs: Codes = a * (_n_codes(b) + 1) + b
    _, group, counts = np.unique(pairs, return_inverse=True, return_counts=True)
    out: Codes = counts[group].astype(np.int64)
    return out


def _shape(value: str) -> str:
    """'12:30 p.m.' becomes '9:9 a.a.'"""
    return re.sub(r"\s+", " ", _WORDS.sub("a", re.sub(r"\d+", "9", value)))


def _rows(mask: BoolMask, one: str = "", many: str = "") -> str:
    n = int(mask.sum())
    if n == 1:
        return f"1 value {one}".strip()
    return f"{n:,} values ({pct(float(mask.mean()))}) {many}".strip()


def find_misspellings(counts: pd.Series, ratio: int = 10) -> dict[str, str]:
    """Map each likely misspelling to the common value it stands for.

    ``counts`` holds how often each value occurs. A misspelling is at least ``ratio`` times rarer
    than the right spelling, differs from it in about one letter out of seven at most, and does not
    differ in digits, because 'Model 3' and 'Model 4' are both right.
    """
    if len(counts) > _MAX_VALUES:
        return {}
    size = {str(v): int(c) for v, c in counts.items() if 5 <= len(str(v)) <= 80}
    common = {v: c for v, c in size.items() if c >= ratio}
    if not common:
        return {}
    rare = [v for v, c in size.items() if c * ratio <= max(common.values())]
    words = Counter(w.casefold() for v, c in size.items() for w in _WORDS.findall(v))
    out: dict[str, str] = {}

    def plausible(odd: str, right: str) -> bool:
        if odd == right or size[odd] * ratio > common[right] or odd.casefold() == right.casefold():
            return False
        if re.sub(r"\D", "", odd) != re.sub(r"\D", "", right):
            return False
        a, b = _WORDS.findall(odd.casefold()), _WORDS.findall(right.casefold())
        if len(a) == len(b):
            for x, y in zip(a, b, strict=True):
                # 'Cortland' is not a slip for 'Portland', nor 'Taxman' for 'SanTan'.
                changed = sum(p != q for p, q in zip(x, y, strict=False))
                if x != y and (
                    x[0] != y[0] or (len(x) == len(y) and changed > max(1, len(y) // 4))
                ):
                    return False
        # A different word that other values use as well is a word, not a typing error.
        extra = set(a) - set(b)
        return all(words[w] <= 2 for w in extra)

    # Same length: compare letter by letter.
    by_length: dict[int, list[str]] = {}
    for v in common:
        by_length.setdefault(len(v), []).append(v)
    rare_by_length: dict[int, list[str]] = {}
    for v in rare:
        rare_by_length.setdefault(len(v), []).append(v)
    for length, options in by_length.items():
        odd_ones = rare_by_length.get(length, [])
        if not odd_ones:
            continue
        table = _letters(options, length)
        for odd in odd_ones:
            distance = (table != _letters([odd], length)).sum(axis=1)
            best = int(distance.argmin())
            if distance[best] <= max(1, length // 7) and plausible(odd, options[best]):
                out[odd] = options[best]

    # One letter too many or too few.
    shorter = {v[:i] + v[i + 1 :]: v for v in common for i in range(len(v))}
    for odd in rare:
        if odd in out:
            continue
        right = shorter.get(odd) or next(
            (w for i in range(len(odd)) if (w := odd[:i] + odd[i + 1 :]) in common), None
        )
        if right and plausible(odd, right):
            out[odd] = right
    return out


def _letters(values: list[str], length: int) -> npt.NDArray[np.uint32]:
    joined = "".join(values).encode("utf-32-le")
    return np.frombuffer(joined, dtype=np.uint32).reshape(len(values), length)

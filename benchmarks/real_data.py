"""Check real files whose errors are known, and compare DataQualityKit with other tools.

Every table comes in two versions: as it was found, and corrected by the people who published it.
The cells that differ are the errors. No tool is given any rules or told where to look.

    python benchmarks/real_data.py fetch                # downloads about 100 MB
    python benchmarks/real_data.py run dqk              # needs dataqualitykit
    python benchmarks/real_data.py run ydata            # needs ydata-profiling
    python benchmarks/real_data.py run deepchecks       # needs deepchecks
    python benchmarks/real_data.py table                # prints the comparison
    python benchmarks/real_data.py scores               # score before and after correction

The tools need different versions of pandas, so run each in an environment of its own.

The `seen` files were used to improve the checks, and so were the `government` tables from version
0.5 on. The `unseen` and `fresh` ones were only used to measure the result, so they are the fairer
test. The three `fresh` groups hold the same 79 tables with different kinds of errors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.parse
import urllib.request
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

RAHA = ("BigDaMa/raha", "7be1334b8c7bbdac3f47ef514fb3e1e8c5fc181c")
ED2 = ("BigDaMa/ExampleDrivenErrorDetection", "ae8bc24fc441957d9a29e5fa4cc247f1805d8b4d")
MATELDA = ("LUH-DBS/Matelda", "d180052c80614c57831a42950550d47b00eb513f")
SEEN = ["beers", "flights", "hospital", "movies_1", "rayyan"]
FRESH = {"DGov_NO": "fresh_numbers", "DGov_FD": "fresh_rules", "DGov_Typo": "fresh_typos"}
GROUPS = ["seen", "unseen", "government", *FRESH.values()]
MAX_ROWS = 20_000  # the largest tables are cut to their first rows, for every tool alike

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------- data
def fetch(folder: Path) -> None:
    jobs: list[tuple[Path, str, str]] = []
    for repo, sha in (RAHA, ED2, MATELDA):
        api = f"https://api.github.com/repos/{repo}/git/trees/{sha}?recursive=1"
        with urllib.request.urlopen(api, timeout=60) as r:
            tree = json.load(r)["tree"]
        paths = [item["path"].split("/") for item in tree]
        used = {p[2] for p in paths if p[:2] == ["datasets", "DGov_NTR"] and len(p) > 3}
        for item in tree:
            where = _place(repo, item["path"], used)
            if where:
                url = f"https://raw.githubusercontent.com/{repo}/{sha}/{item['path']}"
                jobs.append((folder / where, urllib.parse.quote(url, safe=":/"), item["sha"]))

    def get(job: tuple[Path, str, str]) -> None:
        path, url, sha = job
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(5):
            if path.exists() and _git_sha(path.read_bytes()) == sha:
                return
            try:
                with urllib.request.urlopen(url, timeout=20) as r:
                    path.write_bytes(r.read())
            except OSError:
                time.sleep(2**attempt)
        raise SystemExit(f"Could not download {url}")

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(get, jobs))
    print(f"{len(jobs)} files in {folder}, all with the right contents")


def _place(repo: str, path: str, used: set[str]) -> str | None:
    """Where a file of one of the repositories goes, or None if it is not used."""
    top, *middle, name = ["", *path.split("/")][-max(2, path.count("/") + 1) :]
    if top != "datasets" or (not middle and repo != ED2[0]):
        return None
    if repo == ED2[0] and name in ("Restaurants_dirty.csv", "Restaurants_clean.csv"):
        return f"unseen/restaurants/{name.removeprefix('Restaurants_')}"
    if name not in ("dirty.csv", "clean.csv"):
        return None
    if repo == RAHA[0] and middle != ["toy"]:
        return f"{'seen' if middle[0] in SEEN else 'unseen'}/{middle[0]}/{name}"
    if repo == MATELDA[0] and middle[0] == "DGov_NTR":
        return f"government/{middle[1]}/{name}"
    if repo == MATELDA[0] and middle[0] in FRESH and middle[1] not in used:
        return f"{FRESH[middle[0]]}/{middle[1]}/{name}"
    return None


def _git_sha(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def load(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """The dirty table, the corrected table, and which cells differ between them."""
    text = [
        pd.read_csv(folder / f"{s}.csv", dtype=str, keep_default_na=False, nrows=MAX_ROWS)
        for s in ("dirty", "clean")
    ]
    if text[0].shape != text[1].shape:
        raise ValueError(f"{folder.name}: the two versions have different shapes")
    dirty, clean = (
        pd.read_csv(folder / f"{s}.csv", low_memory=False, nrows=MAX_ROWS)
        for s in ("dirty", "clean")
    )
    clean.columns = dirty.columns
    # Spaces at the ends are not counted, because the publishers trimmed some files and not others.
    a, b = (t.apply(lambda c: c.str.strip()).to_numpy() for t in text)
    return dirty, clean, a != b


# ---------------------------------------------------------------- tools
Found = dict[str, list[str]]


def run_dqk(df: pd.DataFrame) -> tuple[Found, np.ndarray]:
    from dqk import DQKDataset

    report = DQKDataset.from_dataframe(df).run_checks()
    found: Found = {}
    for i in report.issues:
        if i.column in df.columns and i.severity.value in ("warn", "fail"):
            found.setdefault(i.column, []).append(i.code)
    cells = np.zeros(df.shape, dtype=bool)
    for result in report.results:
        for fault in result.faults:
            if fault.column in df.columns:
                cells[:, df.columns.get_loc(fault.column)] |= fault.mask
    return found, cells


def run_ydata(df: pd.DataFrame) -> tuple[Found, None]:
    from ydata_profiling import ProfileReport

    # Alerts that describe a column without calling it wrong are left out.
    neutral = {"HIGH_CORRELATION", "UNIFORM", "UNIQUE", "HIGH_CARDINALITY", "SEASONAL", "ZEROS"}
    report = ProfileReport(df, progress_bar=False, correlations=None, interactions=None)
    found: Found = {}
    for alert in report.get_description().alerts:
        if alert.column_name in df.columns and alert.alert_type.name not in neutral:
            found.setdefault(alert.column_name, []).append(alert.alert_type.name.lower())
    return found, None


def run_deepchecks(df: pd.DataFrame) -> tuple[Found, None]:
    from deepchecks.tabular import Dataset, checks

    data = Dataset(df, cat_features=[], label=None)
    found: Found = {}

    def add(col: Any, code: str) -> None:
        if col in df.columns:
            found.setdefault(col, []).append(code)

    # Each check is used with the limit from its own default condition.
    for col, single in checks.IsSingleValue().run(data).value.items():
        if single == 1:
            add(col, "single_value")
    for col, share in checks.PercentOfNulls().run(data).value["Percent of nulls in sample"].items():
        if share > 0.05:
            add(col, "nulls")
    for col, kinds in checks.MixedNulls().run(data).value["columns"].items():
        if sum(v["count"] > 0 for v in kinds.values()) > 1:
            add(col, "mixed_nulls")
    for col, mix in checks.MixedDataTypes().run(data).value.items():
        if mix and 0.01 < min(mix.get("strings", 0), mix.get("numbers", 0)) < 0.1:
            add(col, "mixed_data_types")
    for col, variants in checks.StringMismatch().run(data).value["columns"].items():
        if variants:
            add(col, "string_mismatch")
    for col, share in checks.SpecialCharacters().run(data).value.items():
        if share > 0.001:
            add(col, "special_characters")
    for col, out in checks.StringLengthOutOfBounds().run(data).value.items():
        if isinstance(out, dict) and out.get("outliers"):
            add(col, "string_length")
    return found, None


TOOLS = {"dqk": run_dqk, "ydata": run_ydata, "deepchecks": run_deepchecks}


def one(job: tuple[str, str]) -> dict[str, Any]:
    tool, path = job
    folder = Path(path)
    dirty, clean, wrong = load(folder)
    out: dict[str, Any] = {
        "group": folder.parent.name,
        "table": folder.name,
        "columns": dirty.shape[1],
        "bad": [c for c, w in zip(dirty.columns, wrong.any(axis=0), strict=True) if w],
        "wrong_cells": int(wrong.sum()),
    }
    start = time.perf_counter()
    for side, df in (("dirty", dirty), ("clean", clean)):
        try:
            found, cells = TOOLS[tool](df)
        except Exception as e:  # a crash is a result too
            out[f"{side}_error"] = f"{type(e).__name__}: {e}"[:200]
            continue
        out[side] = found
        if side == "dirty" and cells is not None:
            out["marked_cells"] = int(cells.sum())
            out["right_cells"] = int((cells & wrong).sum())
    out["seconds"] = round(time.perf_counter() - start, 2)
    return out


def run(tool: str, data: Path, out: Path, groups: list[str], workers: int) -> None:
    jobs = [(tool, str(p)) for g in groups for p in sorted((data / g).iterdir())]
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(one, jobs))
    out.mkdir(parents=True, exist_ok=True)
    for g in groups:
        chosen = [r for r in rows if r["group"] == g]
        (out / f"{tool}-{g}.json").write_text(json.dumps(chosen, indent=1), "utf-8")


# ---------------------------------------------------------------- results
# A column with one value throughout is worth a note, but it is not an error, whoever says it.
NOTES = {"constant_column", "single_value", "constant"}


def _flags(found: Found | None) -> dict[str, set[str]]:
    flags = {col: set(codes) - NOTES for col, codes in (found or {}).items()}
    return {col: codes for col, codes in flags.items() if codes}


def summarise(rows: list[dict[str, Any]]) -> dict[str, float]:
    """
    ``caught`` counts columns with errors that a tool flags for a reason that is gone once the
    errors are corrected. A flag that stays was about something else. ``false_alarms`` counts flags
    on columns without a single error.

    Plain recall and precision would mislead here: in the government tables three columns out of
    four have errors, so flagging columns at random already looks precise.
    """
    bad = caught = good = alarms = 0
    for r in rows:
        dirty, clean, wrong = _flags(r.get("dirty")), _flags(r.get("clean")), set(r["bad"])
        bad += len(wrong)
        good += r["columns"] - len(wrong)
        caught += sum(bool(dirty.get(c, set()) - clean.get(c, set())) for c in wrong)
        alarms += len(set(dirty) - wrong)
    return {
        "tables": len(rows),
        "columns_with_errors": bad,
        "caught": caught,
        "columns_without_errors": good,
        "false_alarms": alarms,
        "crashed": sum("dirty_error" in r or "clean_error" in r for r in rows),
    }


def table(out: Path) -> None:
    results = {}
    for path in sorted(out.glob("*-*.json")):
        s = summarise(json.loads(path.read_text("utf-8")))
        results[path.stem] = s
        print(
            f"{path.stem:24} caught {s['caught']:>4} of {s['columns_with_errors']:<5}"
            f"({s['caught'] / s['columns_with_errors']:.0%})   false alarms {s['false_alarms']:>3} "
            f"of {s['columns_without_errors']:<4}"
            f"({s['false_alarms'] / s['columns_without_errors']:.0%})   crashed {s['crashed']}"
        )
    (out / "summary.json").write_text(json.dumps(results, indent=1), "utf-8")


def _scores(path: str) -> tuple[float, float]:
    from dqk import DQKDataset

    dirty, clean, _ = load(Path(path))
    before, after = (
        DQKDataset.from_dataframe(t).run_checks().score.overall for t in (dirty, clean)
    )
    return before, after


def scores(data: Path, workers: int) -> None:
    """Does a file score higher once its errors are corrected?"""
    paths = [str(p) for g in GROUPS for p in sorted((data / g).iterdir())]
    with ProcessPoolExecutor(workers) as pool:
        pairs = list(pool.map(_scores, paths))
    up = sum(a < b for a, b in pairs)
    same = sum(a == b for a, b in pairs)
    print(f"{len(pairs)} tables: {up} score higher once corrected, {same} the same, ", end="")
    print(f"{len(pairs) - up - same} lower")
    before, after = (np.median(side) for side in zip(*pairs, strict=True))
    print(f"median score {before:.0f} as found, {after:.0f} corrected")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("action", choices=["fetch", "run", "table", "scores"])
    parser.add_argument("tool", nargs="?", choices=list(TOOLS))
    parser.add_argument("--data", type=Path, default=Path.home() / ".cache/dqk-benchmark/data")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "out")
    parser.add_argument("--group", action="append", choices=GROUPS)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.action == "fetch":
        fetch(args.data)
    elif args.action == "table":
        table(args.out)
    elif args.action == "scores":
        scores(args.data, args.workers)
    elif args.tool is None:
        parser.error("say which tool to run")
    else:
        groups = args.group or GROUPS
        run(args.tool, args.data, args.out, groups, args.workers)


if __name__ == "__main__":
    main()

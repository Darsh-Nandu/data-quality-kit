"""Check real files whose errors are known, and compare DataQualityKit with other tools.

Every table comes in two versions: as it was found, and corrected by the people who published it.
The cells that differ are the errors. No tool is given any rules or told where to look.

    python benchmarks/real_data.py fetch                # downloads about 100 MB
    python benchmarks/real_data.py run dqk              # needs dataqualitykit
    python benchmarks/real_data.py run ydata            # needs ydata-profiling
    python benchmarks/real_data.py run deepchecks       # needs deepchecks
    python benchmarks/real_data.py table                # prints the comparison

The tools need different versions of pandas, so run each in an environment of its own.

The five `seen` files were used while the checks were improved. The `unseen` ones were only used to
measure the result, so they are the fairer test.
"""

from __future__ import annotations

import argparse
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

RAW = "https://raw.githubusercontent.com"
RAHA = "BigDaMa/raha/7be1334b8c7bbdac3f47ef514fb3e1e8c5fc181c"
ED2 = "BigDaMa/ExampleDrivenErrorDetection/ae8bc24fc441957d9a29e5fa4cc247f1805d8b4d"
MATELDA = ("LUH-DBS/Matelda", "d180052c80614c57831a42950550d47b00eb513f")
SEEN = ["beers", "flights", "hospital", "movies_1", "rayyan"]
MAX_ROWS = 20_000  # the largest tables are cut to their first rows, for every tool alike

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------- data
def fetch(folder: Path) -> None:
    jobs: dict[Path, str] = {}
    for name in [*SEEN, "tax"]:
        for side in ("dirty", "clean"):
            where = "seen" if name in SEEN else "unseen"
            jobs[folder / where / name / f"{side}.csv"] = f"{RAHA}/datasets/{name}/{side}.csv"
    for side in ("dirty", "clean"):
        path = folder / "unseen" / "restaurants" / f"{side}.csv"
        jobs[path] = f"{ED2}/datasets/Restaurants_{side}.csv"
    repo, sha = MATELDA
    with urllib.request.urlopen(
        f"https://api.github.com/repos/{repo}/git/trees/{sha}?recursive=1"
    ) as r:
        tree = json.load(r)["tree"]
    for item in tree:
        parts = item["path"].split("/")
        if parts[:2] == ["datasets", "DGov_NTR"] and parts[-1] in ("dirty.csv", "clean.csv"):
            jobs[folder / "government" / parts[2] / parts[-1]] = f"{repo}/{sha}/{item['path']}"

    def get(job: tuple[Path, str]) -> None:
        path, url = job
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(5):
            if path.exists():
                return
            try:
                with urllib.request.urlopen(f"{RAW}/{urllib.parse.quote(url)}", timeout=20) as r:
                    part = path.with_suffix(".part")
                    part.write_bytes(r.read())
                    part.rename(path)
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(2**attempt)

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(get, jobs.items()))
    print(f"{len(jobs)} files in {folder}")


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
def summarise(rows: list[dict[str, Any]]) -> dict[str, float]:
    bad = hit = flagged = clean_flags = n_clean = 0
    for r in rows:
        found = set(r.get("dirty", {}))
        bad += len(r["bad"])
        hit += len(found & set(r["bad"]))
        flagged += len(found)
        clean_flags += len(r.get("clean", {}))
        n_clean += r["columns"]
    out = {
        "tables": len(rows),
        "bad_columns": bad,
        "found": hit,
        "recall": hit / max(1, bad),
        "precision": hit / max(1, flagged),
        "flagged_in_corrected": clean_flags / max(1, n_clean),
        "crashed": sum("dirty_error" in r or "clean_error" in r for r in rows),
        "seconds": sum(r["seconds"] for r in rows),
    }
    if any("marked_cells" in r for r in rows):
        right = sum(r.get("right_cells", 0) for r in rows)
        out["cell_recall"] = right / max(1, sum(r["wrong_cells"] for r in rows))
        out["cell_precision"] = right / max(1, sum(r.get("marked_cells", 0) for r in rows))
    return {k: round(v, 4) for k, v in out.items()}


def table(out: Path) -> None:
    for path in sorted(out.glob("*-*.json")):
        rows = json.loads(path.read_text("utf-8"))
        s = summarise(rows)
        print(
            f"{path.stem:28} columns found {s['found']:>4}/{s['bad_columns']:<4} "
            f"recall {s['recall']:.0%}  precision {s['precision']:.0%}  "
            f"flagged after correction {s['flagged_in_corrected']:.0%}  "
            f"crashed {s['crashed']}  {s['seconds']:.0f} s"
            + (
                f"  | cells: recall {s['cell_recall']:.0%} precision {s['cell_precision']:.0%}"
                if "cell_recall" in s
                else ""
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("action", choices=["fetch", "run", "table"])
    parser.add_argument("tool", nargs="?", choices=list(TOOLS))
    parser.add_argument("--data", type=Path, default=Path.home() / ".cache" / "dqk-benchmark")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "real")
    parser.add_argument("--group", action="append", choices=["seen", "unseen", "government"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.action == "fetch":
        fetch(args.data)
    elif args.action == "table":
        table(args.out)
    elif args.tool is None:
        parser.error("say which tool to run")
    else:
        groups = args.group or ["seen", "unseen", "government"]
        run(args.tool, args.data, args.out, groups, args.workers)


if __name__ == "__main__":
    main()

"""Loading data from files, SQL, the Hugging Face Hub or memory, and inferring its schema."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from dqk.core.schema import ColumnDtype, ColumnMeta, ColumnRole, DatasetSchema


class LoadError(ValueError):
    """The data could not be read. The message is written for the person running the check."""


# ---------------------------------------------------------------- schema inference

# A text column counts as numeric (or dates) when at least this share of its values can be read
# that way. The rest are then reported as invalid instead of hiding the column's real type.
MOSTLY = 0.8
_SAMPLE = 20_000

_LABEL_NAME = re.compile(
    r"^(labels?|target|class|y|ground_truth|outcome|churn(ed)?|(is_)?fraud|survived|species|"
    r"diagnosis|sentiment)$",
    re.IGNORECASE,
)
_ID_NAME = re.compile(r"(^|_)(id|uuid|guid|key)$|[a-z]I[dD]$")
_DATE_LIKE = re.compile(r"^\s*(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})")
_BOOL_WORDS = {"true", "false", "yes", "no", "t", "f", "y", "n"}


def _infer_dtype(series: pd.Series) -> ColumnDtype:
    types = pd.api.types
    if types.is_bool_dtype(series):
        return ColumnDtype.BOOLEAN
    if types.is_integer_dtype(series):
        return ColumnDtype.INTEGER
    if types.is_float_dtype(series):
        whole = series.dropna()
        # pandas turns integer columns with gaps into floats
        if series.isna().any() and len(whole) and np.isfinite(whole).all():
            return ColumnDtype.INTEGER if (whole % 1 == 0).all() else ColumnDtype.FLOAT
        return ColumnDtype.FLOAT
    if types.is_datetime64_any_dtype(series):
        return ColumnDtype.DATETIME
    if isinstance(series.dtype, pd.CategoricalDtype):
        return ColumnDtype.CATEGORY

    values = series.dropna()
    if values.empty:
        return ColumnDtype.UNKNOWN
    if len(values) > _SAMPLE:
        values = values.sample(_SAMPLE, random_state=0)
    if all(isinstance(v, (list, tuple, np.ndarray)) for v in values.head(20)):
        return ColumnDtype.EMBEDDING

    text = values.astype(str).str.strip()
    if text.str.lower().isin(_BOOL_WORDS).mean() >= MOSTLY:
        return ColumnDtype.BOOLEAN
    numbers = pd.to_numeric(text, errors="coerce")
    if numbers.notna().mean() >= MOSTLY:
        if text.str.match(r"0\d").mean() > 0.01:  # zip codes and phone numbers are not quantities
            return ColumnDtype.STRING
        found = numbers.dropna()
        return ColumnDtype.INTEGER if (found % 1 == 0).all() else ColumnDtype.FLOAT
    if text.str.match(_DATE_LIKE).mean() >= MOSTLY:
        return ColumnDtype.DATETIME
    return ColumnDtype.STRING


def _infer_role(series: pd.Series, dtype: ColumnDtype, n_unique: int | None) -> ColumnRole:
    name = str(series.name)
    present = int(series.notna().sum())
    distinct = (n_unique or 0) / present if present else 0.0

    if _LABEL_NAME.match(name) and (distinct < 0.5 or present < 20):
        return ColumnRole.LABEL
    # A column such as product_id repeats by design in an orders table, so a name is not enough.
    if _ID_NAME.search(name) and (distinct >= 0.9 or name.lower() == "id"):
        return ColumnRole.ID
    if dtype == ColumnDtype.DATETIME:
        return ColumnRole.TIMESTAMP
    if dtype == ColumnDtype.STRING:
        sample = series.dropna().astype(str).head(1000)
        words = float(sample.str.split().str.len().mean()) if len(sample) else 0.0
        if words >= 5:
            return ColumnRole.TEXT
        if distinct >= 0.99 and present > 50 and words < 1.5:
            return ColumnRole.ID
    if dtype in (ColumnDtype.UNKNOWN, ColumnDtype.EMBEDDING):
        return ColumnRole.UNKNOWN
    return ColumnRole.FEATURE


def _build_column_meta(series: pd.Series) -> ColumnMeta:
    dtype = _infer_dtype(series)
    try:
        n_unique: int | None = int(series.nunique(dropna=True))
    except TypeError:  # lists and arrays cannot be counted
        n_unique = None
    n_missing = int(series.isna().sum())
    return ColumnMeta(
        name=str(series.name),
        dtype=dtype,
        role=_infer_role(series, dtype, n_unique),
        nullable=n_missing > 0,
        n_unique=n_unique,
        n_missing=n_missing,
    )


def infer_schema(df: pd.DataFrame, source: str = "unknown", fmt: str = "unknown") -> DatasetSchema:
    return DatasetSchema(
        n_rows=len(df),
        n_cols=df.shape[1],
        columns=[_build_column_meta(df[c]) for c in df.columns],
        source=source,
        format=fmt,
    )


# ---------------------------------------------------------------- reading

_SUFFIXES = {
    ".csv": "csv",
    ".tsv": "tsv",
    ".txt": "csv",
    ".json": "json",
    ".jsonl": "json",
    ".ndjson": "json",
    ".parquet": "parquet",
    ".pq": "parquet",
}


def _need(extra: str, what: str) -> LoadError:
    return LoadError(f"{what} needs an extra: pip install 'dataqualitykit[{extra}]'")


def _read_json(path: Any, **kwargs: Any) -> pd.DataFrame:
    text = path.read() if hasattr(path, "read") else Path(path).read_bytes()
    if isinstance(text, bytes):
        text = text.decode("utf-8-sig")
    from io import StringIO

    lines = not text.lstrip().startswith("[")
    return pd.read_json(StringIO(text), lines=lines, **kwargs)


def _read_huggingface(dataset_id: str, split: str, **kwargs: Any) -> pd.DataFrame:
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise _need("hf", "Loading from the Hugging Face Hub") from e
    frame: pd.DataFrame = load_dataset(dataset_id, split=split, **kwargs).to_pandas()
    return frame


def _read_sql(url: str, query: str, **kwargs: Any) -> pd.DataFrame:
    try:
        from sqlalchemy import create_engine, text
    except ImportError as e:
        raise _need("sql", "Reading from a database") from e
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            return pd.read_sql(text(query), conn, **kwargs)
    finally:
        engine.dispose()


def guess_format(source: str) -> str:
    """Work out the format from a path or URL."""
    if source.startswith("hf://"):
        return "hf"
    if "://" in source and not source.startswith(("http://", "https://", "file://", "s3://")):
        return "sql"
    name = urlsplit(source).path if "://" in source else source
    for suffix in reversed(Path(name).suffixes):  # handles names like data.csv.gz
        if suffix.lower() in _SUFFIXES:
            return _SUFFIXES[suffix.lower()]
    raise LoadError(
        f"Cannot tell what format '{source}' is. Pass --format csv, json, parquet, sql or hf."
    )


def read(source: Any, fmt: str, **kwargs: Any) -> pd.DataFrame:
    """Read a path or an open binary file, turning parser errors into clear messages."""
    try:
        if fmt == "csv":
            return pd.read_csv(source, low_memory=False, **kwargs)
        if fmt == "tsv":
            return pd.read_csv(source, sep="\t", low_memory=False, **kwargs)
        if fmt in ("json", "jsonl"):
            return _read_json(source, **kwargs)
        if fmt in ("parquet", "pq"):
            return pd.read_parquet(source, **kwargs)
    except FileNotFoundError as e:
        raise LoadError(f"File not found: {source}") from e
    except IsADirectoryError as e:
        raise LoadError(f"'{source}' is a folder, not a file.") from e
    except pd.errors.EmptyDataError as e:
        raise LoadError("The file is empty.") from e
    except ImportError as e:
        raise _need("parquet", "Reading Parquet") from e
    except UnicodeDecodeError as e:
        raise LoadError("The file is not UTF-8. Try passing encoding='latin-1'.") from e
    except (pd.errors.ParserError, ValueError, OSError) as e:
        raise LoadError(f"Could not read this as {fmt}: {e}") from e
    raise LoadError(f"Unsupported format '{fmt}'. Use csv, tsv, json, parquet, sql or hf.")


def load(
    source: Any,
    *,
    format: str | None = None,
    split: str = "train",
    sql_query: str = "SELECT * FROM data",
    **kwargs: Any,
) -> tuple[pd.DataFrame, str, str]:
    """Return ``(dataframe, label, format)`` for any supported source."""
    if isinstance(source, pd.DataFrame):
        return source, "dataframe", "dataframe"
    if type(source).__module__.startswith("polars"):
        return source.to_pandas(), "polars_dataframe", "polars"

    text = str(source)
    fmt = (format or guess_format(text)).lower()
    if fmt == "hf":
        name = text.removeprefix("hf://")
        return _read_huggingface(name, split, **kwargs), name, "hf"
    if fmt == "sql":
        parts = urlsplit(text)  # never keep the username or password
        label = f"{parts.scheme}://{parts.hostname or ''}{parts.path}"
        return _read_sql(text, sql_query, **kwargs), label, "sql"
    return read(text, fmt, **kwargs), text, fmt

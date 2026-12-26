from __future__ import annotations

import gzip
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dqk import DQKDataset, LoadError
from dqk.core.loader import guess_format
from dqk.core.schema import ColumnDtype, ColumnRole


def dtype_of(values: list[object], name: str = "x") -> ColumnDtype:
    return DQKDataset.from_dataframe(pd.DataFrame({name: values})).schema.column(name).dtype


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([1, 2, 3], ColumnDtype.INTEGER),
        ([1, None, 3], ColumnDtype.INTEGER),
        ([1.5, None, 3], ColumnDtype.FLOAT),
        (["1"] * 9 + ["unknown"], ColumnDtype.INTEGER),
        (["1.5"] * 9 + ["unknown"], ColumnDtype.FLOAT),
        (["2024-01-05"] * 9 + ["never"], ColumnDtype.DATETIME),
        (["yes", "no"] * 5, ColumnDtype.BOOLEAN),
        (["00501", "10001", "02139"] * 4, ColumnDtype.STRING),
        (["a", "b"] * 5, ColumnDtype.STRING),
        ([[0.1, 0.2], [0.3, 0.4]], ColumnDtype.EMBEDDING),
        ([None, None], ColumnDtype.UNKNOWN),
    ],
)
def test_type_inference(values: list[object], expected: ColumnDtype) -> None:
    assert dtype_of(values) == expected


def test_roles(customers: pd.DataFrame) -> None:
    schema = DQKDataset.from_dataframe(customers).schema
    roles = {c.name: c.role for c in schema.columns}
    assert roles["customer_id"] == ColumnRole.ID
    assert roles["signup_date"] == ColumnRole.TIMESTAMP
    assert roles["feedback"] == ColumnRole.TEXT
    assert roles["churned"] == ColumnRole.LABEL
    assert roles["age"] == ColumnRole.FEATURE


def test_foreign_key_is_not_an_id() -> None:
    df = pd.DataFrame({"product_id": [1, 2, 3, 4] * 50, "daytime_minutes": range(200)})
    roles = {c.name: c.role for c in DQKDataset.from_dataframe(df).schema.columns}
    assert roles == {"product_id": ColumnRole.FEATURE, "daytime_minutes": ColumnRole.FEATURE}


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("a.csv", "csv"),
        ("a.csv.gz", "csv"),
        ("A.TSV", "tsv"),
        ("https://x.org/a.parquet?v=1", "parquet"),
        ("hf://user/name", "hf"),
        ("postgresql://u:p@host/db", "sql"),
    ],
)
def test_guess_format(source: str, expected: str) -> None:
    assert guess_format(source) == expected


def test_every_file_format_reads_the_same(customers: pd.DataFrame, tmp_path: Path) -> None:
    df = customers.head(50)
    df.to_csv(tmp_path / "a.csv", index=False)
    df.to_csv(tmp_path / "a.tsv", index=False, sep="\t")
    df.to_csv(tmp_path / "a.csv.gz", index=False)
    df.to_parquet(tmp_path / "a.parquet")
    df.to_json(tmp_path / "a.json", orient="records")
    df.to_json(tmp_path / "a.jsonl", orient="records", lines=True)
    for file in sorted(tmp_path.glob("a.*")):
        assert DQKDataset.load(file).shape == df.shape, file.name


def test_json_with_leading_whitespace(tmp_path: Path) -> None:
    (tmp_path / "a.json").write_text('\n  [{"x": 1}, {"x": 2}]')
    assert len(DQKDataset.load(tmp_path / "a.json")) == 2


def test_sql_source_hides_the_password(tmp_path: Path) -> None:
    pd.DataFrame({"x": [1, 2]}).to_sql("data", sqlite3.connect(tmp_path / "d.db"), index=False)
    ds = DQKDataset.from_sql(f"sqlite:///{tmp_path / 'd.db'}", "SELECT * FROM data WHERE x > 1")
    assert len(ds) == 1
    from dqk.core import loader

    original = loader._read_sql
    try:
        loader._read_sql = lambda *a, **k: pd.DataFrame({"x": [1]})
        source = DQKDataset.load("postgresql://me:secret@db.host/shop").schema.source
    finally:
        loader._read_sql = original
    assert source == "postgresql://db.host/shop"


def test_polars() -> None:
    pl = pytest.importorskip("polars")
    assert DQKDataset.from_dataframe(pl.DataFrame({"x": [1, 2]})).shape == (2, 1)


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("missing.csv", None, "not found"),
        ("empty.csv", b"", "empty"),
        ("a.xlsx", b"x", "Cannot tell"),
        ("a.csv", b"x\n\xff\xfe\xfa", "UTF-8"),
        ("a.json", b"[{", "Could not read"),
        ("a.parquet", b"nope", "Could not read"),
    ],
)
def test_bad_files_give_clear_errors(
    tmp_path: Path, name: str, content: bytes | None, message: str
) -> None:
    if content is not None:
        (tmp_path / name).write_bytes(content)
    with pytest.raises(LoadError, match=message):
        DQKDataset.load(tmp_path / name)


def test_gzip_upload_and_duplicate_headers() -> None:
    from dqk import api

    report = api.check("a.csv.gz", gzip.compress(b"x,y\n1,2\n3,4\n"))
    assert report["n_rows"] == 2
    ds = DQKDataset.from_dataframe(pd.DataFrame([[1, 2], [3, 4]], columns=["a", "a"]))
    assert ds.columns == ["a", "a.1"]


def test_placeholders() -> None:
    df = pd.DataFrame(
        {
            "code": ["a", "?", "N/A", "b"] * 10,
            "days": [1, 2, -999, 4] * 10,
            "year": [2001, 2005, 1999, 2010] * 10,
        }
    )
    ds = DQKDataset.from_dataframe(df)
    assert ds.placeholder_mask("code").sum() == 20
    assert ds.placeholder_mask("days").sum() == 10
    assert ds.placeholder_mask("year").sum() == 0


def test_sample_and_select_keep_a_correct_schema(customers: pd.DataFrame) -> None:
    ds = DQKDataset.from_dataframe(customers)
    assert ds.sample(10).schema.n_rows == 10
    assert ds.select_columns(["age"]).schema.n_cols == 1
    assert "customer_id" in ds._repr_html_()
    assert np.isclose(ds.numeric("age").mean(), customers["age"].mean())

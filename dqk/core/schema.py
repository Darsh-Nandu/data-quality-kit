"""Column types, roles and the dataset schema."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, model_validator


class ColumnDtype(str, Enum):
    """Canonical column data types used across DQK."""

    INTEGER = "integer"
    FLOAT = "float"
    STRING = "string"
    BOOLEAN = "boolean"
    DATETIME = "datetime"
    CATEGORY = "category"
    EMBEDDING = "embedding"  # lists or arrays
    UNKNOWN = "unknown"


class ColumnRole(str, Enum):
    """Semantic role of a column in an ML context."""

    FEATURE = "feature"
    LABEL = "label"
    ID = "id"
    TEXT = "text"
    TIMESTAMP = "timestamp"
    UNKNOWN = "unknown"


class ColumnMeta(BaseModel):
    """What is known about one column. Inferred on load; a contract can override type and role."""

    name: str
    dtype: ColumnDtype = ColumnDtype.UNKNOWN
    role: ColumnRole = ColumnRole.UNKNOWN
    nullable: bool = True
    n_unique: int | None = None
    n_missing: int | None = None
    n_rows: int | None = None

    @property
    def missing_rate(self) -> float | None:
        if self.n_missing is None or not self.n_rows:
            return None
        return self.n_missing / self.n_rows


class DatasetSchema(BaseModel):
    n_rows: int
    n_cols: int
    columns: list[ColumnMeta]
    source: str = "unknown"
    format: str = "unknown"

    @model_validator(mode="after")
    def _share_n_rows(self) -> DatasetSchema:
        for col in self.columns:
            col.n_rows = self.n_rows
        return self

    def column(self, name: str) -> ColumnMeta:
        for col in self.columns:
            if col.name == name:
                return col
        raise KeyError(f"No column named '{name}'. Columns: {[c.name for c in self.columns]}")

    @property
    def label_columns(self) -> list[ColumnMeta]:
        return [c for c in self.columns if c.role == ColumnRole.LABEL]

    @property
    def feature_columns(self) -> list[ColumnMeta]:
        return [c for c in self.columns if c.role == ColumnRole.FEATURE]

    @property
    def text_columns(self) -> list[ColumnMeta]:
        return [c for c in self.columns if c.role == ColumnRole.TEXT]

"""Check uploaded bytes. The local server and the in-browser demo both go through here."""

from __future__ import annotations

from io import BytesIO
from typing import Any

from dqk.core.contract import Contract, ContractError
from dqk.core.dataset import DQKDataset
from dqk.core.loader import LoadError, guess_format, read
from dqk.drift import compare_datasets


def _open(name: str, data: bytes, contract: Contract | None = None) -> DQKDataset:
    fmt = guess_format(name)
    if fmt in ("sql", "hf"):
        raise LoadError("Upload a CSV, TSV, JSON or Parquet file.")
    options = {"compression": "gzip"} if name.lower().endswith(".gz") and fmt != "json" else {}
    df = read(BytesIO(data), fmt, **options)
    if df.shape[1] == 0:
        raise LoadError("The file has no columns.")
    dataset = DQKDataset.load(df, name=name, contract=contract)
    dataset.schema.format = fmt
    return dataset


def _contract(text: str | None) -> Contract | None:
    if not text or not text.strip():
        return None
    contract = Contract.parse(text)
    if contract.plugins:
        # Plugins run code, and this text may not come from the person who owns the machine.
        raise ContractError("Contracts with plugins only run from the command line.")
    return contract


def check(
    name: str, data: bytes, contract: str | None = None, label: str | None = None
) -> dict[str, Any]:
    """Run every check on one file and return the report as plain data."""
    return _open(name, data, _contract(contract)).run_checks(label_col=label or None).to_dict()


def compare(
    ref_name: str, ref: bytes, cur_name: str, cur: bytes, contract: str | None = None
) -> dict[str, Any]:
    """Compare two files and return the drift report as plain data."""
    rules = _contract(contract)
    return compare_datasets(_open(ref_name, ref, rules), _open(cur_name, cur, rules)).to_dict()


def draft_contract(name: str, data: bytes) -> str:
    """Suggest a contract that this file would meet."""
    return Contract.infer(_open(name, data)).to_yaml()

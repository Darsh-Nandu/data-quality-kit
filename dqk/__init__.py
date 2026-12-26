"""DataQualityKit: find out what is wrong with a dataset before your model does."""

from dqk.checks.base import BaseCheck, CheckResult, CheckSeverity
from dqk.checks.registry import register_check
from dqk.core.contract import Contract, ContractError
from dqk.core.dataset import DQKDataset
from dqk.core.loader import LoadError
from dqk.drift import DriftReport, DriftSeverity, compare_datasets
from dqk.scoring.scorer import QualityReport

__version__ = "0.2.0"

__all__ = [
    "BaseCheck",
    "CheckResult",
    "CheckSeverity",
    "Contract",
    "ContractError",
    "DQKDataset",
    "DriftReport",
    "DriftSeverity",
    "LoadError",
    "QualityReport",
    "__version__",
    "compare_datasets",
    "register_check",
]

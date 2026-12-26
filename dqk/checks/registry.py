"""The check registry, including loading your own checks."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dqk.checks.base import BaseCheck
from dqk.checks.completeness import CompletenessCheck
from dqk.checks.consistency import ConsistencyCheck
from dqk.checks.distribution import DistributionCheck
from dqk.checks.label_quality import LabelQualityCheck
from dqk.checks.text_quality import TextQualityCheck
from dqk.checks.uniqueness import UniquenessCheck
from dqk.checks.validity import ValidityCheck
from dqk.core.contract import ContractError

if TYPE_CHECKING:
    from dqk.core.contract import Contract

_BUILT_IN: tuple[type[BaseCheck], ...] = (
    CompletenessCheck,
    ValidityCheck,
    ConsistencyCheck,
    UniquenessCheck,
    DistributionCheck,
    TextQualityCheck,
    LabelQualityCheck,
)
_REGISTRY: dict[str, type[BaseCheck]] = {c.name: c for c in _BUILT_IN}


def register_check(cls: type[BaseCheck]) -> type[BaseCheck]:
    """Class decorator that adds a check to every run from now on."""
    if not cls.name or cls.name == BaseCheck.name:
        raise ValueError(f"{cls.__name__} needs its own 'name'.")
    _REGISTRY[cls.name] = cls
    return cls


def unregister_check(name: str) -> None:
    if name in {c.name for c in _BUILT_IN}:
        raise ValueError(f"'{name}' is built in. Turn it off in the contract instead.")
    _REGISTRY.pop(name, None)


def registry() -> dict[str, type[BaseCheck]]:
    return dict(_REGISTRY)


def available_checks() -> list[str]:
    return list(_REGISTRY)


def load_plugins(paths: list[str], base: Path | None = None) -> None:
    """Import plugin files or modules, so that their ``@register_check`` classes are added.

    This runs their code. Only load contracts you trust.
    """
    for path in paths:
        try:
            if path.endswith(".py"):
                file = (base or Path()) / path
                spec = importlib.util.spec_from_file_location(f"dqk_plugin_{file.stem}", file)
                if spec is None or spec.loader is None:
                    raise ImportError(f"cannot load {file}")
                spec.loader.exec_module(importlib.util.module_from_spec(spec))
            else:
                importlib.import_module(path)
        except Exception as e:
            raise ContractError(f"Plugin '{path}' failed to load: {e}") from e


def build_checks(names: list[str] | None, contract: Contract) -> list[BaseCheck]:
    """Create the checks to run, with the contract's settings applied."""
    options = contract.check_options()
    unknown = [n for n in [*(names or []), *contract.checks] if n not in _REGISTRY]
    if unknown:
        raise ContractError(
            f"Unknown check '{unknown[0]}'. Available: {', '.join(available_checks())}"
        )
    chosen = names or [n for n in _REGISTRY if contract.checks.get(n) is not False]
    built = []
    for name in chosen:
        cls, kwargs = _REGISTRY[name], options.get(name, {})
        accepted = inspect.signature(cls).parameters
        bad = [k for k in kwargs if k not in accepted]
        if bad:
            raise ContractError(
                f"'{name}' has no option '{bad[0]}'. Options: {', '.join(accepted) or 'none'}"
            )
        built.append(_make(cls, kwargs))
    return built


def _make(cls: type[BaseCheck], kwargs: dict[str, Any]) -> BaseCheck:
    return cls(**kwargs)

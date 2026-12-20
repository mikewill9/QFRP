"""Factor registry: look a factor up by name.

Why it exists: the experiment runner (``quantlab.backtest.workbench``) reads
a factor NAME from a config file. Without a registry the runner would need
an ``if name == ...`` branch, or an edit to a dict inside the runner, for
every new factor. With it, a factor file registers itself once::

    register_factor("my_factor", lambda: MyFactor(window=63))

and the runner can build it from the name alone. The module must also be
imported in ``research/factors/__init__.py`` (as every factor already is),
because registration happens when the file is imported.

A *builder* is a function that takes no arguments and returns a fresh
factor, so the parameters are fixed at registration time. That matters for
honest research: one name means one exact configuration. A different
window is a different hypothesis and should get a different name.

The 11 standard price factors are registered by
``quantlab.backtest.pipeline`` from its ``PRICE_FACTOR_BUILDERS`` dict, which
stays the single source of their names and parameters. Registering a new
factor does NOT add it to that dict, so the app's menu and the
``run_permutations.py`` grid are unaffected.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from quantlab.exceptions import ConfigError
from quantlab.research.factors.base import Factor

__all__ = ["build_factor", "register_factor", "registered_factors"]

_NAME_PATTERN = re.compile(r"[a-z][a-z0-9_]*")
_REGISTRY: dict[str, Callable[[], Factor]] = {}


def register_factor(name: str, builder: Callable[[], Factor]) -> None:
    """Register ``builder`` under ``name``.

    Raises ConfigError on a malformed name or a name that is already taken;
    silently replacing a factor would let two different definitions share
    one ledger name.
    """
    if not isinstance(name, str) or not _NAME_PATTERN.fullmatch(name):
        raise ConfigError(
            f"factor name must be lowercase letters, digits and underscores, "
            f"starting with a letter; got {name!r}"
        )
    if not callable(builder):
        raise ConfigError(f"builder for factor {name!r} must be callable, got {builder!r}")
    if name in _REGISTRY:
        raise ConfigError(f"factor {name!r} is already registered")
    _REGISTRY[name] = builder


def registered_factors() -> list[str]:
    """Every registered factor name, sorted."""
    return sorted(_REGISTRY)


def build_factor(name: str) -> Factor:
    """A fresh instance of the factor registered under ``name``."""
    if name not in _REGISTRY:
        raise ConfigError(
            f"unknown factor {name!r}; registered factors: {registered_factors()}. "
            "A new factor must call register_factor(...) in its own file, and that "
            "file must be imported in src/quantlab/research/factors/__init__.py."
        )
    factor = _REGISTRY[name]()
    if not isinstance(factor, Factor):
        raise ConfigError(
            f"builder for factor {name!r} returned {type(factor).__name__}, not a Factor"
        )
    return factor

"""The factor registry: look a factor up by name."""

from __future__ import annotations

import pytest

from quantlab.backtest.pipeline import PRICE_FACTOR_BUILDERS
from quantlab.exceptions import ConfigError
from quantlab.research import Momentum
from quantlab.research.factors import registry
from quantlab.research.factors.registry import (
    build_factor,
    register_factor,
    registered_factors,
)

# What the 11 catalog names built on the day the registry was added. If a
# name or a parameter changes, the shipped permutation results no longer
# describe the factor of that name.
CATALOG_PARAMS = {
    "momentum": {"lookback": 252, "skip": 21, "min_history": 253},
    "ts_momentum": {"lookback": 126, "min_history": 127},
    "st_reversal": {"lookback": 5, "min_history": 6},
    "price_to_ma": {"window": 21, "min_history": 21},
    "realized_vol": {"window": 63, "estimator": "cc", "invert": True, "min_history": 64},
    "ewma_vol": {"halflife": 32.0, "invert": True, "min_history": 33},
    "market_beta": {"window": 63, "invert": True, "min_history": 64},
    "pca_reversal": {
        "window": 126,
        "n_components": 3,
        "stride": 21,
        "resid_lookback": 5,
        "min_history": 131,
    },
    "amihud_illiquidity": {"window": 21, "min_history": 22},
    "dollar_volume": {"window": 21, "min_history": 21},
    "roll_spread": {"window": 21, "min_history": 23},
}


@pytest.fixture
def scratch_registry(monkeypatch):
    """A copy of the registry that the test may add to without leaking."""
    monkeypatch.setattr(registry, "_REGISTRY", dict(registry._REGISTRY))


def test_catalog_keeps_its_names_and_parameters():
    assert list(PRICE_FACTOR_BUILDERS) == list(CATALOG_PARAMS)
    for name, params in CATALOG_PARAMS.items():
        assert PRICE_FACTOR_BUILDERS[name]().params == params, name


def test_every_catalog_factor_is_registered_under_the_same_builder():
    assert set(PRICE_FACTOR_BUILDERS) <= set(registered_factors())
    for name, builder in PRICE_FACTOR_BUILDERS.items():
        assert registry._REGISTRY[name] is builder
        assert build_factor(name).params == CATALOG_PARAMS[name]


def test_build_returns_a_fresh_factor_each_time():
    assert build_factor("momentum") is not build_factor("momentum")


def test_register_then_build_without_touching_the_catalog(scratch_registry):
    register_factor("slow_momentum", lambda: Momentum(lookback=126, skip=5))
    factor = build_factor("slow_momentum")
    assert isinstance(factor, Momentum)
    assert (factor.lookback, factor.skip) == (126, 5)
    assert "slow_momentum" in registered_factors()
    assert "slow_momentum" not in PRICE_FACTOR_BUILDERS  # app menu and runner grid unaffected


def test_duplicate_name_raises(scratch_registry):
    with pytest.raises(ConfigError, match="already registered"):
        register_factor("momentum", lambda: Momentum())


@pytest.mark.parametrize("bad", ["", "Momentum", "has space", "9lives", "dash-ed", None])
def test_malformed_name_raises(scratch_registry, bad):
    with pytest.raises(ConfigError, match="factor name"):
        register_factor(bad, lambda: Momentum())


def test_non_callable_builder_raises(scratch_registry):
    with pytest.raises(ConfigError, match="callable"):
        register_factor("not_a_builder", Momentum())  # an instance, not a builder


def test_unknown_name_lists_what_is_registered():
    with pytest.raises(ConfigError, match="unknown factor 'nope'") as info:
        build_factor("nope")
    assert "momentum" in str(info.value)
    assert "__init__.py" in str(info.value)


def test_builder_must_return_a_factor(scratch_registry):
    register_factor("broken", lambda: "not a factor")
    with pytest.raises(ConfigError, match="not a Factor"):
        build_factor("broken")

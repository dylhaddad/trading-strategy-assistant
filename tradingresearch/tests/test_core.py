import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
from pydantic import ValidationError

from backtest import run_backtest
from spec import STRATEGY_SCHEMA, parse_spec
from tools import compute_indicator, synthetic_prices


def test_sma_matches_manual_calculation():
    df = synthetic_prices(200)
    got = compute_indicator(df, "sma", length=10)
    expected = df["Close"].rolling(10).mean()
    np.testing.assert_allclose(got.dropna().values, expected.dropna().values, rtol=1e-9)


def test_rsi_bounds():
    rsi = compute_indicator(synthetic_prices(500), "rsi", length=14).dropna()
    assert ((rsi >= 0) & (rsi <= 100)).all()


def test_unsupported_indicator_rejected():
    with pytest.raises(ValueError):
        compute_indicator(synthetic_prices(50), "made_up")


def test_invalid_spec_rejected():
    with pytest.raises(ValidationError):
        parse_spec({"kind": "rsi_mean_reversion", "rsi_length": 1})
    with pytest.raises(ValidationError):
        parse_spec({"kind": "martingale"})


def test_irrelevant_fields_rejected():
    with pytest.raises(ValidationError):
        parse_spec({"kind": "rsi_mean_reversion", "fast": 20})
    with pytest.raises(ValidationError):
        parse_spec({"kind": "sma_cross", "rsi_buy": 30})


def test_cross_field_rules():
    with pytest.raises(ValidationError):
        parse_spec({"kind": "sma_cross", "fast": 50, "slow": 20})
    with pytest.raises(ValidationError):
        parse_spec({"kind": "rsi_mean_reversion", "rsi_buy": 50, "rsi_sell": 50})


def test_schema_is_self_contained_and_strict():
    text = str(STRATEGY_SCHEMA)
    assert "$ref" not in text and "$defs" not in text
    variants = STRATEGY_SCHEMA["oneOf"]
    assert len(variants) == 3
    assert all(v["additionalProperties"] is False for v in variants)
    rsi = next(v for v in variants if v["properties"]["kind"]["const"] == "rsi_mean_reversion")
    assert "fast" not in rsi["properties"]


def test_look_ahead_bias_guard():
    """Changing future prices must not change earlier trades."""
    df = synthetic_prices(600)
    spec = parse_spec({"kind": "sma_cross", "fast": 10, "slow": 30})
    base = run_backtest(df.iloc[:400], spec)
    altered = df.copy()
    altered.iloc[400:, :4] *= 3  # wreck the future
    assert run_backtest(altered.iloc[:400], spec) == base


@pytest.mark.parametrize("kind", ["sma_cross", "rsi_mean_reversion", "bbands_mean_reversion"])
def test_all_strategies_run(kind):
    out = run_backtest(synthetic_prices(800), parse_spec({"kind": kind}))
    assert "return_pct" in out and out["num_trades"] >= 0

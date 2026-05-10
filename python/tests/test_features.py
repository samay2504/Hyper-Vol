from __future__ import annotations

import numpy as np
import pandas as pd

from vcore.features.volatility import lagged_returns, log_returns, rolling_realized_volatility


def test_lagged_returns_produces_leading_nans() -> None:
    prices = np.array([100.0, 101.0, 102.0, 103.0, 104.0], dtype=np.float64)
    lagged = lagged_returns(prices, lags=(1, 2))
    assert lagged.shape == (5, 2)
    assert np.isnan(lagged[0, 0])
    assert np.isnan(lagged[0, 1])
    assert np.isnan(lagged[1, 1])


def test_realized_volatility_is_causal() -> None:
    returns = np.array([np.nan, 0.01, 0.02, 0.03, 0.04], dtype=np.float64)
    rv = rolling_realized_volatility(returns, window=3, annualization=252.0)
    assert np.isnan(rv[0])
    assert np.isnan(rv[1])
    assert not np.isnan(rv[3])
    assert rv[4] >= rv[3]

from __future__ import annotations

import numpy as np

from vcore.backtest.engine import BacktestConfig, run_volatility_target_backtest


def test_volatility_target_backtest_is_causal() -> None:
    returns = np.array([0.01, -0.02, 0.015, -0.01, 0.005], dtype=np.float64)
    predicted_vol = np.array([0.10, 0.10, 0.20, 0.20, 0.10], dtype=np.float64)
    result = run_volatility_target_backtest(returns, predicted_vol, config=BacktestConfig(target_vol=0.10))
    assert result.weights[0] == 0.0
    assert result.weights[3] < result.weights[2]
    assert result.equity_curve.shape == returns.shape
    assert result.max_drawdown <= 0.0

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["BacktestConfig", "BacktestResult", "run_volatility_target_backtest"]


@dataclass(slots=True, frozen=True)
class BacktestConfig:
    target_vol: float = 0.10
    min_weight: float = 0.0
    max_weight: float = 2.0
    transaction_cost_bps: float = 1.0
    slippage_bps: float = 0.0
    rounding_decimals: int = 4
    kelly_fraction: float = 1.0


@dataclass(slots=True)
class BacktestResult:
    strategy_returns: np.ndarray
    baseline_returns: np.ndarray
    weights: np.ndarray
    equity_curve: np.ndarray
    baseline_equity_curve: np.ndarray
    turnover: float
    max_drawdown: float
    baseline_max_drawdown: float
    annualized_vol: float
    baseline_annualized_vol: float


def _max_drawdown(equity_curve: np.ndarray) -> float:
    running_max = np.maximum.accumulate(equity_curve)
    drawdowns = equity_curve / running_max - 1.0
    return float(np.min(drawdowns))


def _annualized_vol(returns: np.ndarray, *, periods_per_year: float = 252.0) -> float:
    return float(np.std(returns, ddof=1) * np.sqrt(periods_per_year))


def run_volatility_target_backtest(
    returns: np.ndarray,
    predicted_vol: np.ndarray,
    *,
    config: BacktestConfig = BacktestConfig(),
) -> BacktestResult:
    if returns.shape != predicted_vol.shape:
        raise ValueError("returns and predicted_vol must have matching shapes")
    if returns.ndim != 1:
        raise ValueError("returns and predicted_vol must be one-dimensional")
    lagged_prediction = np.roll(predicted_vol.astype(np.float64, copy=False), 1)
    lagged_prediction[0] = np.nan
    valid = np.isfinite(lagged_prediction) & (lagged_prediction > 0.0)
    raw_weight = np.where(valid, config.target_vol / lagged_prediction, 0.0)
    raw_weight *= config.kelly_fraction
    bounded = np.clip(raw_weight, config.min_weight, config.max_weight)
    weights = np.round(bounded, decimals=config.rounding_decimals)
    previous_weight = np.roll(weights, 1)
    previous_weight[0] = 0.0
    turnover = np.abs(weights - previous_weight)
    trading_cost = turnover * (config.transaction_cost_bps + config.slippage_bps) / 10_000.0
    strategy_returns = weights * returns - trading_cost
    baseline_returns = returns.copy()
    equity_curve = np.cumprod(1.0 + strategy_returns)
    baseline_equity_curve = np.cumprod(1.0 + baseline_returns)
    return BacktestResult(
        strategy_returns=strategy_returns,
        baseline_returns=baseline_returns,
        weights=weights,
        equity_curve=equity_curve,
        baseline_equity_curve=baseline_equity_curve,
        turnover=float(np.mean(turnover)),
        max_drawdown=_max_drawdown(equity_curve),
        baseline_max_drawdown=_max_drawdown(baseline_equity_curve),
        annualized_vol=_annualized_vol(strategy_returns),
        baseline_annualized_vol=_annualized_vol(baseline_returns),
    )

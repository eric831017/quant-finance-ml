"""Minimal, asset-neutral performance ruler for Phase 2.

Just enough to compare two return streams (e.g. fixed vs confidence-sized bets):
equity curve, annualized Sharpe, max drawdown. The full performance-evaluation
toolkit (Deflated Sharpe, PBO, CPCV) is deliberately left to topic 05.

Asset-neutral: input is a pandas Series of per-period simple returns. No
crypto-specific assumptions except the default annualization factor, which the
caller can override.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# 1h bars, 24/7 market => 24 * 365 bars per year.
PERIODS_PER_YEAR = 24 * 365  # 8760


def equity_curve(returns: pd.Series) -> pd.Series:
    """Cumulative equity from per-period simple returns, starting at 1.0.

    NaN returns are treated as 0 (a flat period).
    """
    return (1.0 + returns.fillna(0.0)).cumprod()


def sharpe(returns: pd.Series, periods_per_year: int = PERIODS_PER_YEAR) -> float:
    """Annualized Sharpe ratio (risk-free = 0). NaN if undefined."""
    r = returns.dropna()
    if len(r) < 2 or r.std(ddof=1) == 0:
        return float("nan")
    return float(r.mean() / r.std(ddof=1) * np.sqrt(periods_per_year))


def max_drawdown(equity: pd.Series) -> float:
    """Most negative peak-to-trough drawdown of an equity curve (e.g. -0.35)."""
    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    return float(drawdown.min())


def summary(returns: pd.Series, periods_per_year: int = PERIODS_PER_YEAR) -> dict:
    """One-shot dict of the headline numbers, for printing under a chart."""
    if returns.dropna().empty:
        return {
            "total_return": float("nan"),
            "sharpe": float("nan"),
            "max_drawdown": float("nan"),
            "n_periods": 0,
        }
    eq = equity_curve(returns)
    return {
        "total_return": float(eq.iloc[-1] - 1.0),
        "sharpe": sharpe(returns, periods_per_year),
        "max_drawdown": max_drawdown(eq),
        "n_periods": int(returns.notna().sum()),
    }

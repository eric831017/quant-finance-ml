"""Minimal, asset-neutral performance ruler for Phase 2.

Just enough to compare two return streams (e.g. fixed vs confidence-sized bets):
equity curve, annualized Sharpe, max drawdown, plus four risk-adjusted ratios
and a turnover/payoff diagnostic. The full performance-evaluation toolkit
(Deflated Sharpe, PBO, CPCV) lives in the topic-05 notebook itself per the
"topic algorithms stay in the notebook" rule.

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


def sortino(returns: pd.Series, periods_per_year: int = PERIODS_PER_YEAR,
            mar: float = 0.0) -> float:
    """Annualized Sortino ratio: excess mean / target downside deviation.

    Downside deviation = RMS of clamped excess returns `min(r - MAR_per, 0)`
    across ALL periods (Sortino & Price 1994). Above-MAR periods contribute 0
    to the denominator; below-MAR periods contribute their squared shortfall.
    """
    r = returns.dropna()
    if len(r) < 2:
        return float("nan")
    mar_per = mar / periods_per_year
    excess = r - mar_per
    target_downside = np.minimum(excess.values, 0.0)
    dd = float(np.sqrt((target_downside ** 2).mean()))
    if dd == 0:
        return float("nan")
    return float(excess.mean() / dd * np.sqrt(periods_per_year))


def calmar(returns: pd.Series, periods_per_year: int = PERIODS_PER_YEAR) -> float:
    """Annualized return divided by |max drawdown|. NaN if no drawdown."""
    r = returns.dropna()
    if len(r) < 2:
        return float("nan")
    eq = equity_curve(r)
    years = len(r) / periods_per_year
    if years <= 0 or eq.iloc[-1] <= 0:
        return float("nan")
    cagr = eq.iloc[-1] ** (1.0 / years) - 1.0
    mdd = abs(max_drawdown(eq))
    if mdd == 0:
        return float("nan")
    return float(cagr / mdd)


def mar_ratio(returns: pd.Series, periods_per_year: int = PERIODS_PER_YEAR,
              mar: float = 0.0) -> float:
    """(CAGR - MAR) / |max drawdown|. Like calmar but allows a non-zero hurdle."""
    r = returns.dropna()
    if len(r) < 2:
        return float("nan")
    eq = equity_curve(r)
    years = len(r) / periods_per_year
    if years <= 0 or eq.iloc[-1] <= 0:
        return float("nan")
    cagr = eq.iloc[-1] ** (1.0 / years) - 1.0
    mdd = abs(max_drawdown(eq))
    if mdd == 0:
        return float("nan")
    return float((cagr - mar) / mdd)


def ulcer_index(equity: pd.Series) -> float:
    """RMS of percent drawdowns. Penalises persistent drawdown, not just the deepest.

    Pass an equity curve (output of `equity_curve()`), not raw returns.
    """
    if len(equity) < 2:
        return float("nan")
    running_max = equity.cummax()
    drawdown_pct = (equity / running_max - 1.0) * 100.0  # percent, <= 0
    return float(np.sqrt((drawdown_pct ** 2).mean()))


def profit_factor(returns: pd.Series) -> float:
    """Gross wins / gross losses. NaN if no losing periods (denominator 0)."""
    r = returns.dropna()
    if len(r) < 1:
        return float("nan")
    gains = float(r[r > 0].sum())
    losses = float(-r[r < 0].sum())  # positive number
    if losses == 0:
        return float("nan")
    return gains / losses


def summary(returns: pd.Series, periods_per_year: int = PERIODS_PER_YEAR) -> dict:
    """One-shot dict of the headline numbers, for printing under a chart.

    Includes the five new metrics added in Phase 2.
    """
    r = returns.dropna() if isinstance(returns, pd.Series) else pd.Series(returns).dropna()
    if r.empty:
        return {
            "total_return":  float("nan"),
            "sharpe":        float("nan"),
            "sortino":       float("nan"),
            "calmar":        float("nan"),
            "mar_ratio":     float("nan"),
            "ulcer_index":   float("nan"),
            "profit_factor": float("nan"),
            "max_drawdown":  float("nan"),
            "n_periods":     0,
        }
    eq = equity_curve(r)
    return {
        "total_return":  float(eq.iloc[-1] - 1.0),
        "sharpe":        sharpe(r, periods_per_year),
        "sortino":       sortino(r, periods_per_year),
        "calmar":        calmar(r, periods_per_year),
        "mar_ratio":     mar_ratio(r, periods_per_year),
        "ulcer_index":   ulcer_index(eq),
        "profit_factor": profit_factor(r),
        "max_drawdown":  max_drawdown(eq),
        "n_periods":     int(r.shape[0]),
    }

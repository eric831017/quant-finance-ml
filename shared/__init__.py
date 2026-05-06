"""Shared utilities for the quant-finance-ml learning framework.

This package intentionally stays thin. It provides scaffolding only:
- experiment logger (log_change)
- price/volume data loader (ccxt -> Binance, parquet cache)
- alternative data loaders (funding rate, open interest, fear & greed)

The actual ML methods (Triple-Barrier, Purged K-Fold, Meta-Labeling) are
NOT in this package on purpose. Implement them yourself in the notebooks.
"""

from shared.experiment_log import log_change
from shared.data_loader import load_ohlcv
from shared.alt_data import load_funding_rate, load_open_interest, load_fear_greed

__all__ = [
    "log_change",
    "load_ohlcv",
    "load_funding_rate",
    "load_open_interest",
    "load_fear_greed",
]

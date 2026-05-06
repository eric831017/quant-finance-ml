"""Alternative data loaders.

Three sources, three small functions. All return pandas DataFrames with a UTC
DatetimeIndex named "timestamp" and a small set of explicit columns. Each
function caches to ./data as parquet so repeat calls are free.

Sources:
- Funding Rate (Binance USDT-M Futures, via ccxt)
- Open Interest (Binance USDT-M Futures, via ccxt)
- Fear & Greed Index (alternative.me public API)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _cache_path(name: str, symbol: Optional[str] = None) -> Path:
    if symbol:
        safe = symbol.replace("/", "-").replace(":", "_")
        return DATA_DIR / f"{name}_{safe}.parquet"
    return DATA_DIR / f"{name}.parquet"


# --------------------------------------------------------------------------- #
# Funding Rate
# --------------------------------------------------------------------------- #

def load_funding_rate(
    symbol: str = "BTC/USDT:USDT",
    since: Optional[str] = None,
    until: Optional[str] = None,
    *,
    refresh: bool = False,
) -> pd.DataFrame:
    """Historical funding rate from Binance USDT-M Futures.

    Returns columns: funding_rate. Index: UTC DatetimeIndex.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache = _cache_path("funding_rate", symbol)

    if cache.exists() and not refresh:
        df = pd.read_parquet(cache)
    else:
        df = _download_funding_rate(symbol=symbol, since=since, until=until)
        df.to_parquet(cache)

    return _slice(df, since, until)


def _download_funding_rate(symbol: str, since: Optional[str], until: Optional[str]) -> pd.DataFrame:
    import ccxt

    ex = ccxt.binance({"enableRateLimit": True, "options": {"defaultType": "future"}})
    since_ms = ex.parse8601(f"{since}T00:00:00Z") if since else None
    until_ms = ex.parse8601(f"{until}T00:00:00Z") if until else ex.milliseconds()

    rows: list[dict] = []
    cursor = since_ms
    while True:
        batch = ex.fetch_funding_rate_history(symbol, since=cursor, limit=1000)
        if not batch:
            break
        rows.extend(batch)
        last_ts = batch[-1]["timestamp"]
        if last_ts is None or last_ts >= until_ms:
            break
        if cursor is not None and last_ts <= cursor:
            break
        cursor = last_ts + 1
        if len(batch) < 1000:
            break

    if not rows:
        return pd.DataFrame(columns=["funding_rate"]).rename_axis("timestamp")

    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime([r["timestamp"] for r in rows], unit="ms", utc=True),
            "funding_rate": [r.get("fundingRate") for r in rows],
        }
    )
    return df.drop_duplicates(subset="timestamp").sort_values("timestamp").set_index("timestamp")


# --------------------------------------------------------------------------- #
# Open Interest
# --------------------------------------------------------------------------- #

def load_open_interest(
    symbol: str = "BTC/USDT:USDT",
    timeframe: str = "1h",
    since: Optional[str] = None,
    until: Optional[str] = None,
    *,
    refresh: bool = False,
) -> pd.DataFrame:
    """Historical open interest from Binance USDT-M Futures.

    Returns columns: open_interest. Index: UTC DatetimeIndex.

    Note: Binance only retains recent OI history (typically ~30 days at finer
    timeframes). For longer windows you will need to collect snapshots over
    time — that is out of scope for this loader.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache = _cache_path(f"open_interest_{timeframe}", symbol)

    if cache.exists() and not refresh:
        df = pd.read_parquet(cache)
    else:
        df = _download_open_interest(symbol=symbol, timeframe=timeframe, since=since, until=until)
        df.to_parquet(cache)

    return _slice(df, since, until)


def _download_open_interest(
    symbol: str, timeframe: str, since: Optional[str], until: Optional[str]
) -> pd.DataFrame:
    import ccxt

    ex = ccxt.binance({"enableRateLimit": True, "options": {"defaultType": "future"}})
    since_ms = ex.parse8601(f"{since}T00:00:00Z") if since else None
    until_ms = ex.parse8601(f"{until}T00:00:00Z") if until else ex.milliseconds()

    rows = ex.fetch_open_interest_history(symbol, timeframe=timeframe, since=since_ms, limit=500)
    if not rows:
        return pd.DataFrame(columns=["open_interest"]).rename_axis("timestamp")

    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime([r["timestamp"] for r in rows], unit="ms", utc=True),
            "open_interest": [r.get("openInterestAmount") or r.get("openInterestValue") for r in rows],
        }
    )
    df = df.drop_duplicates(subset="timestamp").sort_values("timestamp").set_index("timestamp")
    if until_ms is not None:
        df = df.loc[df.index < pd.Timestamp(until_ms, unit="ms", tz="UTC")]
    return df


# --------------------------------------------------------------------------- #
# Fear & Greed Index (alternative.me)
# --------------------------------------------------------------------------- #

def load_fear_greed(
    limit: int = 0,
    since: Optional[str] = None,
    until: Optional[str] = None,
    *,
    refresh: bool = False,
) -> pd.DataFrame:
    """Crypto Fear & Greed Index from alternative.me.

    Daily granularity. Returns columns: value (0-100), classification.

    Parameters
    ----------
    limit : int
        Number of most recent days. 0 = all history (default).
    """
    import requests

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache = _cache_path("fear_greed")

    if cache.exists() and not refresh:
        df = pd.read_parquet(cache)
    else:
        resp = requests.get(
            "https://api.alternative.me/fng/",
            params={"limit": limit, "format": "json"},
            timeout=30,
        )
        resp.raise_for_status()
        payload = resp.json().get("data", [])
        if not payload:
            df = pd.DataFrame(columns=["value", "classification"]).rename_axis("timestamp")
        else:
            df = pd.DataFrame(
                {
                    "timestamp": pd.to_datetime([int(r["timestamp"]) for r in payload], unit="s", utc=True),
                    "value": [int(r["value"]) for r in payload],
                    "classification": [r["value_classification"] for r in payload],
                }
            )
            df = df.sort_values("timestamp").set_index("timestamp")
        df.to_parquet(cache)

    return _slice(df, since, until)


# --------------------------------------------------------------------------- #
# Shared slice helper
# --------------------------------------------------------------------------- #

def _slice(df: pd.DataFrame, since: Optional[str], until: Optional[str]) -> pd.DataFrame:
    if df.empty:
        return df
    out = df
    if since is not None:
        out = out.loc[out.index >= pd.Timestamp(since, tz="UTC")]
    if until is not None:
        out = out.loc[out.index < pd.Timestamp(until, tz="UTC")]
    return out

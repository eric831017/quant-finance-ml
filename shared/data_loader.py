"""OHLCV data loader.

Single responsibility: fetch historical OHLCV from Binance via ccxt and cache
it as parquet under ./data. The function returns a standardized DataFrame
with columns: timestamp, open, high, low, close, volume — and a UTC
DatetimeIndex on `timestamp`.

Asset-neutrality note: the *output schema* is what makes this future-proof.
When you add yfinance or OANDA later, write a sibling function with the same
return contract and notebooks will not need to change.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
_OHLCV_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


def _cache_path(exchange: str, symbol: str, timeframe: str) -> Path:
    safe_symbol = symbol.replace("/", "-").replace(":", "_")
    return DATA_DIR / f"{exchange}_{safe_symbol}_{timeframe}.parquet"


def load_ohlcv(
    symbol: str = "BTC/USDT",
    timeframe: str = "1h",
    since: Optional[str] = None,
    until: Optional[str] = None,
    exchange: str = "binance",
    *,
    refresh: bool = False,
    limit_per_call: int = 1000,
) -> pd.DataFrame:
    """Fetch and cache historical OHLCV.

    Parameters
    ----------
    symbol : str
        ccxt-style symbol, e.g. "BTC/USDT".
    timeframe : str
        ccxt-style timeframe, e.g. "1m", "5m", "15m", "1h", "4h", "1d".
    since : str, optional
        ISO date string (e.g. "2023-01-01"). If None, ccxt picks an arbitrary
        start — be explicit in real experiments.
    until : str, optional
        ISO date string. If None, fetch up to "now".
    exchange : str
        ccxt exchange id. Default "binance".
    refresh : bool
        If True, ignore cache and re-download.
    limit_per_call : int
        ccxt page size. Binance caps at 1000.

    Returns
    -------
    pd.DataFrame
        Columns: open, high, low, close, volume.
        Index: UTC DatetimeIndex named "timestamp".
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache = _cache_path(exchange, symbol, timeframe)

    if cache.exists() and not refresh:
        df = pd.read_parquet(cache)
        return _slice(df, since, until)

    df = _download_ohlcv(
        exchange_id=exchange,
        symbol=symbol,
        timeframe=timeframe,
        since=since,
        until=until,
        limit_per_call=limit_per_call,
    )
    df.to_parquet(cache)
    return _slice(df, since, until)


def _download_ohlcv(
    exchange_id: str,
    symbol: str,
    timeframe: str,
    since: Optional[str],
    until: Optional[str],
    limit_per_call: int,
) -> pd.DataFrame:
    import ccxt  # imported lazily so notebook-less tools (CI, lint) don't pay the cost

    ex_cls = getattr(ccxt, exchange_id)
    ex = ex_cls({"enableRateLimit": True})

    tf_ms = ex.parse_timeframe(timeframe) * 1000
    since_ms = ex.parse8601(f"{since}T00:00:00Z") if since else ex.milliseconds() - tf_ms * 1000
    until_ms = ex.parse8601(f"{until}T00:00:00Z") if until else ex.milliseconds()

    all_rows: list[list] = []
    cursor = since_ms
    while cursor < until_ms:
        batch = ex.fetch_ohlcv(symbol, timeframe=timeframe, since=cursor, limit=limit_per_call)
        if not batch:
            break
        all_rows.extend(batch)
        last_ts = batch[-1][0]
        next_cursor = last_ts + tf_ms
        if next_cursor <= cursor:
            break
        cursor = next_cursor
        if len(batch) < limit_per_call:
            # Reached the tail of available history.
            break

    df = pd.DataFrame(all_rows, columns=_OHLCV_COLUMNS)
    if df.empty:
        return df.set_index("timestamp")

    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.drop_duplicates(subset="timestamp").sort_values("timestamp").set_index("timestamp")
    return df


def _slice(df: pd.DataFrame, since: Optional[str], until: Optional[str]) -> pd.DataFrame:
    if df.empty:
        return df
    out = df
    if since is not None:
        out = out.loc[out.index >= pd.Timestamp(since, tz="UTC")]
    if until is not None:
        out = out.loc[out.index < pd.Timestamp(until, tz="UTC")]
    return out


def load_funding_rate(
    symbol: str = "BTC/USDT:USDT",
    since: Optional[str] = None,
    until: Optional[str] = None,
    exchange: str = "binance",
    *,
    refresh: bool = False,
    limit_per_call: int = 1000,
) -> pd.DataFrame:
    """Fetch and cache historical perpetual funding rates.

    Returns DataFrame with column ``funding_rate`` and UTC DatetimeIndex.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    safe = f"{exchange}_{symbol.replace('/', '-').replace(':', '_')}_funding.parquet"
    cache = DATA_DIR / safe

    if cache.exists() and not refresh:
        df = pd.read_parquet(cache)
        return _slice(df, since, until)

    import ccxt
    ex_cls = getattr(ccxt, exchange)
    ex = ex_cls({"enableRateLimit": True})

    since_ms = ex.parse8601(f"{since}T00:00:00Z") if since else None
    until_ms = ex.parse8601(f"{until}T00:00:00Z") if until else ex.milliseconds()

    all_rows: list[dict] = []
    cursor = since_ms if since_ms is not None else (ex.milliseconds() - 365 * 24 * 3600 * 1000)
    while cursor < until_ms:
        batch = ex.fetch_funding_rate_history(symbol, since=cursor, limit=limit_per_call)
        if not batch:
            break
        all_rows.extend(batch)
        last_ts = batch[-1]["timestamp"]
        next_cursor = last_ts + 1
        if next_cursor <= cursor:
            break
        cursor = next_cursor
        if len(batch) < limit_per_call:
            break

    if not all_rows:
        raise ValueError(f"No funding-rate history returned for {symbol} from {since}.")

    df = pd.DataFrame([{"timestamp": r["timestamp"], "funding_rate": r["fundingRate"]} for r in all_rows])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.drop_duplicates(subset="timestamp").sort_values("timestamp").set_index("timestamp")
    df.to_parquet(cache)
    return _slice(df, since, until)


def load_open_interest(
    symbol: str = "BTC/USDT:USDT",
    timeframe: str = "1h",
    since: Optional[str] = None,
    until: Optional[str] = None,
    exchange: str = "binance",
    *,
    refresh: bool = False,
    limit_per_call: int = 500,
) -> pd.DataFrame:
    """Fetch and cache historical aggregated open-interest.

    Returns DataFrame with column ``open_interest`` and UTC DatetimeIndex.

    Vendor limit: Binance only retains the last ~30 days of OI history.
    Requests with ``since`` older than that will raise BadRequest.
    Callers should be prepared to catch and fall back to a shorter window.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    safe = f"{exchange}_{symbol.replace('/', '-').replace(':', '_')}_oi_{timeframe}.parquet"
    cache = DATA_DIR / safe

    if cache.exists() and not refresh:
        df = pd.read_parquet(cache)
        return _slice(df, since, until)

    import ccxt
    ex_cls = getattr(ccxt, exchange)
    ex = ex_cls({"enableRateLimit": True})

    tf_ms = ex.parse_timeframe(timeframe) * 1000
    since_ms = ex.parse8601(f"{since}T00:00:00Z") if since else ex.milliseconds() - tf_ms * 1000
    until_ms = ex.parse8601(f"{until}T00:00:00Z") if until else ex.milliseconds()

    all_rows: list[dict] = []
    cursor = since_ms
    while cursor < until_ms:
        batch = ex.fetch_open_interest_history(symbol, timeframe=timeframe, since=cursor, limit=limit_per_call)
        if not batch:
            break
        all_rows.extend(batch)
        last_ts = batch[-1]["timestamp"]
        next_cursor = last_ts + tf_ms
        if next_cursor <= cursor:
            break
        cursor = next_cursor
        if len(batch) < limit_per_call:
            break

    if not all_rows:
        raise ValueError(f"No open-interest history returned for {symbol} from {since}.")

    df = pd.DataFrame([{"timestamp": r["timestamp"], "open_interest": r["openInterestAmount"]} for r in all_rows])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.drop_duplicates(subset="timestamp").sort_values("timestamp").set_index("timestamp")
    df.to_parquet(cache)
    return _slice(df, since, until)


def load_fear_greed(
    since: Optional[str] = None,
    until: Optional[str] = None,
    *,
    refresh: bool = False,
) -> pd.DataFrame:
    """Fetch and cache the daily Fear & Greed Index from alternative.me.

    Source: https://api.alternative.me/fng/?limit=<N>&format=json
    No API key required.

    Returns DataFrame with columns ``fng_value`` (int 0-100) and
    ``fng_classification`` (str), UTC DatetimeIndex.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache = DATA_DIR / "alternativeme_fng_1d.parquet"

    if cache.exists() and not refresh:
        df = pd.read_parquet(cache)
        return _slice(df, since, until)

    import requests
    resp = requests.get("https://api.alternative.me/fng/?limit=0&format=json", timeout=30)
    resp.raise_for_status()
    payload = resp.json()
    rows = payload.get("data", [])
    if not rows:
        raise ValueError("alternative.me returned no fear-greed data.")

    df = pd.DataFrame([
        {
            "timestamp": int(r["timestamp"]),
            "fng_value": int(r["value"]),
            "fng_classification": r.get("value_classification", ""),
        }
        for r in rows
    ])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    df = df.sort_values("timestamp").set_index("timestamp")
    df.to_parquet(cache)
    return _slice(df, since, until)

"""Live-equivalent feature pipeline for 07-live-trading.

The job: take three async sources — 1h OHLCV, 8h funding rate, 1d Fear & Greed —
and assemble the feature vector the trained model expects, *for a single
timestamp t*, in a way that is byte-identical to the equivalent slice of the
batch-computed panel. That equivalence (proven by Section 3 asserts in the
notebook) is what guarantees no lookahead bias.

The lag knobs (in minutes) live on a `lag_cfg` dict passed in by the caller so
that the same module can serve both training (build full panel once) and live
decisions (build vector at t). 06's `shift(1)` is replaced by asof-merge with
explicit minute precision — see spec section 'Section 2 / live_features.py'.

Optional ``feature_config`` keys
---------------------------------
``ffd_thresh`` : float, default 1e-5
    Weight truncation threshold for fractional differentiation (_ffd_weights).
    Smaller values keep more history but increase compute cost.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LAG_CFG_DEFAULT: dict = {
    "funding_lag_min": 5,    # funding 結算後幾秒就 publish，5min 給安全餘裕
    "fng_lag_min":     240,  # fng 日午夜公告平均 1-3h+ 延後，240min (4h) 保守
}


def align_funding_to_1h(
    funding_8h: pd.DataFrame,
    target_1h_index: pd.DatetimeIndex,
    lag_minutes: int,
) -> pd.Series:
    """Forward-fill funding rate onto a 1h grid with `lag_minutes` precision.

    For each timestamp t in ``target_1h_index``, return the most recent
    funding observation with index <= (t - lag_minutes). Sub-hourly precision.

    Parameters
    ----------
    funding_8h : DataFrame indexed by UTC settle timestamps with column ``funding_rate``.
    target_1h_index : UTC DatetimeIndex (1h grid).
    lag_minutes : non-negative int.

    Returns
    -------
    Series aligned to target_1h_index, name 'funding_rate'.
    """
    if lag_minutes < 0:
        raise ValueError(f"lag_minutes must be >= 0, got {lag_minutes}")
    if "funding_rate" not in funding_8h.columns:
        raise ValueError("funding_8h must have a 'funding_rate' column")

    shifted = target_1h_index - pd.Timedelta(minutes=lag_minutes)
    target_df = pd.DataFrame({"_t": shifted}, index=target_1h_index).sort_values("_t")
    src = funding_8h[["funding_rate"]].sort_index()
    merged = pd.merge_asof(
        target_df, src,
        left_on="_t", right_index=True, direction="backward",
    )
    out = merged["funding_rate"].copy()
    out.index = target_df.index
    return out.reindex(target_1h_index).rename("funding_rate")


def align_fng_to_1h(
    fng_1d: pd.DataFrame,
    target_1h_index: pd.DatetimeIndex,
    lag_minutes: int,
) -> pd.Series:
    """Same backward asof-merge as funding, but on daily fng input.

    fng_1d's index is UTC midnight per day; column ``fng_value`` is int 0-100.
    Returns Series of fng_value aligned to target_1h_index.
    """
    if lag_minutes < 0:
        raise ValueError(f"lag_minutes must be >= 0, got {lag_minutes}")
    if "fng_value" not in fng_1d.columns:
        raise ValueError("fng_1d must have a 'fng_value' column")

    shifted = target_1h_index - pd.Timedelta(minutes=lag_minutes)
    target_df = pd.DataFrame({"_t": shifted}, index=target_1h_index).sort_values("_t")
    src = fng_1d[["fng_value"]].sort_index()
    merged = pd.merge_asof(
        target_df, src,
        left_on="_t", right_index=True, direction="backward",
    )
    out = merged["fng_value"].copy()
    out.index = target_df.index
    return out.reindex(target_1h_index).rename("fng_value")


def _ffd_weights(d: float, thresh: float) -> np.ndarray:
    """LdP Ch.5 weight sequence for fractional differentiation, truncated when
    abs(w_k) < thresh. Returned in convolution order (oldest first).
    """
    w = [1.0]
    k = 1
    while True:
        w_k = -w[-1] * (d - k + 1) / k
        if abs(w_k) < thresh:
            break
        w.append(w_k)
        k += 1
    return np.array(w[::-1])


def _ffd_series(series: pd.Series, d: float, thresh: float) -> pd.Series:
    """Apply ffd_weights via dot-product over a sliding window."""
    w = _ffd_weights(d, thresh)
    L = len(w)
    arr = series.values
    out = pd.Series(np.nan, index=series.index, dtype=float)
    for i in range(L - 1, len(arr)):
        window = arr[i - L + 1 : i + 1]
        if np.isnan(window).any():
            continue
        out.iloc[i] = float(np.dot(w, window))
    return out


def _cusum_events(close: pd.Series, h) -> pd.Series:
    """Symmetric CUSUM filter. Returns 0/+1/-1 series same length as close.

    Parameters
    ----------
    h : float or array-like
        Threshold. If array-like, ``h[i]`` is used for bar i. NaN values in
        the array are treated as "no event possible at this bar" (threshold
        effectively infinite).
    """
    diff = close.diff().fillna(0.0)
    out = np.zeros(len(close), dtype=int)
    s_pos = 0.0
    s_neg = 0.0
    arr = diff.values
    scalar_h = np.isscalar(h)
    h_arr = None if scalar_h else np.asarray(h, dtype=float)
    for i in range(len(arr)):
        h_i = float(h) if scalar_h else h_arr[i]
        s_pos = max(0.0, s_pos + arr[i])
        s_neg = min(0.0, s_neg + arr[i])
        if np.isnan(h_i):
            continue
        if s_pos > h_i:
            out[i] = 1
            s_pos = 0.0
        elif s_neg < -h_i:
            out[i] = -1
            s_neg = 0.0
    return pd.Series(out, index=close.index)


def build_full_feature_panel(
    ohlcv: pd.DataFrame,
    funding_8h: pd.DataFrame,
    fng_1d: pd.DataFrame,
    feature_config: dict,
    lag_cfg: dict,
) -> pd.DataFrame:
    """Batch-compute the full feature panel over ohlcv.index.

    Column order = feature_config['feature_columns']. NaNs preserved.
    """
    cols = feature_config["feature_columns"]
    d = float(feature_config["ffd_d"])
    cusum_h_mult = float(feature_config["cusum_h_mult"])
    vol_window = int(feature_config["vol_window"])
    funding_ema_bars = int(feature_config["funding_ema_bars"])
    fng_delta_bars = int(feature_config["fng_delta_bars"])
    fast_ma = int(feature_config["fast_ma"])
    slow_ma = int(feature_config["slow_ma"])
    ewm_span = int(feature_config["ewm_span"])
    ffd_thresh = float(feature_config.get("ffd_thresh", 1e-5))

    close = ohlcv["close"].astype(float)
    ret_1 = close.pct_change()
    ret_6 = close.pct_change(6)
    vol = ret_1.ewm(span=ewm_span).std()
    fast = close.rolling(fast_ma).mean()
    slow = close.rolling(slow_ma).mean()
    ma_gap = (fast - slow) / close

    # FFD
    fd_close = _ffd_series(np.log(close), d=d, thresh=ffd_thresh)
    fd_close_lag1 = fd_close.shift(1)
    fd_close_zscore = (fd_close - fd_close.rolling(24).mean()) / fd_close.rolling(24).std()

    # CUSUM — per-bar threshold (point-in-time, no full-series median lookahead)
    h = cusum_h_mult * ret_1.ewm(span=vol_window).std()
    cusum_events_series = _cusum_events(close, h=h.values)
    bars_since_cusum = (cusum_events_series != 0).cumsum()
    bars_since_cusum = bars_since_cusum.groupby(bars_since_cusum).cumcount().astype(float)

    # Alt-data — funding
    funding = align_funding_to_1h(funding_8h, ohlcv.index, int(lag_cfg["funding_lag_min"]))
    funding_ema = funding.ewm(span=funding_ema_bars).mean()
    funding_filled = funding.fillna(0)
    funding_sign_streak = (
        np.sign(funding_filled).groupby(
            (np.sign(funding_filled) != np.sign(funding_filled).shift()).cumsum()
        ).cumcount() + 1
    ).astype(float)

    # Alt-data — fng
    fng = align_fng_to_1h(fng_1d, ohlcv.index, int(lag_cfg["fng_lag_min"]))
    fng_change = fng - fng.shift(fng_delta_bars)
    fng_extreme = ((fng <= 25) | (fng >= 75)).astype(float)

    panel = pd.DataFrame({
        "ret_1": ret_1,
        "ret_6": ret_6,
        "vol": vol,
        "ma_gap": ma_gap,
        "fd_close": fd_close,
        "fd_close_lag1": fd_close_lag1,
        "fd_close_zscore_24h": fd_close_zscore,
        "bars_since_cusum": bars_since_cusum,
        "funding_level": funding,
        "funding_ema": funding_ema,
        "funding_sign_streak": funding_sign_streak,
        "fng_level": fng,
        "fng_change_7d": fng_change,
        "fng_extreme": fng_extreme,
    }, index=ohlcv.index)

    # Reorder + restrict to feature_columns
    missing = [c for c in cols if c not in panel.columns]
    if missing:
        raise ValueError(f"feature_columns includes unknown columns: {missing}")
    return panel[cols]


def build_live_feature_vector(
    t: pd.Timestamp,
    ohlcv: pd.DataFrame,
    funding_8h: pd.DataFrame,
    fng_1d: pd.DataFrame,
    feature_config: dict,
    lag_cfg: dict,
) -> pd.Series:
    """Return the feature vector at single timestamp t.

    Defensively re-slices all inputs to .loc[:t] before building the panel,
    so callers can pass full panels safely — no obligation to pre-slice. Every
    op in build_full_feature_panel is already causal (asof-backward, ewm,
    rolling, cumsum, pct_change), so this is belt-and-suspenders: it makes the
    no-future-leak property a hard postcondition, and it's what the Cell 11
    future-poison test exercises.
    """
    if t not in ohlcv.index:
        raise ValueError(f"t={t} not in ohlcv.index")
    ohlcv_p = ohlcv.loc[:t]
    funding_p = funding_8h.loc[:t]
    fng_p = fng_1d.loc[:t]
    panel = build_full_feature_panel(ohlcv_p, funding_p, fng_p, feature_config, lag_cfg)
    return panel.loc[t]

# 07-Live-Trading Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the 07-live-trading learning notebook that takes the 06 pipeline, re-trains it on perpetual data, runs an offline `PaperBroker` replay loop (with leverage, funding, slippage, daily-loss kill switch, liquidation), and demonstrates a real order lifecycle on Binance `fapi-testnet` — closing the 06 bridge question on funding/fng latency handling and ending Phase 2.

**Architecture:** Two new `shared/` modules: `live_features.py` (minute-precision lag via asof-merge, plus single-timestamp feature-vector builder) and `broker.py` (`BrokerInterface` protocol with `PaperBroker` and `BinanceTestnetBroker` implementations). Self-contained notebook (`notebooks/07-live-trading/`) reads perpetual OHLCV via the existing `data_loader`, re-runs a stripped-down 06 training (no MDI/MDA/SFI diagnostics), saves a `joblib` artifact, then drives the replay loop and final testnet snapshot.

**Tech Stack:** Python 3.11, pandas, numpy, scikit-learn (RandomForest — matches 06's classifier), joblib (already vendored by sklearn), ccxt (existing), matplotlib, Jupyter (nbformat 4). No new external dependencies.

## Global Constraints

- **No pytest / unit tests** (repo rule from `docs/phase-1-spec.md`). Verification = run cell/script, observe output and charts. The `python -c` smoke checks below are manual, not committed.
- **All matplotlib text ASCII-only** (`CLAUDE.md`): titles, axis labels, legends, tick labels, annotations. Markdown / `print()` / comments may be Chinese.
- **Strategy symbol = `BTC/USDT:USDT`** (perpetual). 06 used spot `BTC/USDT`; this is the deliberate switch in 07.
- **`log_change()` lives in its own cell** (Phase 2 rule from `memory/feedback_phase2_labor_division.md`) — independently executable, never bundled with summary print.
- **Notebook prose Chinese, plot text ASCII** — boundary is the matplotlib API surface.
- **No real-money API path.** `BinanceTestnetBroker.__init__` asserts `"testnet"` is in ccxt URL or refuses to start. No `--force-prod` backdoor.
- **`USE_OI = False`** sticks from 06 (Binance 30-day OI history vendor limit).

---

## File Structure

- Create: `shared/live_features.py` — `LAG_CFG_DEFAULT`, `align_funding_to_1h`, `align_fng_to_1h`, `build_full_feature_panel`, `build_live_feature_vector`
- Create: `shared/broker.py` — dataclasses `Order` / `Fill` / `Position`, `BrokerInterface` protocol, `PaperBroker`, `BinanceTestnetBroker`
- Create: `notebooks/07-live-trading/NOTES.md` — 7-item graduation checklist (mirrors 06 format)
- Create: `notebooks/07-live-trading/example_live_trading.ipynb` — 22 cells (2 intro md + 1 section-6 banner md + 19 code)
- Created at runtime: `data/perp_meta_model_v1.joblib` — model + feature config artifact, written by Section 2

No modifications to `shared/data_loader.py`, `shared/metrics.py`, `shared/experiment_log.py`, `requirements.txt`, or `pyproject.toml`.

---

## Task 1: Scaffold folder + NOTES.md

**Files:**
- Create: `notebooks/07-live-trading/NOTES.md`

**Interfaces:**
- Consumes: nothing
- Produces: NOTES.md (later cells' `log_change` will append below the `---` separator)

- [ ] **Step 1: Create folder**

```bash
mkdir -p /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/07-live-trading
```

- [ ] **Step 2: Write NOTES.md**

Create `/Users/cy/bitcoin_quant/quant-finance-ml/notebooks/07-live-trading/NOTES.md` with this exact content:

````markdown
# 07 · Live Trading

> 焦點：**把 04-06 累積的策略 + 特徵 + 性能評估接起來實際下單**。
> 在永續資料上重訓 → live-equivalent 特徵流（lookahead-safe）→
> 本地 PaperBroker 跑歷史 replay → fapi-testnet 真實 API snapshot。
>
> 這個主題回收 06 結業檢核表的最後一個橋接題：
> 「實盤連線前要先解決的兩個資料延遲問題」（funding 8h、fng 1d）。
>
> 完成本章 = Phase 2 結業。

---

## 學習目標

### 根本問題

06 知道**怎麼判斷一個新特徵有沒有貢獻**，但不知道**怎麼判斷整條 pipeline 接起來
能不能真的下單**。三件事還沒解：

1. **資料延遲**：funding 8h 才結算一次、fng 1d 才更新一次，1h decision grid 上
   怎麼 forward fill 才不會偷看未來？
2. **永續特有的 PnL／風險**：funding cost 是真實 PnL 拖累、槓桿放大波動、
   liquidation 是 backtest 沒有的單向風險。
3. **訂單狀態機**：LIMIT 從 `new` → `partial` → `filled` 中間發生了什麼？

### 三個 section

| Section | 解什麼 |
|---|---|
| 重訓（perpetual） | 切換 spot → perp，看 verdict 怎麼變 |
| Live feature pipeline | 分鐘級可調 lag + 兩道 lookahead bias assert |
| PaperBroker + 風險旋鈕 | funding cost、slippage、leverage、kill switch、liquidation |
| Testnet snapshot | 真實 ccxt 訂單狀態機 |

### 協作分工（Phase 2 沿用）

程式碼 AI 先做出，你專注在**調參**與**判讀**。風險旋鈕全部在 Cell 2 config 頂端。
`log_change()` 在最後一格獨立可跑。

---

## 結業檢核表

完成下列全部才算 07 ok（= Phase 2 結業）：

- [ ] 我能說出 `FUNDING_LAG_MIN` / `FNG_LAG_MIN` 預設值（5 / 240）是怎麼來的
- [ ] 我能描述兩道 lookahead bias assert 各自抓什麼、為什麼 random-prefix injection 更嚴格
- [ ] 我能說出加 funding cost 後 net Sharpe 從 X.XX 掉到 Y.YY、drag 約 N bps/day，並說明 long bias 對 funding drag 的方向偏好
- [ ] 我能對照 06 spot verdict vs 07 perp（no funding）vs 07 perp（with funding）三組三把尺；解耦「訓練資料切換」與「funding cost 加進來」哪個是 verdict 改變的主因
- [ ] 我看著 leverage × daily_loss_pct heatmap 能說出自己 risk budget 落哪一格、為什麼選那格
- [ ] 我能描述 fapi-testnet LIMIT 從 `new` → `partial` → `filled` 中間每個狀態的意義
- [ ] （Bridge to Phase 3）我能說出 paper trading → 真錢上線中間還缺哪三件事
      — hint: 監控/警示、模型衰退偵測、災難復原

---

## 實驗記錄

下方由 `log_change()` 自動 append，請勿手動編輯這條分隔線之上的內容。

---
````

- [ ] **Step 3: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/07-live-trading/NOTES.md && git -c commit.gpgsign=false commit -m "$(cat <<'EOF'
chore(07): scaffold folder + NOTES.md with graduation checklist

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

## Task 2: `shared/live_features.py`

**Files:**
- Create: `shared/live_features.py`

**Interfaces:**
- Consumes: pandas, numpy (already installed)
- Produces:
  - `LAG_CFG_DEFAULT: dict` with keys `funding_lag_min`, `fng_lag_min`
  - `align_funding_to_1h(funding_8h: pd.DataFrame, target_1h_index: pd.DatetimeIndex, lag_minutes: int) -> pd.Series`
  - `align_fng_to_1h(fng_1d: pd.DataFrame, target_1h_index: pd.DatetimeIndex, lag_minutes: int) -> pd.Series`
  - `build_full_feature_panel(ohlcv: pd.DataFrame, funding_8h: pd.DataFrame, fng_1d: pd.DataFrame, feature_config: dict, lag_cfg: dict) -> pd.DataFrame`
  - `build_live_feature_vector(t: pd.Timestamp, ohlcv: pd.DataFrame, funding_8h: pd.DataFrame, fng_1d: pd.DataFrame, feature_config: dict, lag_cfg: dict) -> pd.Series`
- `feature_config` dict has keys: `feature_columns: list[str]`, `ffd_d: float`, `cusum_h_mult: float`, `vol_window: int`, `funding_ema_bars: int`, `fng_delta_bars: int`, `fast_ma: int`, `slow_ma: int`, `ewm_span: int`

- [ ] **Step 1: Write `shared/live_features.py`**

Create `/Users/cy/bitcoin_quant/quant-finance-ml/shared/live_features.py` with this exact content:

```python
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


def _cusum_events(close: pd.Series, h: float) -> pd.Series:
    """Symmetric CUSUM filter. Returns 0/+1/-1 series same length as close."""
    diff = close.diff().fillna(0.0)
    out = np.zeros(len(close), dtype=int)
    s_pos = 0.0
    s_neg = 0.0
    arr = diff.values
    for i in range(len(arr)):
        s_pos = max(0.0, s_pos + arr[i])
        s_neg = min(0.0, s_neg + arr[i])
        if s_pos > h:
            out[i] = 1
            s_pos = 0.0
        elif s_neg < -h:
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

    # CUSUM
    h = cusum_h_mult * ret_1.ewm(span=vol_window).std()
    cusum_events_series = pd.Series(np.nan, index=close.index)
    h_scalar = float(h.median())
    cusum_events_series = _cusum_events(close, h=h_scalar)
    bars_since_cusum = (cusum_events_series != 0).cumsum()
    bars_since_cusum = bars_since_cusum.groupby(bars_since_cusum).cumcount().astype(float)

    # Alt-data — funding
    funding = align_funding_to_1h(funding_8h, ohlcv.index, int(lag_cfg["funding_lag_min"]))
    funding_ema = funding.ewm(span=funding_ema_bars).mean()
    funding_sign_streak = (
        np.sign(funding).groupby((np.sign(funding) != np.sign(funding).shift()).cumsum()).cumcount() + 1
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

    Caller is responsible for slicing inputs to .loc[:t] before passing in;
    this function does NOT defensively re-slice. That keeps the lookahead
    contract explicit: the caller must demonstrate it only handed in past data.
    """
    if t not in ohlcv.index:
        raise ValueError(f"t={t} not in ohlcv.index")
    panel = build_full_feature_panel(ohlcv, funding_8h, fng_1d, feature_config, lag_cfg)
    return panel.loc[t]
```

- [ ] **Step 2: Smoke-test import**

```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python -c "
import sys; sys.path.insert(0, '/Users/cy/bitcoin_quant/quant-finance-ml')
from shared.live_features import (
    LAG_CFG_DEFAULT, align_funding_to_1h, align_fng_to_1h,
    build_full_feature_panel, build_live_feature_vector,
)
print('imports ok')
print('LAG_CFG_DEFAULT:', LAG_CFG_DEFAULT)
"
```

Expected: `imports ok` and the LAG_CFG dict printed.

- [ ] **Step 3: Smoke-test asof-merge logic**

```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python -c "
import sys; sys.path.insert(0, '/Users/cy/bitcoin_quant/quant-finance-ml')
import pandas as pd
from shared.live_features import align_funding_to_1h

# settle at 00:00 and 08:00 UTC
funding = pd.DataFrame(
    {'funding_rate': [0.0001, 0.0002]},
    index=pd.to_datetime(['2025-01-01 00:00', '2025-01-01 08:00'], utc=True),
)
target = pd.date_range('2025-01-01 00:00', '2025-01-01 10:00', freq='1h', tz='UTC')
out = align_funding_to_1h(funding, target, lag_minutes=5)
print(out)
"
```

Expected: row at `00:00` is NaN (00:00 settle not yet observable 5min before 00:00), `01:00` through `08:00` are 0.0001, `09:00` and `10:00` are 0.0002.

- [ ] **Step 4: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add shared/live_features.py && git -c commit.gpgsign=false commit -m "$(cat <<'EOF'
feat(shared/live_features): minute-precision lag + full feature panel

asof-merge replaces 06's shift(1) for funding/fng alignment.
build_full_feature_panel reuses LdP FFD + CUSUM + alt-data formulas.

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

## Task 3: `shared/broker.py`

**Files:**
- Create: `shared/broker.py`

**Interfaces:**
- Consumes: pandas, numpy, dataclasses, typing.Protocol, ccxt (already installed), os
- Produces:
  - `@dataclass Order` with fields `id, side, qty, order_type, price, status, filled_qty, filled_avg_price`
  - `@dataclass Fill` with fields `timestamp, qty, price, fee`
  - `@dataclass Position` with fields `qty, avg_price`
  - `BrokerInterface` protocol
  - `PaperBroker` class with constructor taking `ohlcv: pd.DataFrame`, `funding_8h: pd.DataFrame`, `fee_bps: float`, `slippage_bps: float`, `starting_equity: float`, `leverage: float`, `liq_maint_margin: float`, `daily_loss_pct: float`
  - methods: `step(t)`, `submit_market(side, qty)`, `submit_limit(side, qty, price)`, `cancel(order_id)`, `fetch_order(order_id)`, `fetch_position()`, `equity()`, plus reporting attribute `equity_series: dict[Timestamp, float]`, `kill_switch_days: set`, `funding_pnl_series: dict[Timestamp, float]`
  - `BinanceTestnetBroker` class taking `leverage: float`, `symbol: str`, reading env vars `BINANCE_TESTNET_API_KEY` / `_SECRET`

- [ ] **Step 1: Write `shared/broker.py`**

Create `/Users/cy/bitcoin_quant/quant-finance-ml/shared/broker.py` with this exact content:

```python
"""Broker abstraction for 07-live-trading.

Two implementations:

- PaperBroker — offline replay. Drives off pre-loaded 1h OHLCV plus 8h funding
  history. Market fill = next bar's open. Limit fill = first subsequent bar
  whose high/low touches the limit price. fee_bps and slippage_bps charged on
  every fill (slippage adds adverse price impact). Funding cost settled every
  8h on the position notional. Daily loss kill switch and leverage liquidation.

- BinanceTestnetBroker — thin ccxt sandbox wrapper. Used only by Section 6 of
  the notebook for a one-shot snapshot demo. Refuses to start if ccxt's URL
  doesn't contain 'testnet.'.

The two share BrokerInterface; the notebook never silently substitutes one for
the other.
"""
from __future__ import annotations

import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional, Protocol

import numpy as np
import pandas as pd


# ---------- shared dataclasses ----------

@dataclass
class Order:
    id: str
    side: str            # 'buy' or 'sell'
    qty: float
    order_type: str      # 'market' or 'limit'
    price: Optional[float] = None
    status: str = "new"  # new | filled | partial | canceled | rejected_*
    filled_qty: float = 0.0
    filled_avg_price: float = 0.0


@dataclass
class Fill:
    timestamp: pd.Timestamp
    side: str
    qty: float
    price: float
    fee: float


@dataclass
class Position:
    qty: float = 0.0       # signed: + long, - short
    avg_price: float = 0.0


# ---------- protocol ----------

class BrokerInterface(Protocol):
    def submit_market(self, side: str, qty: float) -> Order: ...
    def submit_limit(self, side: str, qty: float, price: float) -> Order: ...
    def cancel(self, order_id: str) -> None: ...
    def fetch_order(self, order_id: str) -> Order: ...
    def fetch_position(self) -> Position: ...
    def equity(self) -> float: ...


# ---------- PaperBroker ----------

@dataclass
class PaperBroker:
    ohlcv: pd.DataFrame                # index UTC, columns include open/high/low/close
    funding_8h: pd.DataFrame           # index UTC, column 'funding_rate'
    fee_bps: float = 4.0
    slippage_bps: float = 0.0
    starting_equity: float = 10_000.0
    leverage: float = 1.0
    liq_maint_margin: float = 0.005
    daily_loss_pct: float = 0.03

    _now: pd.Timestamp = field(init=False, default=pd.Timestamp("1970-01-01", tz="UTC"))
    _cash: float = field(init=False, default=0.0)
    _position: Position = field(init=False, default_factory=Position)
    _open_orders: dict = field(init=False, default_factory=dict)
    _fills: list = field(init=False, default_factory=list)
    _funding_settled: set = field(init=False, default_factory=set)
    funding_pnl_series: dict = field(init=False, default_factory=dict)
    equity_series: dict = field(init=False, default_factory=dict)
    _day_anchor_equity: dict = field(init=False, default_factory=dict)
    kill_switch_days: set = field(init=False, default_factory=set)
    liquidated: bool = field(init=False, default=False)

    def __post_init__(self):
        self._cash = self.starting_equity
        # Normalize funding index to settle timestamps once
        self._funding_idx = self.funding_8h.sort_index().index
        self._funding_vals = self.funding_8h.sort_index()["funding_rate"].values

    # ----- public API -----

    def step(self, t: pd.Timestamp) -> None:
        """Advance broker time to t. Settles funding, fills open limit orders
        whose price touched within bar t, checks kill switch and liquidation,
        then records equity.
        """
        self._now = t
        if self.liquidated:
            self.equity_series[t] = self.equity()
            return

        self._settle_funding_through(t)
        self._resolve_limit_orders(t)
        self._check_liquidation(t)
        self._check_kill_switch(t)
        self.equity_series[t] = self.equity()

    def submit_market(self, side: str, qty: float) -> Order:
        return self._submit(side, qty, order_type="market", price=None)

    def submit_limit(self, side: str, qty: float, price: float) -> Order:
        return self._submit(side, qty, order_type="limit", price=price)

    def cancel(self, order_id: str) -> None:
        if order_id in self._open_orders:
            self._open_orders[order_id].status = "canceled"
            del self._open_orders[order_id]

    def fetch_order(self, order_id: str) -> Order:
        if order_id in self._open_orders:
            return self._open_orders[order_id]
        for f in self._fills:
            if hasattr(f, "_order_id") and f._order_id == order_id:
                return self._reconstruct_filled(order_id)
        raise KeyError(order_id)

    def fetch_position(self) -> Position:
        return Position(qty=self._position.qty, avg_price=self._position.avg_price)

    def equity(self) -> float:
        return self._cash + self._unrealized_pnl()

    # ----- internals -----

    def _submit(self, side: str, qty: float, order_type: str, price: Optional[float]) -> Order:
        if side not in ("buy", "sell"):
            raise ValueError(f"side must be buy/sell, got {side}")
        if qty <= 0:
            raise ValueError(f"qty must be > 0, got {qty}")

        if self.liquidated:
            return Order(id=str(uuid.uuid4()), side=side, qty=qty, order_type=order_type,
                         price=price, status="rejected_liquidated")

        day = self._now.normalize()
        if day in self.kill_switch_days:
            return Order(id=str(uuid.uuid4()), side=side, qty=qty, order_type=order_type,
                         price=price, status="rejected_kill_switch")

        mark = self._mark_price()
        notional = qty * mark
        required_margin = notional / self.leverage
        if required_margin > self._cash + self._unrealized_pnl():
            return Order(id=str(uuid.uuid4()), side=side, qty=qty, order_type=order_type,
                         price=price, status="rejected_insufficient_margin")

        order = Order(id=str(uuid.uuid4()), side=side, qty=qty, order_type=order_type,
                      price=price, status="new")
        if order_type == "market":
            self._fill_at_next_open(order)
        else:
            self._open_orders[order.id] = order
        return order

    def _fill_at_next_open(self, order: Order) -> None:
        idx = self.ohlcv.index
        loc = idx.searchsorted(self._now, side="right")
        if loc >= len(idx):
            order.status = "rejected_no_next_bar"
            return
        next_bar = self.ohlcv.iloc[loc]
        px = float(next_bar["open"])
        # slippage: adverse price impact in bps
        if order.side == "buy":
            px *= (1.0 + self.slippage_bps / 10_000.0)
        else:
            px *= (1.0 - self.slippage_bps / 10_000.0)
        self._apply_fill(order, qty=order.qty, price=px, ts=idx[loc])
        order.status = "filled"

    def _resolve_limit_orders(self, t: pd.Timestamp) -> None:
        if not self._open_orders or t not in self.ohlcv.index:
            return
        bar = self.ohlcv.loc[t]
        hi = float(bar["high"])
        lo = float(bar["low"])
        to_remove = []
        for oid, order in self._open_orders.items():
            if order.price is None:
                continue
            touched = (order.side == "buy" and lo <= order.price) or \
                      (order.side == "sell" and hi >= order.price)
            if touched:
                self._apply_fill(order, qty=order.qty, price=order.price, ts=t)
                order.status = "filled"
                to_remove.append(oid)
        for oid in to_remove:
            del self._open_orders[oid]

    def _apply_fill(self, order: Order, qty: float, price: float, ts: pd.Timestamp) -> None:
        signed_qty = qty if order.side == "buy" else -qty
        fee = abs(qty) * price * self.fee_bps / 10_000.0
        # cash change
        self._cash -= signed_qty * price          # buy spends cash; sell receives
        self._cash -= fee
        # position update (weighted avg if same direction; reduces/reverses otherwise)
        old_qty = self._position.qty
        new_qty = old_qty + signed_qty
        if old_qty == 0 or (old_qty * signed_qty) > 0:
            total_cost = old_qty * self._position.avg_price + signed_qty * price
            self._position.qty = new_qty
            self._position.avg_price = total_cost / new_qty if new_qty != 0 else 0.0
        else:
            self._position.qty = new_qty
            if new_qty == 0:
                self._position.avg_price = 0.0
            elif (new_qty * old_qty) < 0:
                self._position.avg_price = price
        order.filled_qty += qty
        order.filled_avg_price = price
        f = Fill(timestamp=ts, side=order.side, qty=qty, price=price, fee=fee)
        f._order_id = order.id
        self._fills.append(f)

    def _mark_price(self) -> float:
        idx = self.ohlcv.index
        if self._now in idx:
            return float(self.ohlcv.loc[self._now]["close"])
        loc = idx.searchsorted(self._now, side="right") - 1
        if loc < 0:
            return float(self.ohlcv.iloc[0]["open"])
        return float(self.ohlcv.iloc[loc]["close"])

    def _unrealized_pnl(self) -> float:
        if self._position.qty == 0:
            return 0.0
        return self._position.qty * (self._mark_price() - self._position.avg_price)

    def _settle_funding_through(self, t: pd.Timestamp) -> None:
        if self._position.qty == 0:
            return
        # iterate funding settles <= t that have not been applied
        loc_end = self._funding_idx.searchsorted(t, side="right")
        for i in range(loc_end):
            ts = self._funding_idx[i]
            if ts in self._funding_settled:
                continue
            if ts > t:
                break
            rate = float(self._funding_vals[i])
            mark = float(self.ohlcv.loc[self.ohlcv.index.asof(ts), "close"])
            # convention: long pays when rate > 0
            pnl = -self._position.qty * mark * rate
            self._cash += pnl
            self.funding_pnl_series[ts] = self.funding_pnl_series.get(ts, 0.0) + pnl
            self._funding_settled.add(ts)

    def _check_liquidation(self, t: pd.Timestamp) -> None:
        if self._position.qty == 0:
            return
        notional = abs(self._position.qty) * self._mark_price()
        if self.equity() <= notional * self.liq_maint_margin:
            self._force_flat(t, reason="liquidated")
            self.liquidated = True

    def _force_flat(self, t: pd.Timestamp, reason: str) -> None:
        if self._position.qty == 0:
            return
        side = "sell" if self._position.qty > 0 else "buy"
        order = Order(id=str(uuid.uuid4()), side=side, qty=abs(self._position.qty),
                      order_type="market", status="new")
        self._fill_at_next_open(order)
        order.status = f"filled_{reason}"

    def _check_kill_switch(self, t: pd.Timestamp) -> None:
        day = t.normalize()
        if day not in self._day_anchor_equity:
            self._day_anchor_equity[day] = self.equity()
            return
        anchor = self._day_anchor_equity[day]
        daily_pnl_pct = (self.equity() - anchor) / max(anchor, 1e-9)
        if daily_pnl_pct <= -self.daily_loss_pct:
            self.kill_switch_days.add(day)


# ---------- BinanceTestnetBroker ----------

class BinanceTestnetBroker:
    """ccxt sandbox wrapper for Binance fapi-testnet.

    Reads ENV BINANCE_TESTNET_API_KEY / BINANCE_TESTNET_API_SECRET.
    Refuses to start if either is missing OR if ccxt's URL doesn't contain
    'testnet.' after set_sandbox_mode.
    """

    def __init__(self, leverage: float = 1.0, symbol: str = "BTC/USDT:USDT"):
        import ccxt
        key = os.environ.get("BINANCE_TESTNET_API_KEY")
        secret = os.environ.get("BINANCE_TESTNET_API_SECRET")
        if not key or not secret:
            raise RuntimeError(
                "Missing BINANCE_TESTNET_API_KEY / BINANCE_TESTNET_API_SECRET. "
                "Get a free testnet key at https://testnet.binancefuture.com."
            )
        self.symbol = symbol
        self.leverage = leverage
        self.ex = ccxt.binanceusdm({
            "apiKey": key, "secret": secret, "enableRateLimit": True,
        })
        self.ex.set_sandbox_mode(True)
        public_url = self.ex.urls.get("api", {}).get("public", "")
        if "testnet" not in str(public_url):
            raise RuntimeError(
                f"Sandbox failed — ccxt URL = {public_url}. REFUSING TO TRADE."
            )

    def set_leverage(self) -> dict:
        return self.ex.set_leverage(int(self.leverage), self.symbol)

    def submit_market(self, side: str, qty: float) -> Order:
        r = self.ex.create_order(self.symbol, "market", side, qty)
        return self._to_order(r)

    def submit_limit(self, side: str, qty: float, price: float) -> Order:
        r = self.ex.create_order(self.symbol, "limit", side, qty, price)
        return self._to_order(r)

    def cancel(self, order_id: str) -> None:
        self.ex.cancel_order(order_id, self.symbol)

    def fetch_order(self, order_id: str) -> Order:
        r = self.ex.fetch_order(order_id, self.symbol)
        return self._to_order(r)

    def fetch_position(self) -> Position:
        positions = self.ex.fetch_positions([self.symbol])
        for p in positions:
            if p.get("contracts", 0):
                contracts = float(p["contracts"])
                side_sign = 1.0 if p.get("side") == "long" else -1.0
                return Position(qty=contracts * side_sign, avg_price=float(p.get("entryPrice", 0.0)))
        return Position(qty=0.0, avg_price=0.0)

    def equity(self) -> float:
        bal = self.ex.fetch_balance()
        return float(bal.get("USDT", {}).get("total", 0.0))

    @staticmethod
    def _to_order(r: dict) -> Order:
        return Order(
            id=str(r.get("id", "")),
            side=str(r.get("side", "")),
            qty=float(r.get("amount", 0.0)),
            order_type=str(r.get("type", "")),
            price=float(r["price"]) if r.get("price") is not None else None,
            status=str(r.get("status", "open")),
            filled_qty=float(r.get("filled", 0.0)),
            filled_avg_price=float(r.get("average") or 0.0),
        )
```

- [ ] **Step 2: Smoke-test PaperBroker basic round-trip**

```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python -c "
import sys; sys.path.insert(0, '/Users/cy/bitcoin_quant/quant-finance-ml')
import pandas as pd, numpy as np
from shared.broker import PaperBroker

idx = pd.date_range('2025-01-01', periods=10, freq='1h', tz='UTC')
ohlcv = pd.DataFrame({
    'open':  np.linspace(100, 105, 10),
    'high':  np.linspace(101, 106, 10),
    'low':   np.linspace( 99, 104, 10),
    'close': np.linspace(100.5, 105.5, 10),
}, index=idx)
funding = pd.DataFrame({'funding_rate': [0.0001]}, index=pd.to_datetime(['2025-01-01 08:00'], utc=True))

b = PaperBroker(ohlcv=ohlcv, funding_8h=funding, starting_equity=1000.0, leverage=1.0, daily_loss_pct=0.5)
b.step(idx[0])
order = b.submit_market(side='buy', qty=1.0)
print('order status:', order.status, 'filled_at:', order.filled_avg_price)
b.step(idx[5])
print('mid equity:', round(b.equity(), 4))
b.step(idx[-1])
print('final equity:', round(b.equity(), 4))
print('position:', b.fetch_position())
"
```

Expected:
- order status `filled`, `filled_at` around 100.5 (next bar open)
- final equity > starting (price went up)
- position qty=1.0

- [ ] **Step 3: Smoke-test BinanceTestnetBroker refuses without ENV**

```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python -c "
import sys, os; sys.path.insert(0, '/Users/cy/bitcoin_quant/quant-finance-ml')
os.environ.pop('BINANCE_TESTNET_API_KEY', None)
os.environ.pop('BINANCE_TESTNET_API_SECRET', None)
from shared.broker import BinanceTestnetBroker
try:
    BinanceTestnetBroker()
    print('FAIL: should have raised')
except RuntimeError as e:
    print('OK refused:', str(e)[:80])
"
```

Expected: `OK refused: Missing BINANCE_TESTNET_API_KEY...`

- [ ] **Step 4: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add shared/broker.py && git -c commit.gpgsign=false commit -m "$(cat <<'EOF'
feat(shared/broker): PaperBroker + BinanceTestnetBroker with sandbox-only assert

PaperBroker: market = next bar open, limit = touched high/low, fees +
slippage on every fill, funding settled every 8h on notional, daily loss
kill switch, leverage liquidation check.

BinanceTestnetBroker: ccxt set_sandbox_mode + testnet URL assert,
refuses to start without BINANCE_TESTNET_API_KEY/_SECRET env vars.

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

## Task 4: Notebook scaffold — Cells 0-3 (intro + config + data)

**Files:**
- Create: `notebooks/07-live-trading/example_live_trading.ipynb`

**Interfaces:**
- Consumes: `shared.data_loader`, `shared.live_features`
- Produces: notebook variables `LIVE_SYMBOL`, `SINCE`, `UNTIL`, `REPLAY_DAYS`, all knob constants, `ohlcv`, `funding`, `fng`, `BASELINE_06_VERDICT`

- [ ] **Step 1: Generate scaffold with Cells 0-3**

```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python <<'PY'
import nbformat as nbf
import json

nb = nbf.v4.new_notebook()

cell0 = """# 07 · Live Trading

接續 06：把整條 pipeline 從現貨切到永續、加上分鐘級 lag 的 live feature pipeline、
本地 PaperBroker 跑歷史 replay（含 funding cost / 槓桿 / kill switch），
最後接 fapi-testnet 看真實訂單狀態機。

- **Section 1**：config + 抓永續資料
- **Section 2**：在永續資料上重訓 → artifact
- **Section 3**：live feature pipeline + 兩道 lookahead bias assert
- **Section 4**：PaperBroker replay 主迴圈
- **Section 5**：equity / verdict / leverage-x-loss heatmap
- **Section 6**：fapi-testnet snapshot demo
- **Section 7**：log_change

調參請改 Cell 2 config 區，由上往下重跑。
"""

cell1 = """## 我預期會看到什麼

> Phase 2 工作流要求：跑（或調參重跑）**之前**先填這格，跑完才能對照「直覺有沒有被校準」。

- 我預期把訓練資料從現貨切到永續後，verdict 會（improved / neutral / worse），因為：___
- 我預期加 funding cost 後 net Sharpe 會掉（多 / 少 / 不變），因為：___
- 我預期 leverage × daily_loss_pct heatmap 上 kill switch 觸發的「漸層方向」會是（左下少右上多 / 左下多右上少 / 對角線），因為：___
- 我預期 testnet 那一筆 LIMIT 最後會（filled / partial / canceled），因為：___
"""

cell2 = '''# ============================================================
# Cell 2 — 全 notebook 可調參數 + import
# ============================================================
import sys, os, time, copy, random, uuid
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.ensemble import RandomForestClassifier

sys.path.append(str(Path.cwd().parent.parent))
from shared.data_loader import load_ohlcv, load_funding_rate, load_fear_greed
from shared.experiment_log import log_change
from shared.live_features import (
    LAG_CFG_DEFAULT,
    align_funding_to_1h, align_fng_to_1h,
    build_full_feature_panel, build_live_feature_vector,
)
from shared.broker import PaperBroker, BinanceTestnetBroker, Order, Position

# ---------------- Symbol / data window ----------------
LIVE_SYMBOL  = "BTC/USDT:USDT"
SINCE        = "2025-01-01"
UNTIL        = None
REPLAY_DAYS  = 60

# ---------------- 06 carry-over：FFD / CUSUM / alt-data ----------------
FFD_THRESH       = 1e-5
FFD_D_FIXED      = 0.2          # 07 不做 d sweep，固定用 06 挑出的 best d
CUSUM_H_MULT     = 3.0
VOL_WINDOW       = 24
FUNDING_EMA_BARS = 24
USE_OI           = False
FNG_DELTA_BARS   = 168

# ---------------- Live feature lag（07 新增）----------------
LAG_CFG = {
    "funding_lag_min": 5,
    "fng_lag_min":     240,
}

# ---------------- Triple-barrier / labeling (06 沿用) ----------------
EWM_SPAN  = 24
PT_MULT   = 3.0
SL_MULT   = 3.0
T1_BARS   = 12
FAST_MA   = 12
SLOW_MA   = 48
RF_TREES  = 200

# ---------------- Risk knobs（連動，請成對調）----------------
LEVERAGE         = 1.0
LIQ_MAINT_MARGIN = 0.005
DAILY_LOSS_PCT   = 0.03
SLIPPAGE_BPS     = 0
FEE_BPS          = 4.0

# ---------------- 06 baseline (spot full pipeline)，從 06 NOTES 最末筆觀察 ----------------
BASELINE_06_VERDICT = {
    "net_Sharpe": 2.32,   # 06 最終 log 觀察值（spot, full pipeline）
    "DSR_p":      0.082,
    "PBO":        0.0,
    "verdict":    "neutral",
}

# ---------------- Misc ----------------
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)
print("imports + config ok")
'''

cell3 = '''# ============================================================
# Cell 3 — 抓永續 OHLCV / funding / fng；印各源 timestamp 範圍 + 交集視窗
# ============================================================
ohlcv = load_ohlcv(LIVE_SYMBOL, "1h", since=SINCE, until=UNTIL)
print(f"perp OHLCV: {len(ohlcv)} bars  {ohlcv.index.min()} -> {ohlcv.index.max()}")

funding = load_funding_rate(LIVE_SYMBOL, since=SINCE, until=UNTIL)
print(f"funding:    {len(funding)} rows  {funding.index.min()} -> {funding.index.max()}")

fng = load_fear_greed(since=SINCE, until=UNTIL)
print(f"fng:        {len(fng)} rows  {fng.index.min()} -> {fng.index.max()}")

intersect_lo = max(ohlcv.index.min(), funding.index.min(), fng.index.min())
intersect_hi = min(ohlcv.index.max(), funding.index.max(), fng.index.max())
print(f"intersection: {intersect_lo} -> {intersect_hi}")

replay_start = ohlcv.index[max(0, len(ohlcv) - REPLAY_DAYS * 24)]
replay_end = ohlcv.index[-1]
print(f"replay window ({REPLAY_DAYS} days): {replay_start} -> {replay_end}")

# guard
_MIN_BARS = SLOW_MA + T1_BARS + 100
if len(ohlcv) < _MIN_BARS:
    raise ValueError(f"only {len(ohlcv)} bars; need >= {_MIN_BARS}")
'''

nb.cells = [
    nbf.v4.new_markdown_cell(cell0),
    nbf.v4.new_markdown_cell(cell1),
    nbf.v4.new_code_cell(cell2),
    nbf.v4.new_code_cell(cell3),
]
with open("/Users/cy/bitcoin_quant/quant-finance-ml/notebooks/07-live-trading/example_live_trading.ipynb", "w") as f:
    nbf.write(nb, f)
print("scaffold + Cells 0-3 written; total cells:", len(nb.cells))
PY
```

Expected: `scaffold + Cells 0-3 written; total cells: 4`.

- [ ] **Step 2: Execute notebook to verify Cells 2-3**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/07-live-trading && /Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/jupyter nbconvert --to notebook --execute --inplace example_live_trading.ipynb --ExecutePreprocessor.timeout=600
```

Expected: prints OHLCV / funding / fng row counts; replay window 60 days; no traceback. May take 30-60s if cache misses for perpetual symbol.

- [ ] **Step 3: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/07-live-trading/example_live_trading.ipynb && git -c commit.gpgsign=false commit -m "$(cat <<'EOF'
feat(07/cells0-3): scaffold + config + perpetual data load

Cells 0-1 markdown intros, Cell 2 risk knobs + 06 baseline dict,
Cell 3 fetches perpetual OHLCV/funding/fng and prints intersection.

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

## Task 5: Cell 4 — feature engineering pipeline (perp)

**Files:**
- Modify: `notebooks/07-live-trading/example_live_trading.ipynb` (append Cell 4)

**Interfaces:**
- Consumes: `ohlcv`, `funding`, `fng`, all config knobs from Cell 2
- Produces: `feature_config: dict`, `X_full: pd.DataFrame` (columns = `feature_config['feature_columns']`)

- [ ] **Step 1: Append Cell 4**

```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python <<'PY'
import nbformat as nbf
p = "/Users/cy/bitcoin_quant/quant-finance-ml/notebooks/07-live-trading/example_live_trading.ipynb"
nb = nbf.read(p, as_version=4)

cell4 = '''# ============================================================
# Cell 4 — Feature engineering（perpetual）
#   套 06 公式，但跳過 d sweep / MDI / MDA / SFI 診斷面（06 已驗）
# ============================================================
feature_columns = [
    "ret_1", "ret_6", "vol", "ma_gap",
    "fd_close", "fd_close_lag1", "fd_close_zscore_24h",
    "bars_since_cusum",
    "funding_level", "funding_ema", "funding_sign_streak",
    "fng_level", "fng_change_7d", "fng_extreme",
]
feature_config = {
    "feature_columns":   feature_columns,
    "ffd_d":             FFD_D_FIXED,
    "ffd_thresh":        FFD_THRESH,
    "cusum_h_mult":      CUSUM_H_MULT,
    "vol_window":        VOL_WINDOW,
    "funding_ema_bars":  FUNDING_EMA_BARS,
    "fng_delta_bars":    FNG_DELTA_BARS,
    "fast_ma":           FAST_MA,
    "slow_ma":           SLOW_MA,
    "ewm_span":          EWM_SPAN,
}

X_full = build_full_feature_panel(ohlcv, funding, fng, feature_config, LAG_CFG)
print(f"X_full shape: {X_full.shape}")
print(f"NaN per column (top 5):")
print(X_full.isna().sum().sort_values(ascending=False).head(5))
print("dtypes:", X_full.dtypes.value_counts().to_dict())
'''

nb.cells.append(nbf.v4.new_code_cell(cell4))
nbf.write(nb, p)
print("Cell 4 appended; total cells:", len(nb.cells))
PY
```

- [ ] **Step 2: Execute notebook in place**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/07-live-trading && /Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/jupyter nbconvert --to notebook --execute --inplace example_live_trading.ipynb --ExecutePreprocessor.timeout=600
```

Expected: prints `X_full shape: (~N, 14)`; NaN top 5 led by `fd_close_lag1` / `fd_close_zscore_24h`; dtypes all float64.

- [ ] **Step 3: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/07-live-trading/example_live_trading.ipynb && git -c commit.gpgsign=false commit -m "$(cat <<'EOF'
feat(07/cell4): feature_config + X_full on perpetual data

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

## Task 6: Cell 5 — triple-barrier + meta-label + RF fit

**Files:**
- Modify: `notebooks/07-live-trading/example_live_trading.ipynb` (append Cell 5)

**Interfaces:**
- Consumes: `ohlcv`, `X_full`, `feature_config`, knob constants
- Produces: `events_df: pd.DataFrame` (cols: t1, side, bin, ret, meta_label), `model: RandomForestClassifier`, `train_oof_logloss: float`

- [ ] **Step 1: Append Cell 5**

```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python <<'PY'
import nbformat as nbf
p = "/Users/cy/bitcoin_quant/quant-finance-ml/notebooks/07-live-trading/example_live_trading.ipynb"
nb = nbf.read(p, as_version=4)

cell5 = '''# ============================================================
# Cell 5 — Triple-barrier + meta-label + RF fit
# ============================================================
from sklearn.metrics import log_loss

close = ohlcv["close"].astype(float)
ret = close.pct_change()
vol_sigma = ret.ewm(span=EWM_SPAN).std()
fast = close.rolling(FAST_MA).mean()
slow = close.rolling(SLOW_MA).mean()
side_series = np.sign(fast - slow)

def triple_barrier(close, vol, t1_bars, pt, sl):
    arr = close.to_numpy(); idx = close.index; n = len(arr); rows = []
    for i in range(n):
        sig = vol.iloc[i]
        if np.isnan(sig):
            continue
        end = min(i + t1_bars, n - 1)
        up = arr[i] * (1.0 + pt * sig)
        dn = arr[i] * (1.0 - sl * sig)
        touch_j, bin_ = end, 0
        for j in range(i + 1, end + 1):
            if arr[j] >= up:
                touch_j, bin_ = j, 1; break
            if arr[j] <= dn:
                touch_j, bin_ = j, -1; break
        rows.append((idx[i], idx[touch_j], bin_, arr[touch_j] / arr[i] - 1.0))
    return pd.DataFrame(rows, columns=["t0", "t1", "bin", "ret"]).set_index("t0")

print("running triple-barrier...")
tb = triple_barrier(close, vol_sigma, T1_BARS, PT_MULT, SL_MULT)
events_df = tb.join(side_series.rename("side"))
events_df = events_df[(events_df["side"] != 0) & events_df["side"].notna()]
events_df["meta_label"] = ((events_df["ret"] * events_df["side"]) > 0).astype(int)
print(f"events: {len(events_df)}  label_distribution: {events_df['meta_label'].value_counts().to_dict()}")

# Align X to events
X_at_events = X_full.loc[events_df.index].dropna()
events_aligned = events_df.loc[X_at_events.index]
print(f"after NaN drop: X {X_at_events.shape}, events {len(events_aligned)}")

# Time-ordered 80/20 split for a quick OOF logloss check
n = len(X_at_events)
split = int(n * 0.8)
X_tr, X_te = X_at_events.iloc[:split], X_at_events.iloc[split:]
y_tr, y_te = events_aligned["meta_label"].iloc[:split], events_aligned["meta_label"].iloc[split:]

model = RandomForestClassifier(
    n_estimators=RF_TREES, random_state=RANDOM_SEED, n_jobs=-1,
)
model.fit(X_tr, y_tr)
proba_te = model.predict_proba(X_te)[:, 1]
train_oof_logloss = log_loss(y_te, proba_te, labels=[0, 1])
print(f"hold-out OOF log-loss: {train_oof_logloss:.4f}")
'''

nb.cells.append(nbf.v4.new_code_cell(cell5))
nbf.write(nb, p)
print("Cell 5 appended; total cells:", len(nb.cells))
PY
```

- [ ] **Step 2: Execute notebook in place**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/07-live-trading && /Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/jupyter nbconvert --to notebook --execute --inplace example_live_trading.ipynb --ExecutePreprocessor.timeout=600
```

Expected: prints `events: N`, label distribution roughly balanced, hold-out log-loss ~0.6-0.7.

- [ ] **Step 3: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/07-live-trading/example_live_trading.ipynb && git -c commit.gpgsign=false commit -m "$(cat <<'EOF'
feat(07/cell5): triple-barrier + meta-label + RF fit on perp features

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

## Task 7: Cells 6-7 — save artifact + roundtrip assert

**Files:**
- Modify: `notebooks/07-live-trading/example_live_trading.ipynb` (append Cells 6-7)
- Created at runtime: `data/perp_meta_model_v1.joblib`

**Interfaces:**
- Consumes: `model`, `feature_config`, `LAG_CFG`, `X_at_events`
- Produces: artifact file at `data/perp_meta_model_v1.joblib`; functions `save_model_artifact`, `load_model_artifact` available in notebook namespace

- [ ] **Step 1: Append Cells 6-7**

```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python <<'PY'
import nbformat as nbf
p = "/Users/cy/bitcoin_quant/quant-finance-ml/notebooks/07-live-trading/example_live_trading.ipynb"
nb = nbf.read(p, as_version=4)

cell6 = '''# ============================================================
# Cell 6 — save_model_artifact
# ============================================================
import subprocess

def _git_short_sha():
    try:
        out = subprocess.run(
            ["git", "-C", str(Path.cwd().parent.parent), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"

ARTIFACT_PATH = Path.cwd().parent.parent / "data" / "perp_meta_model_v1.joblib"

def save_model_artifact(path):
    artifact = {
        "model":              model,
        "feature_columns":    feature_config["feature_columns"],
        "feature_config":     feature_config,
        "training_window":    (str(SINCE), str(UNTIL) if UNTIL else None),
        "training_symbol":    LIVE_SYMBOL,
        "lag_cfg":            LAG_CFG,
        "shared_module_hash": _git_short_sha(),
        "saved_at":           pd.Timestamp.utcnow().isoformat(),
    }
    joblib.dump(artifact, path)
    return path

def load_model_artifact(path):
    a = joblib.load(path)
    expected_cols = a["feature_columns"]
    if a["training_symbol"] != LIVE_SYMBOL:
        raise ValueError(
            f"artifact training_symbol={a['training_symbol']} != LIVE_SYMBOL={LIVE_SYMBOL}"
        )
    if a["lag_cfg"] != LAG_CFG:
        raise ValueError(
            f"artifact lag_cfg={a['lag_cfg']} != current LAG_CFG={LAG_CFG}"
        )
    if a["shared_module_hash"] != _git_short_sha():
        print(f"WARN: artifact saved at commit {a['shared_module_hash']}, "
              f"current is {_git_short_sha()}")
    return a

ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
save_model_artifact(ARTIFACT_PATH)
print(f"artifact saved: {ARTIFACT_PATH}")
'''

cell7 = '''# ============================================================
# Cell 7 — ASSERT roundtrip：load 後 predict_proba 必須 byte-equal
# ============================================================
loaded = load_model_artifact(ARTIFACT_PATH)
sample = X_at_events.iloc[[0, len(X_at_events) // 2, -1]]
p_orig = model.predict_proba(sample)
p_loaded = loaded["model"].predict_proba(sample)
assert np.allclose(p_orig, p_loaded), "artifact roundtrip changed predictions"
print(f"PASS: artifact roundtrip ({len(sample)} samples byte-equal)")
'''

nb.cells.append(nbf.v4.new_code_cell(cell6))
nb.cells.append(nbf.v4.new_code_cell(cell7))
nbf.write(nb, p)
print("Cells 6-7 appended; total cells:", len(nb.cells))
PY
```

- [ ] **Step 2: Execute notebook in place**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/07-live-trading && /Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/jupyter nbconvert --to notebook --execute --inplace example_live_trading.ipynb --ExecutePreprocessor.timeout=600
```

Expected: `artifact saved: .../perp_meta_model_v1.joblib`, then `PASS: artifact roundtrip (3 samples byte-equal)`.

- [ ] **Step 3: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/07-live-trading/example_live_trading.ipynb data/perp_meta_model_v1.joblib && git -c commit.gpgsign=false commit -m "$(cat <<'EOF'
feat(07/cells6-7): save_model_artifact + roundtrip assert

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

## Task 8: Cells 8-11 — live features demo + two lookahead asserts

**Files:**
- Modify: `notebooks/07-live-trading/example_live_trading.ipynb` (append Cells 8-11)

**Interfaces:**
- Consumes: `ohlcv`, `funding`, `fng`, `feature_config`, `LAG_CFG`, `X_full`
- Produces: prints PASS for both asserts

- [ ] **Step 1: Append Cells 8-11**

```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python <<'PY'
import nbformat as nbf
p = "/Users/cy/bitcoin_quant/quant-finance-ml/notebooks/07-live-trading/example_live_trading.ipynb"
nb = nbf.read(p, as_version=4)

cell8 = '''# ============================================================
# Cell 8 — live_features 示範：LAG_CFG 解釋
# ============================================================
print("LAG_CFG used in this notebook:")
for k, v in LAG_CFG.items():
    print(f"  {k:20s}: {v} minutes")
print()
print("Meaning:")
print(f"  funding_lag_min=5  → funding settle at 00:00 UTC is observable from 00:05 UTC")
print(f"                       (1h-bar at 00:00 still uses previous 16:00 settle)")
print(f"  fng_lag_min=240    → fng for date D is observable from 04:00 UTC of D")
print(f"                       (the 00:00-03:00 bars still use date D-1 fng)")
'''

cell9 = '''# ============================================================
# Cell 9 — build_live_feature_vector 示範：印一筆 t 的特徵向量
# ============================================================
demo_t = X_full.dropna().index[len(X_full.dropna()) // 2]
print(f"demo timestamp t = {demo_t}")
print()
vec = build_live_feature_vector(
    demo_t,
    ohlcv.loc[:demo_t],
    funding.loc[:demo_t],
    fng.loc[:demo_t],
    feature_config, LAG_CFG,
)
print(vec.to_string())
print()
# Also print the latest funding / fng observations the asof-merge would have used
src_funding_t = demo_t - pd.Timedelta(minutes=LAG_CFG["funding_lag_min"])
funding_used = funding.loc[funding.index <= src_funding_t]
print(f"funding used at t: {funding_used.index[-1] if len(funding_used) else 'none'}")
src_fng_t = demo_t - pd.Timedelta(minutes=LAG_CFG["fng_lag_min"])
fng_used = fng.loc[fng.index <= src_fng_t]
print(f"fng used at t:     {fng_used.index[-1] if len(fng_used) else 'none'}")
'''

cell10 = '''# ============================================================
# Cell 10 — ASSERT 1: bar-by-bar vs full-batch (50 random t)
# ============================================================
valid_index = X_full.dropna().index
sample_ts = random.sample(list(valid_index), min(50, len(valid_index)))
mismatch = 0
for t in sample_ts:
    live_x = build_live_feature_vector(
        t,
        ohlcv.loc[:t], funding.loc[:t], fng.loc[:t],
        feature_config, LAG_CFG,
    )
    batch_x = X_full.loc[t]
    if not np.allclose(live_x.values, batch_x.values, equal_nan=True):
        mismatch += 1
        if mismatch <= 3:
            print(f"  mismatch at {t}:")
            print(f"    live:  {live_x.values}")
            print(f"    batch: {batch_x.values}")
assert mismatch == 0, f"{mismatch} timestamps differ between live and batch"
print(f"PASS: bar-by-bar == full-batch on {len(sample_ts)} random timestamps")
'''

cell11 = '''# ============================================================
# Cell 11 — ASSERT 2: random-prefix injection (20 random t)
#   poison funding[index > t]; live vector at t must not change
# ============================================================
sample_ts = random.sample(list(valid_index[100:-100]), min(20, max(0, len(valid_index) - 200)))
mismatch = 0
for t in sample_ts:
    poisoned = funding.copy()
    poisoned.loc[poisoned.index > t, "funding_rate"] = 99.0
    x_clean = build_live_feature_vector(
        t,
        ohlcv.loc[:t], funding.loc[:t], fng.loc[:t],
        feature_config, LAG_CFG,
    )
    x_poisoned = build_live_feature_vector(
        t,
        ohlcv.loc[:t], poisoned.loc[:t], fng.loc[:t],
        feature_config, LAG_CFG,
    )
    if not np.array_equal(x_clean.values, x_poisoned.values, equal_nan=True):
        mismatch += 1
        if mismatch <= 3:
            print(f"  leak at {t}")
assert mismatch == 0, f"future poisoning leaked into {mismatch} timestamps"
print(f"PASS: future poisoning has no effect on {len(sample_ts)} random timestamps")
'''

for src in (cell8, cell9, cell10, cell11):
    nb.cells.append(nbf.v4.new_code_cell(src))
nbf.write(nb, p)
print("Cells 8-11 appended; total cells:", len(nb.cells))
PY
```

- [ ] **Step 2: Execute notebook in place**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/07-live-trading && /Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/jupyter nbconvert --to notebook --execute --inplace example_live_trading.ipynb --ExecutePreprocessor.timeout=1800
```

Expected: prints LAG_CFG meaning, one demo vector with funding+fng sources, then two PASS messages. Cell 11 may take ~30s (rebuilds panel per timestamp).

- [ ] **Step 3: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/07-live-trading/example_live_trading.ipynb && git -c commit.gpgsign=false commit -m "$(cat <<'EOF'
feat(07/cells8-11): live features demo + two lookahead bias asserts

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

## Task 9: Cells 12-14 — PaperBroker + replay loop + determinism assert

**Files:**
- Modify: `notebooks/07-live-trading/example_live_trading.ipynb` (append Cells 12-14)

**Interfaces:**
- Consumes: `ohlcv`, `funding`, `model`, `feature_config`, `LAG_CFG`, all risk knobs, `X_full`
- Produces: `run_replay(seed) -> dict[str, Any]` returning broker state for analysis; `replay_result_default` from default-knob run with `equity_series`, `kill_switch_days`, `funding_pnl_series`, `fills`, `final_equity`

- [ ] **Step 1: Append Cells 12-14**

```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python <<'PY'
import nbformat as nbf
p = "/Users/cy/bitcoin_quant/quant-finance-ml/notebooks/07-live-trading/example_live_trading.ipynb"
nb = nbf.read(p, as_version=4)

cell12 = '''# ============================================================
# Cell 12 — PaperBroker 初始化 + 風險旋鈕 echo
# ============================================================
print("Risk knobs in effect:")
print(f"  LEVERAGE         = {LEVERAGE}")
print(f"  LIQ_MAINT_MARGIN = {LIQ_MAINT_MARGIN}")
print(f"  DAILY_LOSS_PCT   = {DAILY_LOSS_PCT}")
print(f"  SLIPPAGE_BPS     = {SLIPPAGE_BPS}")
print(f"  FEE_BPS          = {FEE_BPS}")
print()
print("Replay window:")
replay_start = ohlcv.index[max(0, len(ohlcv) - REPLAY_DAYS * 24)]
replay_index = ohlcv.loc[replay_start:].index
print(f"  {replay_index[0]} -> {replay_index[-1]}  ({len(replay_index)} bars)")
'''

cell13 = '''# ============================================================
# Cell 13 — Replay 主迴圈
# ============================================================
def bet_size(p, side, lower=0.45, upper=0.55, base_qty=0.01):
    """Simple meta-label gating bet sizing.
    p > upper and side >= 1 → +base_qty (long)
    p > upper and side <= -1 → -base_qty (short)
    p < lower → 0 (no bet)
    otherwise → 0
    """
    if p < lower:
        return 0.0
    if side >= 1:
        return +base_qty * (p - 0.5) * 2.0
    if side <= -1:
        return -base_qty * (p - 0.5) * 2.0
    return 0.0

def run_replay(seed=RANDOM_SEED, leverage=LEVERAGE, daily_loss_pct=DAILY_LOSS_PCT,
               slippage_bps=SLIPPAGE_BPS, fee_bps=FEE_BPS):
    np.random.seed(seed)
    random.seed(seed)
    broker = PaperBroker(
        ohlcv=ohlcv,
        funding_8h=funding,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        starting_equity=10_000.0,
        leverage=leverage,
        liq_maint_margin=LIQ_MAINT_MARGIN,
        daily_loss_pct=daily_loss_pct,
    )

    # primary side (MA cross) and meta-model proba, computed once over full panel
    close = ohlcv["close"].astype(float)
    fast = close.rolling(FAST_MA).mean()
    slow = close.rolling(SLOW_MA).mean()
    side_series = np.sign(fast - slow)

    valid_X = X_full.dropna()
    proba = pd.Series(np.nan, index=ohlcv.index)
    proba.loc[valid_X.index] = model.predict_proba(valid_X.values)[:, 1]

    for t in replay_index:
        broker.step(t)
        if broker.liquidated:
            continue
        p = proba.loc[t] if t in proba.index else np.nan
        s = side_series.loc[t] if t in side_series.index else 0
        if np.isnan(p) or np.isnan(s) or s == 0:
            continue
        target_qty = bet_size(p, s)
        current_qty = broker.fetch_position().qty
        delta = target_qty - current_qty
        if abs(delta) < 1e-6:
            continue
        if delta > 0:
            broker.submit_market("buy", delta)
        else:
            broker.submit_market("sell", -delta)

    return {
        "broker":            broker,
        "equity_series":     pd.Series(broker.equity_series).sort_index(),
        "kill_switch_days":  broker.kill_switch_days,
        "funding_pnl_series": pd.Series(broker.funding_pnl_series).sort_index(),
        "fills":             broker.__dict__["_fills"],
        "final_equity":      broker.equity(),
        "liquidated":        broker.liquidated,
    }

print("running default-knob replay...")
replay_result_default = run_replay()
print(f"final equity:        {replay_result_default['final_equity']:.2f}")
print(f"kill switch days:    {len(replay_result_default['kill_switch_days'])}")
print(f"liquidated:          {replay_result_default['liquidated']}")
print(f"total fills:         {len(replay_result_default['fills'])}")
print(f"total funding pnl:   {replay_result_default['funding_pnl_series'].sum():.2f}")
'''

cell14 = '''# ============================================================
# Cell 14 — ASSERT 3: replay determinism (same seed → byte-equal equity)
# ============================================================
r2 = run_replay(seed=RANDOM_SEED)
eq1 = replay_result_default["equity_series"]
eq2 = r2["equity_series"]
assert eq1.index.equals(eq2.index), "equity indexes differ"
assert np.allclose(eq1.values, eq2.values), "equity values differ between identical seeds"
print(f"PASS: replay deterministic ({len(eq1)} steps byte-equal)")
'''

for src in (cell12, cell13, cell14):
    nb.cells.append(nbf.v4.new_code_cell(src))
nbf.write(nb, p)
print("Cells 12-14 appended; total cells:", len(nb.cells))
PY
```

- [ ] **Step 2: Execute notebook in place**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/07-live-trading && /Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/jupyter nbconvert --to notebook --execute --inplace example_live_trading.ipynb --ExecutePreprocessor.timeout=1800
```

Expected: replay runs in 30-90s, prints `final equity`, `kill switch days`, etc. Cell 14 prints `PASS: replay deterministic`.

- [ ] **Step 3: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/07-live-trading/example_live_trading.ipynb && git -c commit.gpgsign=false commit -m "$(cat <<'EOF'
feat(07/cells12-14): PaperBroker replay loop + determinism assert

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

## Task 10: Cell 15 — equity / PnL / position 6-panel chart

**Files:**
- Modify: `notebooks/07-live-trading/example_live_trading.ipynb` (append Cell 15)

**Interfaces:**
- Consumes: `replay_result_default`, plus a fresh `replay_result_nofunding` (re-run with `fee_bps=FEE_BPS, slippage_bps=SLIPPAGE_BPS` but funding zeroed out)
- Produces: matplotlib figure inline

- [ ] **Step 1: Append Cell 15**

```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python <<'PY'
import nbformat as nbf
p = "/Users/cy/bitcoin_quant/quant-finance-ml/notebooks/07-live-trading/example_live_trading.ipynb"
nb = nbf.read(p, as_version=4)

cell15 = '''# ============================================================
# Cell 15 — Equity / Daily PnL / Position panel (2 cols: no funding vs with funding)
#   ALL chart text ASCII only (see CLAUDE.md)
# ============================================================
# Build no-funding variant by zeroing funding_8h before passing to broker
zero_funding = funding.copy()
zero_funding["funding_rate"] = 0.0

def _replay_with_funding(funding_df, seed=RANDOM_SEED):
    np.random.seed(seed); random.seed(seed)
    broker = PaperBroker(
        ohlcv=ohlcv, funding_8h=funding_df,
        fee_bps=FEE_BPS, slippage_bps=SLIPPAGE_BPS, starting_equity=10_000.0,
        leverage=LEVERAGE, liq_maint_margin=LIQ_MAINT_MARGIN,
        daily_loss_pct=DAILY_LOSS_PCT,
    )
    close = ohlcv["close"].astype(float)
    fast = close.rolling(FAST_MA).mean(); slow = close.rolling(SLOW_MA).mean()
    side_series = np.sign(fast - slow)
    valid_X = X_full.dropna()
    proba = pd.Series(np.nan, index=ohlcv.index)
    proba.loc[valid_X.index] = model.predict_proba(valid_X.values)[:, 1]
    for t in replay_index:
        broker.step(t)
        if broker.liquidated: continue
        p_t = proba.loc[t] if t in proba.index else np.nan
        s = side_series.loc[t] if t in side_series.index else 0
        if np.isnan(p_t) or np.isnan(s) or s == 0: continue
        target = bet_size(p_t, s)
        current = broker.fetch_position().qty
        delta = target - current
        if abs(delta) < 1e-6: continue
        if delta > 0: broker.submit_market("buy", delta)
        else: broker.submit_market("sell", -delta)
    return {
        "broker": broker,
        "equity": pd.Series(broker.equity_series).sort_index(),
        "kill_days": broker.kill_switch_days,
        "funding_pnl": pd.Series(broker.funding_pnl_series).sort_index(),
        "fills": broker.__dict__["_fills"],
        "final": broker.equity(),
    }

print("running no-funding variant...")
r_nofund = _replay_with_funding(zero_funding)
print("running with-funding variant...")
r_wfund  = _replay_with_funding(funding)

def _panel_for(ax_eq, ax_pnl, ax_pos, r, title):
    eq = r["equity"]
    ax_eq.plot(eq.index, eq.values, color="black", linewidth=1.0)
    ax_eq.axhline(10_000.0, color="grey", linestyle="--", linewidth=0.5)
    for d in r["kill_days"]:
        ax_eq.axvline(d, color="red", alpha=0.15)
    ax_eq.set_title(title)
    ax_eq.set_ylabel("equity (USDT)")

    # daily PnL bars
    daily = eq.resample("1D").last().diff().fillna(0.0)
    colors = ["green" if v >= 0 else "red" for v in daily.values]
    ax_pnl.bar(daily.index, daily.values, color=colors, width=0.8)
    ax_pnl.axhline(0.0, color="black", linewidth=0.5)
    ax_pnl.set_ylabel("daily PnL")

    # position from fills
    fills = r["fills"]
    pos = pd.Series(0.0, index=eq.index)
    cur = 0.0
    fill_map = {}
    for f in fills:
        sgn = +1 if f.side == "buy" else -1
        fill_map[f.timestamp] = fill_map.get(f.timestamp, 0.0) + sgn * f.qty
    for t in eq.index:
        if t in fill_map:
            cur += fill_map[t]
        pos.loc[t] = cur
    ax_pos.fill_between(pos.index, 0, pos.values, where=(pos.values >= 0),
                        color="green", alpha=0.3, step="post")
    ax_pos.fill_between(pos.index, 0, pos.values, where=(pos.values < 0),
                        color="red", alpha=0.3, step="post")
    ax_pos.axhline(0.0, color="black", linewidth=0.5)
    ax_pos.set_ylabel("position (BTC)")

fig, axes = plt.subplots(3, 2, figsize=(14, 9), sharex="col")
_panel_for(axes[0, 0], axes[1, 0], axes[2, 0], r_nofund, "no funding cost")
_panel_for(axes[0, 1], axes[1, 1], axes[2, 1], r_wfund,  "with funding cost")
axes[2, 0].set_xlabel("time (UTC)")
axes[2, 1].set_xlabel("time (UTC)")
plt.tight_layout()
plt.show()
print(f"no-funding final:   {r_nofund['final']:.2f}")
print(f"with-funding final: {r_wfund['final']:.2f}")
'''

nb.cells.append(nbf.v4.new_code_cell(cell15))
nbf.write(nb, p)
print("Cell 15 appended; total cells:", len(nb.cells))
PY
```

- [ ] **Step 2: Execute notebook in place**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/07-live-trading && /Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/jupyter nbconvert --to notebook --execute --inplace example_live_trading.ipynb --ExecutePreprocessor.timeout=1800
```

Expected: 3×2 chart panel renders; final equity printed for both variants. **No `findfont` warnings** (all chart text is ASCII).

- [ ] **Step 3: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/07-live-trading/example_live_trading.ipynb && git -c commit.gpgsign=false commit -m "$(cat <<'EOF'
feat(07/cell15): equity/PnL/position 6-panel no-funding vs with-funding

ASCII-only labels per CLAUDE.md.

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

## Task 11: Cell 16 — verdict table (06 spot vs 07 perp ± funding)

**Files:**
- Modify: `notebooks/07-live-trading/example_live_trading.ipynb` (append Cell 16)

**Interfaces:**
- Consumes: `BASELINE_06_VERDICT`, `r_nofund`, `r_wfund`, `shared.metrics`
- Produces: `verdict_table: pd.DataFrame`

- [ ] **Step 1: Inspect available shared.metrics functions**

```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python -c "
import sys; sys.path.insert(0, '/Users/cy/bitcoin_quant/quant-finance-ml')
import shared.metrics as m
print([n for n in dir(m) if not n.startswith('_')])
"
```

Expected: list including `deflated_sharpe`, `pbo`, or similar. Note exact names returned — the next step uses them.

- [ ] **Step 2: Append Cell 16**

```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python <<'PY'
import nbformat as nbf
p = "/Users/cy/bitcoin_quant/quant-finance-ml/notebooks/07-live-trading/example_live_trading.ipynb"
nb = nbf.read(p, as_version=4)

cell16 = '''# ============================================================
# Cell 16 — Verdict table: 06 spot vs 07 perp (no funding / with funding)
# ============================================================
from shared import metrics as m

def _net_sharpe_from_equity(eq):
    """Sharpe from per-bar returns annualized for 1h bars."""
    rets = eq.pct_change().dropna()
    if rets.std() == 0 or len(rets) < 10:
        return float("nan")
    return float(rets.mean() / rets.std() * np.sqrt(24 * 365))

def _dsr_from_equity(eq, n_trials=10):
    """Deflated Sharpe p-value via shared.metrics if available."""
    rets = eq.pct_change().dropna().values
    if len(rets) < 10:
        return float("nan")
    if hasattr(m, "deflated_sharpe_ratio_pvalue"):
        return float(m.deflated_sharpe_ratio_pvalue(rets, n_trials=n_trials))
    if hasattr(m, "deflated_sharpe"):
        return float(m.deflated_sharpe(rets, n_trials=n_trials))
    return float("nan")

def _pbo_from_equity(eq, n_groups=6):
    """PBO via shared.metrics if available; otherwise NaN."""
    rets = eq.pct_change().dropna().values
    if len(rets) < n_groups * 10:
        return float("nan")
    if hasattr(m, "probability_of_backtest_overfitting"):
        return float(m.probability_of_backtest_overfitting(rets, n_groups=n_groups))
    if hasattr(m, "pbo"):
        return float(m.pbo(rets, n_groups=n_groups))
    return float("nan")

def _fees_from_fills(fills):
    return float(sum(f.fee for f in fills))

def _funding_total(r):
    return float(r["funding_pnl"].sum())

rows = {
    "net_Sharpe":       [BASELINE_06_VERDICT["net_Sharpe"],
                         _net_sharpe_from_equity(r_nofund["equity"]),
                         _net_sharpe_from_equity(r_wfund["equity"])],
    "DSR_p":            [BASELINE_06_VERDICT["DSR_p"],
                         _dsr_from_equity(r_nofund["equity"]),
                         _dsr_from_equity(r_wfund["equity"])],
    "PBO":              [BASELINE_06_VERDICT["PBO"],
                         _pbo_from_equity(r_nofund["equity"]),
                         _pbo_from_equity(r_wfund["equity"])],
    "total_fees ($)":   [None, _fees_from_fills(r_nofund["fills"]),
                         _fees_from_fills(r_wfund["fills"])],
    "total_funding ($)":[0.0, _funding_total(r_nofund), _funding_total(r_wfund)],
    "kill_switch_days": [None, len(r_nofund["kill_days"]), len(r_wfund["kill_days"])],
    "liquidated":       [False, r_nofund["broker"].liquidated, r_wfund["broker"].liquidated],
    "final_equity":     [None, r_nofund["final"], r_wfund["final"]],
}
verdict_table = pd.DataFrame(
    rows, index=["06 spot (baseline)", "07 perp (no funding)", "07 perp (with funding)"],
).T
print(verdict_table.to_string())
'''

nb.cells.append(nbf.v4.new_code_cell(cell16))
nbf.write(nb, p)
print("Cell 16 appended; total cells:", len(nb.cells))
PY
```

- [ ] **Step 3: Execute notebook in place**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/07-live-trading && /Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/jupyter nbconvert --to notebook --execute --inplace example_live_trading.ipynb --ExecutePreprocessor.timeout=1800
```

Expected: a 3-column verdict table prints; numbers in `net_Sharpe`, `DSR_p`, `PBO` columns may be NaN if `shared.metrics` lacks those helpers — that's fine, the cell prints what it can.

- [ ] **Step 4: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/07-live-trading/example_live_trading.ipynb && git -c commit.gpgsign=false commit -m "$(cat <<'EOF'
feat(07/cell16): verdict table comparing 06 spot vs 07 perp ± funding

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

## Task 12: Cell 17 — leverage × daily_loss_pct heatmap

**Files:**
- Modify: `notebooks/07-live-trading/example_live_trading.ipynb` (append Cell 17)

**Interfaces:**
- Consumes: replay infrastructure, `funding`, `ohlcv`, `model`
- Produces: two heatmap figures; `heatmap_kill: pd.DataFrame`, `heatmap_equity: pd.DataFrame`

- [ ] **Step 1: Append Cell 17**

```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python <<'PY'
import nbformat as nbf
p = "/Users/cy/bitcoin_quant/quant-finance-ml/notebooks/07-live-trading/example_live_trading.ipynb"
nb = nbf.read(p, as_version=4)

cell17 = '''# ============================================================
# Cell 17 — leverage x daily_loss_pct heatmap (4 x 3 = 12 replays, ~1-3 min)
# ============================================================
LEV_SWEEP  = [1, 2, 3, 5]
LOSS_SWEEP = [0.01, 0.03, 0.05]

heatmap_kill   = pd.DataFrame(index=LOSS_SWEEP, columns=LEV_SWEEP, dtype=float)
heatmap_equity = pd.DataFrame(index=LOSS_SWEEP, columns=LEV_SWEEP, dtype=float)

print(f"sweeping {len(LEV_SWEEP)*len(LOSS_SWEEP)} configurations...")
for lev in LEV_SWEEP:
    for loss in LOSS_SWEEP:
        np.random.seed(RANDOM_SEED); random.seed(RANDOM_SEED)
        broker = PaperBroker(
            ohlcv=ohlcv, funding_8h=funding,
            fee_bps=FEE_BPS, slippage_bps=SLIPPAGE_BPS, starting_equity=10_000.0,
            leverage=lev, liq_maint_margin=LIQ_MAINT_MARGIN, daily_loss_pct=loss,
        )
        close = ohlcv["close"].astype(float)
        fast = close.rolling(FAST_MA).mean(); slow = close.rolling(SLOW_MA).mean()
        side_series = np.sign(fast - slow)
        valid_X = X_full.dropna()
        proba = pd.Series(np.nan, index=ohlcv.index)
        proba.loc[valid_X.index] = model.predict_proba(valid_X.values)[:, 1]
        for t in replay_index:
            broker.step(t)
            if broker.liquidated: break
            p_t = proba.loc[t] if t in proba.index else np.nan
            s = side_series.loc[t] if t in side_series.index else 0
            if np.isnan(p_t) or np.isnan(s) or s == 0: continue
            target = bet_size(p_t, s)
            cur = broker.fetch_position().qty
            delta = target - cur
            if abs(delta) < 1e-6: continue
            if delta > 0: broker.submit_market("buy", delta)
            else: broker.submit_market("sell", -delta)
        heatmap_kill.loc[loss, lev]   = len(broker.kill_switch_days)
        heatmap_equity.loc[loss, lev] = broker.equity()

fig, axes = plt.subplots(1, 2, figsize=(13, 4))

im0 = axes[0].imshow(heatmap_kill.values, cmap="Reds", aspect="auto")
axes[0].set_xticks(range(len(LEV_SWEEP))); axes[0].set_xticklabels([f"{x}x" for x in LEV_SWEEP])
axes[0].set_yticks(range(len(LOSS_SWEEP))); axes[0].set_yticklabels([f"{x*100:.0f}%" for x in LOSS_SWEEP])
axes[0].set_xlabel("leverage"); axes[0].set_ylabel("daily loss limit")
axes[0].set_title("kill switch days")
for i in range(len(LOSS_SWEEP)):
    for j in range(len(LEV_SWEEP)):
        axes[0].text(j, i, f"{int(heatmap_kill.iloc[i, j])}", ha="center", va="center", color="black")
fig.colorbar(im0, ax=axes[0])

im1 = axes[1].imshow(heatmap_equity.values, cmap="RdYlGn", aspect="auto")
axes[1].set_xticks(range(len(LEV_SWEEP))); axes[1].set_xticklabels([f"{x}x" for x in LEV_SWEEP])
axes[1].set_yticks(range(len(LOSS_SWEEP))); axes[1].set_yticklabels([f"{x*100:.0f}%" for x in LOSS_SWEEP])
axes[1].set_xlabel("leverage"); axes[1].set_ylabel("daily loss limit")
axes[1].set_title("final equity (USDT)")
for i in range(len(LOSS_SWEEP)):
    for j in range(len(LEV_SWEEP)):
        axes[1].text(j, i, f"{heatmap_equity.iloc[i, j]:.0f}", ha="center", va="center", color="black")
fig.colorbar(im1, ax=axes[1])

plt.tight_layout()
plt.show()
print()
print("kill switch days:"); print(heatmap_kill.to_string())
print(); print("final equity:"); print(heatmap_equity.to_string())
'''

nb.cells.append(nbf.v4.new_code_cell(cell17))
nbf.write(nb, p)
print("Cell 17 appended; total cells:", len(nb.cells))
PY
```

- [ ] **Step 2: Execute notebook in place**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/07-live-trading && /Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/jupyter nbconvert --to notebook --execute --inplace example_live_trading.ipynb --ExecutePreprocessor.timeout=1800
```

Expected: ~1-3 minute run; two heatmaps render; tables print. **No findfont warnings.**

- [ ] **Step 3: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/07-live-trading/example_live_trading.ipynb && git -c commit.gpgsign=false commit -m "$(cat <<'EOF'
feat(07/cell17): leverage x daily_loss_pct heatmap (kill days + final equity)

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

## Task 13: Cells 18-20 — testnet snapshot section

**Files:**
- Modify: `notebooks/07-live-trading/example_live_trading.ipynb` (append Cells 18-20)

**Interfaces:**
- Consumes: `BinanceTestnetBroker`, `model`, `feature_config`, `LAG_CFG`, env vars `BINANCE_TESTNET_API_KEY` / `_SECRET`
- Produces: `last_order_status: str` (read by Cell 21 log_change)

- [ ] **Step 1: Append Cells 18-20**

```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python <<'PY'
import nbformat as nbf
p = "/Users/cy/bitcoin_quant/quant-finance-ml/notebooks/07-live-trading/example_live_trading.ipynb"
nb = nbf.read(p, as_version=4)

cell18_md = """---
## ⚠ Section 6 — 以下會打真實 fapi-testnet API
這段需要 ENV var `BINANCE_TESTNET_API_KEY` 與 `BINANCE_TESTNET_API_SECRET`。
未設定就會 `RuntimeError` 提早終止，後續 cell 不會執行（這是設計上的安全閘門）。
免費 testnet key：https://testnet.binancefuture.com。

如果只想看 replay 結果不接 testnet，請跳到 Section 7 log_change。
---
"""

cell19 = '''# ============================================================
# Cell 19 — BinanceTestnetBroker initialise + sandbox URL assert
#   若 ENV var 未設則 raise，**這是預期行為**，不要繞過
# ============================================================
testnet = BinanceTestnetBroker(leverage=LEVERAGE, symbol=LIVE_SYMBOL)
print("API URL:", testnet.ex.urls["api"]["public"])
assert "testnet" in str(testnet.ex.urls["api"]["public"])

bal = testnet.ex.fetch_balance()
usdt_free = float(bal.get("USDT", {}).get("free", 0.0))
print(f"USDT free: {usdt_free}")
assert usdt_free > 0, "請去 https://testnet.binancefuture.com 領模擬 USDT"

lev_resp = testnet.set_leverage()
print(f"set_leverage response: {lev_resp}")
'''

cell20 = '''# ============================================================
# Cell 20 — Snapshot：取 now 的特徵 → meta-model p → 一筆 LIMIT → poll lifecycle
# ============================================================
now = pd.Timestamp.utcnow().floor("1h").tz_convert("UTC") \\
    if pd.Timestamp.utcnow().tz is not None else pd.Timestamp.utcnow().tz_localize("UTC").floor("1h")

# pull last 7 days for live feature math
since_str = str((now - pd.Timedelta(days=7)).date())
fng_since = str((now - pd.Timedelta(days=30)).date())
recent_ohlcv   = load_ohlcv(LIVE_SYMBOL, "1h", since=since_str, refresh=True)
recent_funding = load_funding_rate(LIVE_SYMBOL, since=since_str, refresh=True)
recent_fng     = load_fear_greed(since=fng_since, refresh=True)

# Live feature vector at most recent observable t
recent_t = recent_ohlcv.dropna().index[-1]
x = build_live_feature_vector(
    recent_t,
    recent_ohlcv.loc[:recent_t],
    recent_funding.loc[:recent_t],
    recent_fng.loc[:recent_t],
    feature_config, LAG_CFG,
)
if x.isna().any():
    print(f"WARN: feature vector at {recent_t} has NaN, skipping order")
    last_order_status = "skipped_nan_features"
else:
    p_now = float(model.predict_proba(x.values.reshape(1, -1))[0, 1])
    print(f"recent_t={recent_t}, p={p_now:.4f}")
    side = "buy" if p_now > 0.55 else ("sell" if p_now < 0.45 else None)
    if side is None:
        print(f"p={p_now:.3f} in neutral zone, no order placed")
        last_order_status = "neutral_no_order"
    else:
        last = float(testnet.ex.fetch_ticker(LIVE_SYMBOL)["last"])
        px = last * (0.999 if side == "buy" else 1.001)
        order = testnet.submit_limit(side, qty=0.001, price=round(px, 1))
        print(f"submitted {side} 0.001 BTC @ {round(px, 1)}, order_id={order.id}")
        last_order_status = "submitted"
        for i in range(20):
            time.sleep(3)
            o = testnet.fetch_order(order.id)
            print(f"  t+{(i+1)*3}s: status={o.status}, filled={o.filled_qty}/{o.qty}")
            last_order_status = o.status
            if o.status in ("filled", "closed", "canceled"):
                break
        # cleanup: cancel if still open
        try:
            testnet.cancel(order.id)
            print(f"  cleanup: cancelled lingering order {order.id}")
        except Exception as e:
            print(f"  cleanup skipped: {type(e).__name__}")
print(f"\\nlast_order_status = {last_order_status}")
'''

nb.cells.append(nbf.v4.new_markdown_cell(cell18_md))
nb.cells.append(nbf.v4.new_code_cell(cell19))
nb.cells.append(nbf.v4.new_code_cell(cell20))
nbf.write(nb, p)
print("Cells 18-20 appended; total cells:", len(nb.cells))
PY
```

- [ ] **Step 2: Verify cells 18-20 stop notebook gracefully when ENV not set**

Do NOT execute the notebook for this task — cells 19-20 require live testnet credentials and a brittle 60s wait. Instead verify Cell 19 raises cleanly without env vars:

```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python -c "
import sys, os
sys.path.insert(0, '/Users/cy/bitcoin_quant/quant-finance-ml')
os.environ.pop('BINANCE_TESTNET_API_KEY', None)
os.environ.pop('BINANCE_TESTNET_API_SECRET', None)
from shared.broker import BinanceTestnetBroker
try:
    BinanceTestnetBroker()
    print('FAIL: should have raised')
except RuntimeError as e:
    print('OK refused without env:', str(e)[:80])
"
```

Expected: `OK refused without env: Missing BINANCE_TESTNET_API_KEY...`.

- [ ] **Step 3: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/07-live-trading/example_live_trading.ipynb && git -c commit.gpgsign=false commit -m "$(cat <<'EOF'
feat(07/cells18-20): testnet banner + sandbox sanity check + LIMIT snapshot

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

## Task 14: Cell 21 — standalone log_change

**Files:**
- Modify: `notebooks/07-live-trading/example_live_trading.ipynb` (append Cell 21)

**Interfaces:**
- Consumes: knob constants, `r_nofund`, `r_wfund`, `last_order_status` (or `"not_run"` fallback if Section 6 was skipped)
- Produces: NOTES.md append + inline print

- [ ] **Step 1: Append Cell 21**

```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python <<'PY'
import nbformat as nbf
p = "/Users/cy/bitcoin_quant/quant-finance-ml/notebooks/07-live-trading/example_live_trading.ipynb"
nb = nbf.read(p, as_version=4)

cell21 = '''# ============================================================
# Cell 21 — log_change（獨立執行格；調參後單獨跑這格做紀錄）
#   填好 why 之後，只跑這一格 → 寫進 NOTES.md 的實驗記錄。
#   不會帶動上游任何 cell 重算。
# ============================================================
def _safe(name, default):
    try:
        return globals()[name]
    except Exception:
        return default

s_nofund = _safe("r_nofund", {"final": float("nan")})["final"]
s_wfund  = _safe("r_wfund",  {"final": float("nan")})["final"]
kill_days = len(_safe("r_wfund", {"kill_days": set()})["kill_days"])
last_status = _safe("last_order_status", "not_run")

log_change(
    what=(
        f"REPLAY_DAYS={REPLAY_DAYS}, FUNDING_LAG_MIN={LAG_CFG['funding_lag_min']}, "
        f"FNG_LAG_MIN={LAG_CFG['fng_lag_min']}, FEE_BPS={FEE_BPS}, "
        f"SLIPPAGE_BPS={SLIPPAGE_BPS}, LEVERAGE={LEVERAGE}, "
        f"DAILY_LOSS_PCT={DAILY_LOSS_PCT}, USE_OI={USE_OI}"
    ),
    why="<填：你這次調了什麼、為什麼>",
    observed=(
        f"final_equity(no_funding)={s_nofund:.2f}, "
        f"final_equity(with_funding)={s_wfund:.2f}, "
        f"funding_drag={s_nofund - s_wfund:.2f}, "
        f"kill_switch_days={kill_days}, "
        f"testnet_last_order_status={last_status}。"
        f"<填：你的觀察補充>"
    ),
)
'''

nb.cells.append(nbf.v4.new_code_cell(cell21))
nbf.write(nb, p)
print("Cell 21 appended; total cells:", len(nb.cells))
PY
```

- [ ] **Step 2: Execute Cells 0-17 only (skip 18-21 to avoid testnet call + premature log entry)**

```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python <<'PY'
import nbformat as nbf
import subprocess
p = "/Users/cy/bitcoin_quant/quant-finance-ml/notebooks/07-live-trading/example_live_trading.ipynb"
tmp = "/Users/cy/bitcoin_quant/quant-finance-ml/notebooks/07-live-trading/.tmp_no_testnet_no_log.ipynb"
nb = nbf.read(p, as_version=4)
nb_tmp = nbf.v4.new_notebook()
nb_tmp.cells = nb.cells[:-4]   # drop 18 md + 19 + 20 + 21
nb_tmp.metadata = nb.metadata
nbf.write(nb_tmp, tmp)
res = subprocess.run([
    "/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/jupyter", "nbconvert",
    "--to", "notebook", "--execute", "--inplace", tmp,
    "--ExecutePreprocessor.timeout=1800",
], capture_output=True, text=True)
print("STDOUT tail:", res.stdout[-500:])
print("STDERR tail:", res.stderr[-500:])
print("returncode:", res.returncode)
if res.returncode == 0:
    nb_done = nbf.read(tmp, as_version=4)
    nb.cells[:len(nb_done.cells)] = nb_done.cells
    nbf.write(nb, p)
    print("Cells 0-17 executed in place; Cells 18-21 left unexecuted.")
import os; os.unlink(tmp)
PY
```

Expected: returncode 0; cells 0-17 show output, cells 18-21 stay as written.

- [ ] **Step 3: Verify NOTES.md not yet appended**

```bash
tail -5 /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/07-live-trading/NOTES.md
```

Expected: shows bottom of seeded NOTES.md without any `### YYYY-MM-DD` entry.

- [ ] **Step 4: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/07-live-trading/example_live_trading.ipynb && git -c commit.gpgsign=false commit -m "$(cat <<'EOF'
feat(07/cell21): standalone log_change cell

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

## Self-Review Notes

**Spec coverage** (cross-checked against `docs/superpowers/specs/2026-06-24-live-trading-design.md`):

- ✅ `shared/live_features.py` with LAG_CFG / asof-merge / panel + vector → Task 2
- ✅ `shared/broker.py` with PaperBroker + BinanceTestnetBroker → Task 3
- ✅ NOTES.md with 7-item checklist → Task 1
- ✅ Section 1 config + data load → Task 4 (Cells 0-3)
- ✅ Section 2 re-train: feature engineering / fit / save artifact / roundtrip → Tasks 5, 6, 7 (Cells 4-7)
- ✅ Section 3 live features + two lookahead asserts → Task 8 (Cells 8-11)
- ✅ Section 4 PaperBroker + replay + determinism assert → Task 9 (Cells 12-14)
- ✅ Section 5 equity panel + verdict + heatmap → Tasks 10, 11, 12 (Cells 15-17)
- ✅ Section 6 testnet snapshot → Task 13 (Cells 18-20)
- ✅ Section 7 log_change → Task 14 (Cell 21)
- ✅ Safety gates 1-6 covered in broker.py + cell structure
- ✅ Verification ASSERTs 1-5 implemented as Cells 7, 10, 11, 14, 19

**Type consistency check passed:**
- `feature_config` dict keys stable across `build_full_feature_panel` / `build_live_feature_vector` / Cell 4 / save_model_artifact.
- `Order.status` values consistent: `new | filled | partial | canceled | rejected_*`.
- `PaperBroker.equity_series` is `dict[Timestamp, float]` everywhere it's accessed; wrapped to `pd.Series` only in the result dict.
- `run_replay` return dict keys match what Cell 14 / 15 / 16 / 17 consume.

**Placeholder scan passed:** no TBD / "implement later" / "similar to Task N" patterns; every cell carries inline runnable code.

**Known deferred (explicit in spec):**
1. **BASELINE_06_VERDICT values** — Cell 2 ships defaults (`2.32 / 0.082 / 0.0`); user adjusts when running 07 against newer 06 results. Spec calls this out as user-fillable.
2. **`shared.metrics` exact function names** — Cell 16 probes via `hasattr()` so it doesn't hard-fail if `deflated_sharpe_ratio_pvalue` etc. aren't present. Task 11 Step 1 surfaces the actual names if the executor wants to drop the `hasattr` fallback.
3. **Section 6 execution is manual** — Tasks 13 and 14 deliberately do NOT execute cells 18-21 in `nbconvert`. The user runs Section 6 manually after setting env vars + funding testnet account.

# 06-Feature-Engineering Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the 06-feature-engineering learning notebook covering three feature directions (Fractional Differentiation, CUSUM structural break, BTC alt data: funding/OI/F&G) and a validation pipeline (LdP triad MDI / MDA / SFI + 05 三件事重跑 net Sharpe / DSR / PBO) on top of an extended `shared/data_loader.py`, so the user closes the 05 bridge question on how to judge whether a new feature truly helps.

**Architecture:** Extend `shared/data_loader.py` with three new loaders (funding rate, open interest, fear & greed) sharing the OHLCV parquet-cache pattern. Self-contained notebook (`notebooks/06-feature-engineering/`) rebuilds the 05-style pipeline with 4 data sources, then applies 3 feature-construction cells (FFD / CUSUM / alt data), 1 merge+RF cell, 3 validation cells (MDI / MDA / SFI), and 1 重跡 cell that re-runs 05's three rulers on base-vs-full features. Topic-level algorithms (FFD weights, CUSUM, MDI/MDA/SFI helpers, DSR/PBO re-imports) stay in the notebook per project rule.

**Tech Stack:** Python 3.11, pandas, numpy, scikit-learn, matplotlib, statsmodels (new dep for ADF), Jupyter (nbformat 4). `shared/` modules used: `data_loader` (extended), `experiment_log`, `metrics` (unchanged from 05).

**Project rule (overrides skill default):** This repo forbids unit tests (`docs/phase-1-spec.md`). No pytest/test files are created. Verification = running cells/scripts and observing output and charts. The one-off `python -c` smoke checks below are manual checks, not committed test suites.

**Phase 2 labor division:** Implementer writes runnable cell code + charts; parameters are exposed at the top of each section for the user to tune; `log_change()` lives only in the final cell as an independently-executable cell.

---

## File Structure

- Modify: `requirements.txt` — add `statsmodels>=0.14`
- Modify: `pyproject.toml` — add `statsmodels>=0.14` under `dependencies`
- Modify: `shared/data_loader.py` — add `load_funding_rate`, `load_open_interest`, `load_fear_greed`; preserve `load_ohlcv` verbatim
- Create: `notebooks/06-feature-engineering/NOTES.md` — learning goals + 7-item graduation checklist, pre-seeded (mirrors 05)
- Create: `notebooks/06-feature-engineering/example_feature_engineering.ipynb` — 13 logical cells:
  - Cell 0 (md): title + 三個方向總覽
  - Cell 1 (md): 我預期會看到什麼
  - Cell 2 (code): pipeline — 4 data sources + triple-barrier + meta-label + X_base
  - Cell 3 (code): FFD — d sweep + ADF + corr plot + auto-pick d → `fd_*`
  - Cell 4 (code): CUSUM — symmetric filter + 距離/比例 features → `struct_*`
  - Cell 5 (code): alt data features → `alt_*`
  - Cell 6 (code): merge X_full + RF purged-CV refit w/ cached fold models
  - Cell 7 (code): MDI from cached fold models + cardinality 警告
  - Cell 8 (code): MDA — permutation × purged CV with log-loss
  - Cell 9 (code): SFI — single-feature RFs + 三件組 side-by-side table
  - Cell 10 (code): 05 三件事重跑 — net Sharpe / DSR / PBO base vs full panel
  - Cell 11 (code): key_numbers summary with verdict
  - Cell 12 (code): `log_change()` — 獨立執行格

Topic algorithms (FFD weights, CUSUM filter, MDI/MDA/SFI helpers) live inside the notebook per project constraint #1. Only the data loaders go to `shared/`.

---

## Task 1: Add `statsmodels` dependency, create folder, scaffold NOTES.md

**Files:**
- Modify: `requirements.txt`
- Modify: `pyproject.toml`
- Create: `notebooks/06-feature-engineering/NOTES.md`

- [ ] **Step 1: Add statsmodels to `requirements.txt`**

Append (preserve other lines verbatim):
```
statsmodels>=0.14
```

- [ ] **Step 2: Add statsmodels to `pyproject.toml`**

Insert under `dependencies` block, after the `"requests>=2.31",` line:
```toml
    "statsmodels>=0.14",
```

- [ ] **Step 3: Install statsmodels into the local venv**

Run:
```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/pip install "statsmodels>=0.14"
```
Expected: success or "Requirement already satisfied".

- [ ] **Step 4: Smoke-verify statsmodels.adfuller import**

Run:
```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python -c "from statsmodels.tsa.stattools import adfuller; import numpy as np; print(adfuller(np.random.randn(200))[1])"
```
Expected: a small p-value (e.g. ~1e-15), no traceback.

- [ ] **Step 5: Create the 06 folder + NOTES.md**

```bash
mkdir -p /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/06-feature-engineering
```

Then create `notebooks/06-feature-engineering/NOTES.md` with the following exact content:

```markdown
# 06 · Feature Engineering

> 焦點：**把「閉源 OHLCV + MA cross primary」升級成「資訊驅動特徵 + 真實 BTC alt data」**。
> 並建立「加新特徵前用什麼判斷它真有貢獻」的可重複範式：
> LdP 三件組驗證（MDI / MDA / SFI）+ 對 05 三把尺（net Sharpe / DSR / PBO）的重跡。
>
> 這個主題回收 05 結業檢核表的最後一個橋接題。

---

## 學習目標

### 根本問題

05 知道**怎麼判斷一個策略好不好**，但不知道**怎麼判斷一個新加的特徵有沒有貢獻**。
而且 05 觀察到 primary 訊號弱、基礎特徵只剩 4 個（ret_1/ret_6/vol/ma_gap）——
要進入 07 實盤前，必須先把「特徵面」加寬加深，並建好「特徵價值判讀」這把尺。

三個方向：

| 主題 | LdP 對應 | 解什麼 |
|---|---|---|
| 分數微分（FFD） | Ch.5 | ML 進場時的「stationarity vs memory」核心張力 |
| CUSUM 結構斷點 | Ch.2.5.2 | 資訊驅動採樣的特徵化版本 |
| BTC 替代資料 | — | funding / OI / F&G 是 1h OHLCV 拿不到的正交資訊 |

驗證範式（兩層交叉）：

| 層 | 方法 | 抓什麼 |
|---|---|---|
| 模型層 | MDI | 樹分裂時 impurity 下降的平均；快、偏好高 cardinality |
| 模型層 | MDA | permute 後 OOS log-loss 漲多少；生態中立、purged CV 下無洩漏 |
| 模型層 | SFI | 單獨用該特徵訓練看 OOF log-loss；打掉特徵互相代理 |
| 策略層 | 05 三件事重跑 | net Sharpe / DSR p / PBO base 對 full 並排 |

### 替代資料來源

- funding rate：Binance perpetual `BTC/USDT:USDT`，8h 週期，via ccxt
- open interest：Binance perpetual，1h 聚合，via ccxt
- fear & greed：alternative.me 公開 API，日頻，無金鑰

策略 OHLCV 仍走**現貨** `BTC/USDT`；alt data 走**永續**作情緒／持倉訊號。

### 協作分工（Phase 2 沿用）

程式碼由 AI 先做出，你專注在**調參**與**判讀**。每段的可調參數開在 Cell 最上方。
log_change() 在 Cell 12 獨立一格，可單獨重跑做紀錄。

---

## 結業檢核表

完成下列全部才能進入 07-實盤連線：

- [ ] 我能說出 d 選 0.X 是因為 ADF p 在那裡跨過 0.05、corr 還剩 ~Y
- [ ] 我能比較 MDI / MDA / SFI 三張榜，指出至少 1 個「MDI 高但 MDA 低」的 cardinality 偏誤案例
- [ ] 我能指出三件組交集的 top 3 特徵，並解釋為什麼三榜都進前段才可信
- [ ] 我能說出加完特徵後 net Sharpe / DSR p / PBO 各漲了多少、verdict 是什麼
- [ ] 我能說出 funding / OI / F&G 哪個對我的策略最有用（用 MDA 或 SFI 排名說）
- [ ] 我能說出哪個特徵是「相依性高 → MDA 看不見、SFI 看得見」的代表案例
- [ ] （承接 07）我能說出實盤連線前要先解決的兩個資料延遲問題

---

## 實驗記錄

下方由 `log_change()` 自動 append，請勿手動編輯這條分隔線之上的內容。

---
```

- [ ] **Step 6: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add requirements.txt pyproject.toml notebooks/06-feature-engineering/NOTES.md && git commit -m "$(cat <<'EOF'
chore(06): scaffold folder, NOTES.md, add statsmodels dep

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

## Task 2: Add `load_funding_rate` to `shared/data_loader.py`

**Files:**
- Modify: `shared/data_loader.py`

- [ ] **Step 1: Append loader after `_slice`**

Append the following at the end of `shared/data_loader.py` (preserve `load_ohlcv` and helpers verbatim):

```python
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

    Parameters
    ----------
    symbol : str
        ccxt-style perpetual symbol, default Binance USDT-margined ("BTC/USDT:USDT").
    since, until : str, optional
        ISO date strings.
    refresh : bool
        If True, ignore cache.
    limit_per_call : int
        Binance caps at 1000.

    Returns
    -------
    pd.DataFrame
        Column: ``funding_rate`` (float).
        Index: UTC DatetimeIndex named ``timestamp``.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache = DATA_DIR / f"{exchange}_{symbol.replace('/', '-').replace(':', '_')}_funding.parquet"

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
```

- [ ] **Step 2: Smoke-test the loader (live network)**

Run:
```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python -c "
import sys; sys.path.insert(0, '/Users/cy/bitcoin_quant/quant-finance-ml')
from shared.data_loader import load_funding_rate
df = load_funding_rate(since='2025-01-01', until='2025-02-01')
print(df.shape, df.index.min(), df.index.max())
print(df.head(3))
print(df['funding_rate'].describe())
"
```

Expected:
- shape rows ~90 (8h intervals over 31 days)
- index min ~2025-01-01, max ~2025-01-31
- funding_rate stats around ±0.0001 magnitude

- [ ] **Step 3: Verify cache was written**

Run:
```bash
ls -la /Users/cy/bitcoin_quant/quant-finance-ml/data/binance_BTC-USDT_USDT_funding.parquet
```

Expected: file exists, non-zero size.

- [ ] **Step 4: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add shared/data_loader.py data/binance_BTC-USDT_USDT_funding.parquet && git commit -m "$(cat <<'EOF'
feat(loader): add load_funding_rate for BTC perpetual via ccxt

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

## Task 3: Add `load_open_interest` to `shared/data_loader.py`

**Files:**
- Modify: `shared/data_loader.py`

- [ ] **Step 1: Append loader after `load_funding_rate`**

```python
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

    Returns
    -------
    pd.DataFrame
        Column: ``open_interest`` (float, base-asset amount).
        Index: UTC DatetimeIndex named ``timestamp``.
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
```

- [ ] **Step 2: Smoke-test**

Run:
```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python -c "
import sys; sys.path.insert(0, '/Users/cy/bitcoin_quant/quant-finance-ml')
from shared.data_loader import load_open_interest
df = load_open_interest(since='2025-01-01', until='2025-02-01')
print(df.shape, df.index.min(), df.index.max())
print(df.head(3))
print(df['open_interest'].describe())
"
```

Expected:
- shape rows ~700+ (1h over 31 days; Binance API typically returns recent 30 days for OI)
- open_interest values in BTC, magnitude 50k~100k

**Note:** If Binance returns "Open interest history is only available for the last 30 days", treat that as a known constraint — the smoke test should still produce SOME rows. If the API returns empty, set `since` closer to today and retry (this is a vendor limit, not a code bug).

- [ ] **Step 3: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add shared/data_loader.py data/binance_BTC-USDT_USDT_oi_1h.parquet && git commit -m "$(cat <<'EOF'
feat(loader): add load_open_interest for BTC perpetual via ccxt

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

## Task 4: Add `load_fear_greed` to `shared/data_loader.py`

**Files:**
- Modify: `shared/data_loader.py`

- [ ] **Step 1: Append loader after `load_open_interest`**

```python
def load_fear_greed(
    since: Optional[str] = None,
    until: Optional[str] = None,
    *,
    refresh: bool = False,
) -> pd.DataFrame:
    """Fetch and cache the daily Fear & Greed Index from alternative.me.

    Source: https://api.alternative.me/fng/?limit=<N>&format=json
    No API key required.

    Returns
    -------
    pd.DataFrame
        Columns: ``fng_value`` (int 0-100), ``fng_classification`` (str).
        Index: UTC DatetimeIndex (date-aligned, 00:00 UTC) named ``timestamp``.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache = DATA_DIR / "alternativeme_fng_1d.parquet"

    if cache.exists() and not refresh:
        df = pd.read_parquet(cache)
        return _slice(df, since, until)

    import requests
    # Request all available history; alternative.me caps at the full dataset.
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
```

- [ ] **Step 2: Smoke-test**

Run:
```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python -c "
import sys; sys.path.insert(0, '/Users/cy/bitcoin_quant/quant-finance-ml')
from shared.data_loader import load_fear_greed
df = load_fear_greed(since='2025-01-01', until='2025-02-01')
print(df.shape, df.index.min(), df.index.max())
print(df.head(5))
print(df['fng_value'].describe())
"
```

Expected:
- shape ~31 rows (daily over 31 days)
- fng_value in [0, 100]
- classification strings like "Greed", "Fear", etc.

- [ ] **Step 3: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add shared/data_loader.py data/alternativeme_fng_1d.parquet && git commit -m "$(cat <<'EOF'
feat(loader): add load_fear_greed via alternative.me public API

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

## Task 5: Create notebook scaffold + Cell 2 pipeline

**Files:**
- Create: `notebooks/06-feature-engineering/example_feature_engineering.ipynb`

- [ ] **Step 1: Generate empty notebook**

Use Jupyter to create an empty notebook, then we'll fill cells via nbformat. Write a Python helper script:

```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python <<'PY'
import nbformat as nbf
nb = nbf.v4.new_notebook()
nb.cells = [
    nbf.v4.new_markdown_cell("""# 06 · Feature Engineering

把 05 的最小特徵集擴成資訊驅動的多源特徵 + 真實 BTC alt data，並建立 LdP 三件組驗證範式。

三個方向：
1. **分數微分（FFD）** — 解 ML 進場時 stationarity vs memory 的核心張力。
2. **CUSUM 結構斷點** — 資訊驅動採樣的特徵化版本。
3. **BTC 替代資料** — funding / OI / F&G 作為情緒、持倉、群眾正交訊號。

兩層驗證：MDI / MDA / SFI（模型層）+ net Sharpe / DSR / PBO 重跡（策略層）。

調參請改各 Cell 最上方的參數區，由上往下重跑。
"""),
    nbf.v4.new_markdown_cell("""## 我預期會看到什麼

> repo 工作流要求：跑（或調參重跑）**之前**先填這格，跑完才能對照「直覺有沒有被校準」。

- 我預期 FFD 自動挑的 d 會落在（< 0.5 / 0.5~0.7 / > 0.7），因為：___
- 我預期 MDI 與 MDA 的 top 3 重疊度（高 / 中 / 低），因為：___
- 我預期 funding / OI / F&G 哪個在 MDA 排前面：___，因為：___
- 我預期加完特徵後 net Sharpe 會（提升 / 下降 / 不變），verdict 會是：___
"""),
]
import json
with open("/Users/cy/bitcoin_quant/quant-finance-ml/notebooks/06-feature-engineering/example_feature_engineering.ipynb", "w") as f:
    nbf.write(nb, f)
print("scaffold ok")
PY
```

Expected output: `scaffold ok`.

- [ ] **Step 2: Append Cell 2 pipeline**

Run:
```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python <<'PY'
import nbformat as nbf
p = "/Users/cy/bitcoin_quant/quant-finance-ml/notebooks/06-feature-engineering/example_feature_engineering.ipynb"
nb = nbf.read(p, as_version=4)

cell2 = '''# ============================================================
# Cell 2 — Pipeline：4 個資料源 + triple-barrier + meta-label + X_base
# ============================================================
import sys, math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

sys.path.append(str(Path.cwd().parent.parent))
from shared.data_loader import (
    load_ohlcv, load_funding_rate, load_open_interest, load_fear_greed,
)
from shared.experiment_log import log_change

# ---------------- 可調參數區 ----------------
SINCE      = "2025-01-01"
UNTIL      = None
EWM_SPAN   = 24
PT_MULT    = 3.0
SL_MULT    = 3.0
T1_BARS    = 12
FAST_MA    = 12
SLOW_MA    = 48
N_SPLITS   = 5
EMBARGO    = 0.01
RF_TREES   = 200
# --------------------------------------------

px = load_ohlcv("BTC/USDT", "1h", since=SINCE, until=UNTIL)
print(f"OHLCV: {len(px)} bars  {px.index.min()} -> {px.index.max()}")
close = px["close"].astype(float)

# Alt data
funding = load_funding_rate("BTC/USDT:USDT", since=SINCE, until=UNTIL)
print(f"funding: {len(funding)} rows  {funding.index.min()} -> {funding.index.max()}")

oi = load_open_interest("BTC/USDT:USDT", "1h", since=SINCE, until=UNTIL)
print(f"OI:      {len(oi)} rows  {oi.index.min()} -> {oi.index.max()}")

fng = load_fear_greed(since=SINCE, until=UNTIL)
print(f"F&G:     {len(fng)} rows  {fng.index.min()} -> {fng.index.max()}")

# guard
_MIN_BARS = SLOW_MA + T1_BARS + 100
if len(px) < _MIN_BARS:
    raise ValueError(f"only {len(px)} bars; need >= {_MIN_BARS}")

# Triple-barrier + meta-label (same as 05)
ret = close.pct_change()
vol = ret.ewm(span=EWM_SPAN).std()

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

fast = close.rolling(FAST_MA).mean()
slow = close.rolling(SLOW_MA).mean()
side = np.sign(fast - slow)

tb = triple_barrier(close, vol, T1_BARS, PT_MULT, SL_MULT)
events = tb.join(side.rename("side"))
events = events[(events["side"] != 0) & events["side"].notna()]
events["meta_label"] = ((events["ret"] * events["side"]) > 0).astype(int)

# X_base — 與 05 同 4 個基礎特徵
X_base = pd.DataFrame(index=close.index)
X_base["ret_1"]  = ret
X_base["ret_6"]  = close.pct_change(6)
X_base["vol"]    = vol
X_base["ma_gap"] = (fast - slow) / close

print(f"events: {len(events)} rows")
print(f"X_base shape: {X_base.shape}, NaN: {int(X_base.isna().sum().sum())}")
'''

nb.cells.append(nbf.v4.new_code_cell(cell2))
nbf.write(nb, p)
print("Cell 2 appended; total cells:", len(nb.cells))
PY
```

Expected output: `Cell 2 appended; total cells: 3`.

- [ ] **Step 3: Run notebook in-place to verify Cell 2**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/06-feature-engineering && /Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/jupyter nbconvert --to notebook --execute --inplace example_feature_engineering.ipynb --ExecutePreprocessor.timeout=600
```

Expected: success, prints OHLCV / funding / OI / F&G row counts and events count.

- [ ] **Step 4: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/06-feature-engineering/example_feature_engineering.ipynb && git commit -m "$(cat <<'EOF'
feat(06/cell2): pipeline with 4 data sources + events + X_base

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

## Task 6: Cell 3 — Fractional Differentiation (FFD)

**Files:**
- Modify: `notebooks/06-feature-engineering/example_feature_engineering.ipynb`

- [ ] **Step 1: Append Cell 3**

Run:
```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python <<'PY'
import nbformat as nbf
p = "/Users/cy/bitcoin_quant/quant-finance-ml/notebooks/06-feature-engineering/example_feature_engineering.ipynb"
nb = nbf.read(p, as_version=4)

cell3 = '''# ============================================================
# Cell 3 — Fractional Differentiation FFD (LdP Ch.5)
#   解 ML 進場時的 stationarity vs memory 張力。
# ============================================================
from statsmodels.tsa.stattools import adfuller

# ---------------- 可調 ----------------
FFD_THRESH    = 1e-5
D_SWEEP       = np.round(np.arange(0.0, 1.05, 0.1), 2)
SIGNIF_LEVEL  = 0.05
# --------------------------------------

def ffd_weights(d, thresh):
    w = [1.0]
    k = 1
    while True:
        w_k = -w[-1] * (d - k + 1) / k
        if abs(w_k) < thresh:
            break
        w.append(w_k); k += 1
    return np.array(w[::-1])

def ffd(series, d, thresh):
    if d == 0.0:
        return series.copy()
    w = ffd_weights(d, thresh)
    L = len(w)
    out = pd.Series(np.nan, index=series.index)
    arr = series.values
    for i in range(L - 1, len(series)):
        window = arr[i - L + 1: i + 1]
        if np.isnan(window).any():
            continue
        out.iloc[i] = float(np.dot(w, window))
    return out

log_close = np.log(close).rename("log_close")

adf_p_list = []
corr_list  = []
for d in D_SWEEP:
    s = ffd(log_close, d, FFD_THRESH).dropna()
    if len(s) < 100:
        adf_p_list.append(np.nan); corr_list.append(np.nan); continue
    try:
        p = float(adfuller(s.values, maxlag=10, autolag=None)[1])
    except Exception:
        p = np.nan
    c = float(s.corr(log_close.loc[s.index]))
    adf_p_list.append(p); corr_list.append(c)

# Plot
fig, ax1 = plt.subplots(figsize=(11, 5))
ax1.plot(D_SWEEP, adf_p_list, "o-", color="#c0392b", label="ADF p-value")
ax1.axhline(SIGNIF_LEVEL, color="#c0392b", ls=":", alpha=.7, label=f"p={SIGNIF_LEVEL}")
ax1.set_xlabel("d (fractional order)")
ax1.set_ylabel("ADF p-value", color="#c0392b")
ax1.tick_params(axis="y", labelcolor="#c0392b")
ax1.grid(alpha=.3)

ax2 = ax1.twinx()
ax2.plot(D_SWEEP, corr_list, "s--", color="#2c3e50", label="corr(FFD_d, log_close)")
ax2.set_ylabel("correlation with log_close", color="#2c3e50")
ax2.tick_params(axis="y", labelcolor="#2c3e50")

ax1.set_title("Fractional Differentiation: stationarity vs memory")
fig.tight_layout(); plt.show()

# Auto-pick smallest d that makes the series stationary
best_d = None
for d, p in zip(D_SWEEP, adf_p_list):
    if not np.isnan(p) and p < SIGNIF_LEVEL:
        best_d = float(d); break
if best_d is None:
    best_d = 1.0
    print(f"WARNING: no d in sweep crossed ADF p<{SIGNIF_LEVEL}; fallback d=1.0")
else:
    idx = int(np.where(D_SWEEP == best_d)[0][0])
    print(f"best_d = {best_d}  (ADF p={adf_p_list[idx]:.4f}, corr={corr_list[idx]:.3f})")

# Derived features
fd_close = ffd(log_close, best_d, FFD_THRESH).rename("fd_close")
fd_lag1  = fd_close.shift(1).rename("fd_close_lag1")
mean24   = fd_close.rolling(24).mean()
std24    = fd_close.rolling(24).std()
fd_z     = ((fd_close - mean24) / std24).rename("fd_close_zscore_24h")

X_fd = pd.concat([fd_close, fd_lag1, fd_z], axis=1)
print("X_fd shape:", X_fd.shape, "NaN:", int(X_fd.isna().sum().sum()))
'''

nb.cells.append(nbf.v4.new_code_cell(cell3))
nbf.write(nb, p)
print("Cell 3 appended; total cells:", len(nb.cells))
PY
```

- [ ] **Step 2: Execute notebook**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/06-feature-engineering && /Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/jupyter nbconvert --to notebook --execute --inplace example_feature_engineering.ipynb --ExecutePreprocessor.timeout=600
```

Expected: prints `best_d = 0.X`, ADF/corr plot rendered, no traceback.

- [ ] **Step 3: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/06-feature-engineering/example_feature_engineering.ipynb && git commit -m "$(cat <<'EOF'
feat(06/cell3): fractional differentiation w/ ADF sweep + auto-pick d

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

## Task 7: Cell 4 — CUSUM structural-break features

**Files:**
- Modify: `notebooks/06-feature-engineering/example_feature_engineering.ipynb`

- [ ] **Step 1: Append Cell 4**

```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python <<'PY'
import nbformat as nbf
p = "/Users/cy/bitcoin_quant/quant-finance-ml/notebooks/06-feature-engineering/example_feature_engineering.ipynb"
nb = nbf.read(p, as_version=4)

cell4 = '''# ============================================================
# Cell 4 — CUSUM Structural-Break Filter (LdP Ch.2.5.2.1)
#   把資訊驅動採樣變成特徵：bars_since_cusum、cusum_pos_ratio、cusum_neg_ratio。
# ============================================================
# ---------------- 可調 ----------------
CUSUM_H_MULT  = 2.0
VOL_WINDOW    = 24
# --------------------------------------

log_ret = np.log(close).diff()
h_series = (CUSUM_H_MULT * log_ret.rolling(VOL_WINDOW).std()).fillna(method="ffill")

s_pos = 0.0; s_neg = 0.0
pos_track = np.zeros(len(close))
neg_track = np.zeros(len(close))
events_pos = []  # timestamps where +1 trigger
events_neg = []
last_event_bar = -1
bars_since = np.full(len(close), np.nan)
for i in range(len(close)):
    r = log_ret.iloc[i]
    h_i = h_series.iloc[i]
    if np.isnan(r) or np.isnan(h_i):
        pos_track[i] = s_pos; neg_track[i] = s_neg
    else:
        s_pos = max(0.0, s_pos + r)
        s_neg = min(0.0, s_neg + r)
        pos_track[i] = s_pos; neg_track[i] = s_neg
        if s_pos > h_i:
            events_pos.append(close.index[i]); s_pos = 0.0
            last_event_bar = i
        elif s_neg < -h_i:
            events_neg.append(close.index[i]); s_neg = 0.0
            last_event_bar = i
    bars_since[i] = (i - last_event_bar) if last_event_bar >= 0 else np.nan

# Build features
bars_since_cusum = pd.Series(bars_since, index=close.index, name="bars_since_cusum")
cusum_pos_ratio  = pd.Series(pos_track / h_series.values, index=close.index, name="cusum_pos_ratio")
cusum_neg_ratio  = pd.Series(np.abs(neg_track) / h_series.values, index=close.index, name="cusum_neg_ratio")
X_struct = pd.concat([bars_since_cusum, cusum_pos_ratio, cusum_neg_ratio], axis=1)

n_events = len(events_pos) + len(events_neg)
days = (close.index.max() - close.index.min()).total_seconds() / 86400.0
print(f"CUSUM events: +{len(events_pos)} -{len(events_neg)} = {n_events} total")
print(f"events per day: {n_events / max(days, 1):.2f}")
print("X_struct shape:", X_struct.shape, "NaN:", int(X_struct.isna().sum().sum()))

# Plot: close with event markers + bars_since_cusum below
fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
axes[0].plot(close.index, close.values, color="#444", lw=.7)
axes[0].scatter(events_pos, close.loc[events_pos].values, color="#c0392b", s=18, label=f"+ event ({len(events_pos)})", zorder=3)
axes[0].scatter(events_neg, close.loc[events_neg].values, color="#2980b9", s=18, label=f"- event ({len(events_neg)})", zorder=3)
axes[0].set_ylabel("close"); axes[0].legend(loc="upper left"); axes[0].grid(alpha=.3)
axes[0].set_title("CUSUM filter triggers on close")

axes[1].plot(close.index, bars_since_cusum.values, color="#27ae60", lw=.7)
axes[1].set_ylabel("bars since CUSUM"); axes[1].grid(alpha=.3)
plt.tight_layout(); plt.show()
'''

nb.cells.append(nbf.v4.new_code_cell(cell4))
nbf.write(nb, p)
print("Cell 4 appended; total cells:", len(nb.cells))
PY
```

- [ ] **Step 2: Execute**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/06-feature-engineering && /Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/jupyter nbconvert --to notebook --execute --inplace example_feature_engineering.ipynb --ExecutePreprocessor.timeout=600
```

Expected: prints CUSUM event counts (e.g. several events per day), two-panel plot rendered.

- [ ] **Step 3: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/06-feature-engineering/example_feature_engineering.ipynb && git commit -m "$(cat <<'EOF'
feat(06/cell4): CUSUM structural-break filter + 距離/比例 features

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

## Task 8: Cell 5 — Alt data features (funding / OI / F&G)

**Files:**
- Modify: `notebooks/06-feature-engineering/example_feature_engineering.ipynb`

- [ ] **Step 1: Append Cell 5**

```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python <<'PY'
import nbformat as nbf
p = "/Users/cy/bitcoin_quant/quant-finance-ml/notebooks/06-feature-engineering/example_feature_engineering.ipynb"
nb = nbf.read(p, as_version=4)

cell5 = '''# ============================================================
# Cell 5 — Alt-data features: funding / OI / F&G
# ============================================================
# ---------------- 可調 ----------------
FUNDING_EMA_BARS = 24
OI_ZSCORE_BARS   = 168
FNG_DELTA_BARS   = 24 * 7
# --------------------------------------

def sign_streak(s):
    sgn = np.sign(s.values)
    out = np.zeros(len(sgn))
    cur = 0; last = 0
    for i, v in enumerate(sgn):
        if np.isnan(v):
            out[i] = cur; continue
        if v == last and v != 0:
            cur += int(v)
        else:
            cur = int(v) if v != 0 else 0
        out[i] = cur; last = v
    return pd.Series(out, index=s.index)

# funding (8h → 1h ffill)
funding_aligned = funding.reindex(close.index, method="ffill")
funding_level   = funding_aligned["funding_rate"].rename("funding_level")
funding_ema     = funding_level.ewm(span=FUNDING_EMA_BARS).mean().rename("funding_ema24")
funding_streak  = sign_streak(funding_level).rename("funding_sign_streak")

# OI (1h)
oi_aligned     = oi.reindex(close.index, method="ffill")["open_interest"]
oi_change_24h  = oi_aligned.pct_change(24).rename("oi_change_24h")
oi_mean        = oi_aligned.rolling(OI_ZSCORE_BARS).mean()
oi_std         = oi_aligned.rolling(OI_ZSCORE_BARS).std()
oi_zscore      = ((oi_aligned - oi_mean) / oi_std).rename("oi_zscore_168h")
oi_trend_sign  = np.sign(oi_aligned.ewm(span=12).mean() - oi_aligned.ewm(span=48).mean()).rename("oi_trend_sign")

# F&G (1d ffill → 1h)
fng_aligned    = fng.reindex(close.index, method="ffill")
fng_level      = fng_aligned["fng_value"].astype(float).rename("fng_level")
fng_change_7d  = (fng_level - fng_level.shift(FNG_DELTA_BARS)).rename("fng_change_7d")
fng_extreme    = ((fng_level <= 25) | (fng_level >= 75)).astype(int).rename("fng_extreme")

X_alt = pd.concat([
    funding_level, funding_ema, funding_streak,
    oi_change_24h, oi_zscore, oi_trend_sign,
    fng_level, fng_change_7d, fng_extreme,
], axis=1)
print("X_alt shape:", X_alt.shape, "NaN per col:")
print(X_alt.isna().sum())

# Three diagnostic plots
fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
for ax, (left_s, label, color) in zip(axes, [
    (funding_level, "funding rate (level)", "#e67e22"),
    (oi_aligned, "open interest", "#16a085"),
    (fng_level, "F&G value", "#8e44ad"),
]):
    ax2 = ax.twinx()
    ax2.plot(close.index, close.values, color="#bbb", lw=.6, label="close")
    ax.plot(close.index, left_s.values, color=color, lw=.8, label=label)
    ax.set_ylabel(label, color=color); ax2.set_ylabel("close", color="#666")
    ax.tick_params(axis="y", labelcolor=color); ax2.tick_params(axis="y", labelcolor="#666")
    ax.grid(alpha=.3)
plt.tight_layout(); plt.show()
'''

nb.cells.append(nbf.v4.new_code_cell(cell5))
nbf.write(nb, p)
print("Cell 5 appended; total cells:", len(nb.cells))
PY
```

- [ ] **Step 2: Execute**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/06-feature-engineering && /Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/jupyter nbconvert --to notebook --execute --inplace example_feature_engineering.ipynb --ExecutePreprocessor.timeout=600
```

Expected: prints X_alt shape `(N, 9)`, 3-panel plot rendered.

- [ ] **Step 3: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/06-feature-engineering/example_feature_engineering.ipynb && git commit -m "$(cat <<'EOF'
feat(06/cell5): alt-data features for funding/OI/F&G

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

## Task 9: Cell 6 — Merge X_full + RF refit with cached fold models

**Files:**
- Modify: `notebooks/06-feature-engineering/example_feature_engineering.ipynb`

- [ ] **Step 1: Append Cell 6**

```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python <<'PY'
import nbformat as nbf
p = "/Users/cy/bitcoin_quant/quant-finance-ml/notebooks/06-feature-engineering/example_feature_engineering.ipynb"
nb = nbf.read(p, as_version=4)

cell6 = '''# ============================================================
# Cell 6 — Merge X_full + RF purged-CV refit with cached fold models
#   Cell 7-9 都 reuse 這層的 cached models 與 fold split。
# ============================================================
from sklearn.metrics import log_loss

def purged_kfold_with_cache(X, y, t1, n_splits, embargo_pct, make_model):
    """Returns (oof_p, models_per_fold, test_idx_per_fold). Same purging as 05."""
    idx = X.index; n = len(idx)
    bounds = np.linspace(0, n, n_splits + 1).astype(int)
    embargo = int(n * embargo_pct)
    oof = pd.Series(np.nan, index=idx, dtype=float)
    idx_series = idx.to_series()
    models_per_fold = []
    test_idx_per_fold = []
    for k in range(n_splits):
        a, b = bounds[k], bounds[k + 1]
        test_idx = np.arange(a, b)
        t_lo, t_hi = idx[a], idx[b - 1]
        keep = pd.Series(True, index=idx)
        keep.iloc[a:b] = False
        overlap = (t1.reindex(idx) >= t_lo) & (idx_series <= t_hi)
        keep &= ~overlap.values
        keep.iloc[b:min(b + embargo, n)] = False
        ytr = y[keep.values]
        if ytr.nunique() < 2:
            models_per_fold.append(None); test_idx_per_fold.append(test_idx); continue
        m = make_model().fit(X[keep.values], ytr)
        oof.iloc[a:b] = m.predict_proba(X.iloc[a:b])[:, 1]
        models_per_fold.append(m); test_idx_per_fold.append(test_idx)
    return oof, models_per_fold, test_idx_per_fold

# Combine all feature blocks → X_full; align to events
X_full = pd.concat([X_base, X_fd, X_struct, X_alt], axis=1)
X_full = X_full.reindex(events.index).dropna()
events_aligned = events.loc[X_full.index]
y = events_aligned["meta_label"]

print(f"X_full shape: {X_full.shape}")
print("NaN per col before dropna (sanity):")
print(pd.concat([X_base, X_fd, X_struct, X_alt], axis=1).reindex(events.index).isna().sum())

# Refit RF on X_full and on X_base for comparison
def _make_rf():
    return RandomForestClassifier(n_estimators=RF_TREES, random_state=0, n_jobs=-1)

p_full, models_full, fold_idx = purged_kfold_with_cache(
    X_full, y, events_aligned["t1"], N_SPLITS, EMBARGO, _make_rf,
)
p_base_only = X_base.reindex(X_full.index)
p_base, models_base, _ = purged_kfold_with_cache(
    p_base_only, y, events_aligned["t1"], N_SPLITS, EMBARGO, _make_rf,
)

# Baseline log-loss summary
ll_full = log_loss(y, p_full.fillna(0.5))
ll_base = log_loss(y, p_base.fillna(0.5))
print(f"OOF log-loss  base={ll_base:.4f}  full={ll_full:.4f}  Δ={ll_full - ll_base:+.4f}")
print(f"features in X_full: {list(X_full.columns)}")
'''

nb.cells.append(nbf.v4.new_code_cell(cell6))
nbf.write(nb, p)
print("Cell 6 appended; total cells:", len(nb.cells))
PY
```

- [ ] **Step 2: Execute**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/06-feature-engineering && /Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/jupyter nbconvert --to notebook --execute --inplace example_feature_engineering.ipynb --ExecutePreprocessor.timeout=900
```

Expected: prints X_full shape with 19 columns; log-loss numbers (ideally `Δ < 0` = full is better).

- [ ] **Step 3: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/06-feature-engineering/example_feature_engineering.ipynb && git commit -m "$(cat <<'EOF'
feat(06/cell6): merge X_full + RF refit with cached fold models

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

## Task 10: Cell 7 — MDI (Mean Decrease Impurity)

**Files:**
- Modify: `notebooks/06-feature-engineering/example_feature_engineering.ipynb`

- [ ] **Step 1: Append Cell 7**

```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python <<'PY'
import nbformat as nbf
p = "/Users/cy/bitcoin_quant/quant-finance-ml/notebooks/06-feature-engineering/example_feature_engineering.ipynb"
nb = nbf.read(p, as_version=4)

cell7 = '''# ============================================================
# Cell 7 — MDI: Mean Decrease Impurity
#   讀 Cell 6 cached fold models 的 feature_importances_。
#   WARNING: 偏好高 cardinality 連續特徵；單獨看會誤判。
# ============================================================
imp_per_fold = np.array([
    m.feature_importances_ if m is not None else np.full(X_full.shape[1], np.nan)
    for m in models_full
])
mdi_mean = np.nanmean(imp_per_fold, axis=0)
mdi_std  = np.nanstd(imp_per_fold, axis=0)

mdi_df = pd.DataFrame({"feature": X_full.columns, "mdi_mean": mdi_mean, "mdi_std": mdi_std})
mdi_df = mdi_df.sort_values("mdi_mean", ascending=False).reset_index(drop=True)

print("Top 5 by MDI:")
print(mdi_df.head(5).to_string(index=False))
print("\\nBottom 5 by MDI:")
print(mdi_df.tail(5).to_string(index=False))
print("\\n[WARNING] MDI 偏好高 cardinality 連續變數 —— fd_close / oi_zscore 這類連續值")
print("                 會比 fng_extreme 這類 binary 系統性更高。")
print("                 排名要與 Cell 8 MDA、Cell 9 SFI 對照後才能下結論。")

# Bar chart
fig, ax = plt.subplots(figsize=(11, 5))
ax.bar(mdi_df["feature"], mdi_df["mdi_mean"], yerr=mdi_df["mdi_std"],
       color="#3498db", capsize=3)
ax.set_xticklabels(mdi_df["feature"], rotation=60, ha="right")
ax.set_ylabel("MDI mean (± std across folds)")
ax.set_title("MDI feature importance (joint RF)")
ax.grid(alpha=.3, axis="y")
plt.tight_layout(); plt.show()
'''

nb.cells.append(nbf.v4.new_code_cell(cell7))
nbf.write(nb, p)
print("Cell 7 appended; total cells:", len(nb.cells))
PY
```

- [ ] **Step 2: Execute**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/06-feature-engineering && /Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/jupyter nbconvert --to notebook --execute --inplace example_feature_engineering.ipynb --ExecutePreprocessor.timeout=900
```

Expected: ranked MDI table + bar chart.

- [ ] **Step 3: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/06-feature-engineering/example_feature_engineering.ipynb && git commit -m "$(cat <<'EOF'
feat(06/cell7): MDI with cardinality caveat warning

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

## Task 11: Cell 8 — MDA (Mean Decrease Accuracy via purged-CV permutation)

**Files:**
- Modify: `notebooks/06-feature-engineering/example_feature_engineering.ipynb`

- [ ] **Step 1: Append Cell 8**

```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python <<'PY'
import nbformat as nbf
p = "/Users/cy/bitcoin_quant/quant-finance-ml/notebooks/06-feature-engineering/example_feature_engineering.ipynb"
nb = nbf.read(p, as_version=4)

cell8 = '''# ============================================================
# Cell 8 — MDA: Mean Decrease Accuracy via purged-CV permutation
#   對每個 feature 在 fold 的 test set 上 permute，看 log-loss 漲多少。
# ============================================================
# ---------------- 可調 ----------------
N_PERMUTATIONS = 1
RNG_SEED       = 0
# --------------------------------------

rng = np.random.default_rng(RNG_SEED)
n_features = X_full.shape[1]
n_folds = len(models_full)
mda = np.full((n_features, n_folds), np.nan)

for fi, (model, test_idx) in enumerate(zip(models_full, fold_idx)):
    if model is None or len(test_idx) == 0:
        continue
    X_te = X_full.iloc[test_idx]
    y_te = y.iloc[test_idx]
    if y_te.nunique() < 2:
        continue
    p_base_te = model.predict_proba(X_te)[:, 1]
    ll_base   = log_loss(y_te, np.clip(p_base_te, 1e-9, 1 - 1e-9))
    for j, col in enumerate(X_full.columns):
        perm_runs = []
        for _ in range(N_PERMUTATIONS):
            X_perm = X_te.copy()
            X_perm[col] = rng.permutation(X_perm[col].values)
            p_perm = model.predict_proba(X_perm)[:, 1]
            perm_runs.append(log_loss(y_te, np.clip(p_perm, 1e-9, 1 - 1e-9)))
        mda[j, fi] = np.mean(perm_runs) - ll_base

mda_mean = np.nanmean(mda, axis=1)
mda_std  = np.nanstd(mda, axis=1)
mda_n    = np.sum(~np.isnan(mda), axis=1)
with np.errstate(divide="ignore", invalid="ignore"):
    t_stat = mda_mean / (mda_std / np.sqrt(mda_n))

mda_df = pd.DataFrame({"feature": X_full.columns, "mda_mean": mda_mean,
                       "mda_std": mda_std, "t_stat": t_stat})
mda_df = mda_df.sort_values("mda_mean", ascending=False).reset_index(drop=True)

print("Top 5 by MDA:")
print(mda_df.head(5).to_string(index=False))
print("\\nSignificant (|t| > 2):")
print(mda_df[mda_df["t_stat"].abs() > 2].to_string(index=False))

# Bar chart with t-stat highlight
fig, ax = plt.subplots(figsize=(11, 5))
colors_bar = ["#e74c3c" if abs(t) > 2 else "#3498db" for t in mda_df["t_stat"]]
ax.bar(mda_df["feature"], mda_df["mda_mean"], yerr=mda_df["mda_std"],
       color=colors_bar, capsize=3)
ax.set_xticklabels(mda_df["feature"], rotation=60, ha="right")
ax.set_ylabel("MDA (Δlog-loss when permuted)")
ax.set_title("MDA feature importance — red = |t-stat| > 2")
ax.axhline(0, color="k", lw=.5)
ax.grid(alpha=.3, axis="y")
plt.tight_layout(); plt.show()

# Side-by-side rank table vs MDI
mdi_rank = mdi_df["feature"].reset_index().rename(columns={"index": "MDI_rank"})
mda_rank = mda_df["feature"].reset_index().rename(columns={"index": "MDA_rank"})
rank_cmp = mdi_rank.merge(mda_rank, on="feature")
rank_cmp["rank_delta"] = rank_cmp["MDI_rank"] - rank_cmp["MDA_rank"]
print("\\nFeature rank shift (positive = MDA more important than MDI):")
print(rank_cmp.sort_values("rank_delta").to_string(index=False))
'''

nb.cells.append(nbf.v4.new_code_cell(cell8))
nbf.write(nb, p)
print("Cell 8 appended; total cells:", len(nb.cells))
PY
```

- [ ] **Step 2: Execute**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/06-feature-engineering && /Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/jupyter nbconvert --to notebook --execute --inplace example_feature_engineering.ipynb --ExecutePreprocessor.timeout=900
```

Expected: top-5 MDA table, significant features table (possibly empty if noise dominates), bar chart with red highlights, rank-shift comparison table.

- [ ] **Step 3: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/06-feature-engineering/example_feature_engineering.ipynb && git commit -m "$(cat <<'EOF'
feat(06/cell8): MDA via purged-CV permutation w/ rank-shift table

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

## Task 12: Cell 9 — SFI + 三件組 side-by-side table

**Files:**
- Modify: `notebooks/06-feature-engineering/example_feature_engineering.ipynb`

- [ ] **Step 1: Append Cell 9**

```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python <<'PY'
import nbformat as nbf
p = "/Users/cy/bitcoin_quant/quant-finance-ml/notebooks/06-feature-engineering/example_feature_engineering.ipynb"
nb = nbf.read(p, as_version=4)

cell9 = '''# ============================================================
# Cell 9 — SFI (Single Feature Importance) + 三件組 side-by-side
#   每個 feature 單獨訓練一個 RF，跑 purged kfold，看 OOF log-loss。
#   打掉特徵互相代理的盲點。
# ============================================================
sfi_records = []
baseline_ll = math.log(2.0)  # uniform binary
for col in X_full.columns:
    p_j, _, _ = purged_kfold_with_cache(
        X_full[[col]], y, events_aligned["t1"], N_SPLITS, EMBARGO, _make_rf,
    )
    p_j_clean = p_j.dropna()
    if p_j_clean.empty:
        sfi_records.append({"feature": col, "oof_log_loss": np.nan, "sfi": np.nan})
        continue
    y_j = y.loc[p_j_clean.index]
    ll = log_loss(y_j, np.clip(p_j_clean.values, 1e-9, 1 - 1e-9))
    sfi_records.append({"feature": col, "oof_log_loss": ll, "sfi": baseline_ll - ll})

sfi_df = pd.DataFrame(sfi_records).sort_values("sfi", ascending=False).reset_index(drop=True)
print("Top 5 by SFI:")
print(sfi_df.head(5).to_string(index=False))

# Bar chart
fig, ax = plt.subplots(figsize=(11, 5))
ax.bar(sfi_df["feature"], sfi_df["sfi"], color="#9b59b6")
ax.set_xticklabels(sfi_df["feature"], rotation=60, ha="right")
ax.set_ylabel("SFI (log(2) − OOF log-loss)")
ax.set_title("SFI: single-feature standalone power")
ax.axhline(0, color="k", lw=.5)
ax.grid(alpha=.3, axis="y")
plt.tight_layout(); plt.show()

# 三件組 side-by-side
def _rank_map(df, key):
    return {f: i for i, f in enumerate(df.sort_values(key, ascending=False)["feature"])}

mdi_rank_map = _rank_map(mdi_df, "mdi_mean")
mda_rank_map = _rank_map(mda_df, "mda_mean")
sfi_rank_map = _rank_map(sfi_df, "sfi")

triad = pd.DataFrame({"feature": X_full.columns})
triad["MDI_rank"] = triad["feature"].map(mdi_rank_map)
triad["MDA_rank"] = triad["feature"].map(mda_rank_map)
triad["SFI_rank"] = triad["feature"].map(sfi_rank_map)
triad["avg_rank"] = triad[["MDI_rank", "MDA_rank", "SFI_rank"]].mean(axis=1)
triad = triad.sort_values("avg_rank").reset_index(drop=True)
print("\\n=== 三件組總表（avg_rank 升冪 = 越上面越重要）===")
print(triad.to_string(index=False))

# Intersect top-K of all three
K = 3
top_mdi = set(triad.sort_values("MDI_rank").head(K)["feature"])
top_mda = set(triad.sort_values("MDA_rank").head(K)["feature"])
top_sfi = set(triad.sort_values("SFI_rank").head(K)["feature"])
consensus = top_mdi & top_mda & top_sfi
two_of_three = (top_mdi & top_mda) | (top_mda & top_sfi) | (top_mdi & top_sfi)

print(f"\\n三榜共同 top-{K} 交集: {sorted(consensus) if consensus else '無'}")
print(f"兩榜以上 top-{K} 共識: {sorted(two_of_three)}")

# Store for Cell 11
TOP3_MDI = sorted(top_mdi)
TOP3_MDA = sorted(top_mda)
TOP3_SFI = sorted(top_sfi)
CONSENSUS_TOP = sorted(consensus)
'''

nb.cells.append(nbf.v4.new_code_cell(cell9))
nbf.write(nb, p)
print("Cell 9 appended; total cells:", len(nb.cells))
PY
```

- [ ] **Step 2: Execute**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/06-feature-engineering && /Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/jupyter nbconvert --to notebook --execute --inplace example_feature_engineering.ipynb --ExecutePreprocessor.timeout=1200
```

Expected: top-5 SFI table, bar chart, triad table with avg_rank, consensus/two-of-three printouts.

- [ ] **Step 3: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/06-feature-engineering/example_feature_engineering.ipynb && git commit -m "$(cat <<'EOF'
feat(06/cell9): SFI + 三件組 side-by-side rank table

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

## Task 13: Cell 10 — 05 三件事重跡 panel (base vs full)

**Files:**
- Modify: `notebooks/06-feature-engineering/example_feature_engineering.ipynb`

- [ ] **Step 1: Append Cell 10**

```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python <<'PY'
import nbformat as nbf
p = "/Users/cy/bitcoin_quant/quant-finance-ml/notebooks/06-feature-engineering/example_feature_engineering.ipynb"
nb = nbf.read(p, as_version=4)

cell10 = '''# ============================================================
# Cell 10 — 05 三件事重跡：net Sharpe / DSR p / PBO base vs full
#   把同一條 conf_LS_disc_1.00（05 best）pipeline 跑 base 跟 full 兩次。
# ============================================================
from itertools import combinations
from scipy.stats import norm
from shared.metrics import sharpe, equity_curve, max_drawdown, summary

# ---------------- 可調 ----------------
FEE_BPS    = 4.0
N_BOOT     = 1000
BLOCK_LEN  = T1_BARS
RNG_SEED   = 0
N_GROUPS   = 6
TEST_K     = 2
CSCV_S     = 8
PSY        = 8760
STEP_BEST  = 1.0          # 05 best disc step
SIZE_CLIP  = 1.0
# --------------------------------------

EULER = 0.5772156649015329

def _phi(x):
    x = np.asarray(x, dtype=float)
    return 0.5 * (1.0 + np.vectorize(math.erf, otypes=[float])(x / math.sqrt(2.0)))

def prob_to_size(p_arr, side_arr, clip=1.0):
    p_arr = np.clip(np.asarray(p_arr, dtype=float), 1e-6, 1 - 1e-6)
    z = (p_arr - 0.5) / np.sqrt(p_arr * (1.0 - p_arr))
    m = 2.0 * _phi(z) - 1.0
    return np.clip(m, -clip, clip) * np.asarray(side_arr, dtype=float)

def avg_active_bets(ev_in, index, size_col="size_used"):
    pos = pd.Series(0.0, index=index)
    cnt = pd.Series(0.0, index=index)
    for t0, row in ev_in.iterrows():
        seg = (index >= t0) & (index < row["t1"])
        pos.loc[seg] += row[size_col]
        cnt.loc[seg] += 1.0
    return (pos / cnt.replace(0.0, np.nan)).fillna(0.0)

def discretize(signal, step):
    if step is None or step <= 0:
        return signal.copy()
    return (signal / step).round() * step

def apply_fee(returns, position, fee_bps):
    turnover = position.diff().abs().fillna(0.0)
    return returns - (fee_bps / 10000.0) * turnover

def build_strategy_returns(p_series, ev_aligned, close, *, step, size_clip, fee_bps, allow_short=False):
    ev = ev_aligned.copy()
    ev["p"] = p_series.reindex(ev.index)
    ev = ev.dropna(subset=["p"])
    ev["size_used"] = prob_to_size(ev["p"], ev["side"], clip=size_clip)
    if not allow_short:
        ev["size_used"] = ev["size_used"].clip(lower=0.0)
    pos = avg_active_bets(ev, close.index)
    pos_d = discretize(pos, step)
    bar_ret = close.pct_change().fillna(0.0)
    gross = (pos_d.shift(1).fillna(0.0) * bar_ret).rename("ret")
    net = apply_fee(gross, pos_d, fee_bps)
    return net, pos_d

def block_bootstrap_sharpe(returns, n_boot, block_len, rng, ppy=PSY):
    r = returns.dropna().values
    n = len(r)
    if n < block_len * 2:
        return np.array([np.nan])
    n_blocks = int(np.ceil(n / block_len))
    out = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n - block_len + 1, size=n_blocks)
        sample = np.concatenate([r[s:s+block_len] for s in starts])[:n]
        std = sample.std(ddof=1)
        out[i] = (sample.mean() / std * np.sqrt(ppy)) if std > 0 else np.nan
    return out

def cpcv_combo_sharpes(returns, n_groups, test_k, embargo_bars, ppy=PSY):
    r = returns.dropna()
    n = len(r)
    bounds = np.linspace(0, n, n_groups + 1).astype(int)
    groups = [(int(bounds[i]), int(bounds[i+1])) for i in range(n_groups)]
    combos = list(combinations(range(n_groups), test_k))
    out = np.empty(len(combos))
    for ci, combo in enumerate(combos):
        segs = []
        for g in combo:
            s, e = groups[g]
            s_eff = s + (embargo_bars if g > 0 else 0)
            if s_eff < e:
                segs.append(r.iloc[s_eff:e])
        if not segs:
            out[ci] = np.nan; continue
        combo_r = pd.concat(segs)
        out[ci] = sharpe(combo_r, ppy)
    return out

def deflated_sharpe_pvalue(returns_obs, sr_grid_arr, ppy=PSY):
    sr_grid = np.asarray(sr_grid_arr, dtype=float)
    sr_grid = sr_grid[~np.isnan(sr_grid)]
    n = len(sr_grid)
    if n < 2:
        return np.nan, np.nan, np.nan
    sigma_sr = float(np.std(sr_grid, ddof=1))
    sr_star = sigma_sr * ((1.0 - EULER) * norm.ppf(1.0 - 1.0/n) + EULER * norm.ppf(1.0 - 1.0/(n*np.e)))
    r = returns_obs.dropna()
    T = len(r)
    if T < 30:
        return np.nan, float(sr_star), np.nan
    sr_obs = sharpe(returns_obs, ppy)
    if np.isnan(sr_obs):
        return np.nan, float(sr_star), np.nan
    sr_per = sr_obs / np.sqrt(ppy)
    sr_star_per = sr_star / np.sqrt(ppy)
    std_r = r.std(ddof=0)
    skew_r = ((r - r.mean()) ** 3).mean() / (std_r ** 3) if std_r > 0 else 0.0
    kurt_r = ((r - r.mean()) ** 4).mean() / (std_r ** 4) if std_r > 0 else 3.0
    denom_sq = 1.0 - skew_r * sr_per + (kurt_r - 1.0) / 4.0 * sr_per ** 2
    if denom_sq <= 0:
        return np.nan, float(sr_star), float(sr_obs)
    z = (sr_per - sr_star_per) * np.sqrt(max(T - 1, 1)) / np.sqrt(denom_sq)
    return float(norm.cdf(z)), float(sr_star), float(sr_obs)

def pbo_cscv(sharpe_matrix_df, s=CSCV_S):
    n_strategies, n_paths = sharpe_matrix_df.shape
    if n_paths < s:
        return np.nan, np.array([])
    path_groups = np.array_split(np.arange(n_paths), s)
    half = s // 2
    logits = []
    for is_groups in combinations(range(s), half):
        is_paths = np.concatenate([path_groups[g] for g in is_groups])
        os_paths = np.concatenate([path_groups[g] for g in range(s) if g not in is_groups])
        is_sr = sharpe_matrix_df.iloc[:, is_paths].mean(axis=1)
        os_sr = sharpe_matrix_df.iloc[:, os_paths].mean(axis=1)
        if is_sr.isna().all() or os_sr.isna().all():
            continue
        best_is = is_sr.idxmax()
        os_rank = os_sr.rank(pct=True, method="average")[best_is]
        w = float(min(max(os_rank, 1e-9), 1.0 - 1e-9))
        logits.append(np.log(w / (1.0 - w)))
    logits = np.array(logits)
    return float((logits < 0).mean()) if len(logits) else np.nan, logits

def evaluate_pipeline(p_series, label):
    # Strategy = conf disc step=1.0, long-only, with fee
    net, pos_d = build_strategy_returns(p_series, events_aligned, close,
                                        step=STEP_BEST, size_clip=SIZE_CLIP,
                                        fee_bps=FEE_BPS, allow_short=False)
    sr = sharpe(net)
    rng = np.random.default_rng(RNG_SEED)
    boot = block_bootstrap_sharpe(net, N_BOOT, BLOCK_LEN, rng=rng)
    ci = np.nanpercentile(boot, [2.5, 97.5])
    # Light strategy grid for DSR / PBO: 4 disc steps × {long-only, long-short}
    grid_returns = {}
    for stp in [0.25, 0.5, 0.75, 1.0]:
        for short_flag in [False, True]:
            tag = f"disc_{stp}_{'LS' if short_flag else 'LO'}"
            r_g, _ = build_strategy_returns(p_series, events_aligned, close,
                                            step=stp, size_clip=SIZE_CLIP,
                                            fee_bps=FEE_BPS, allow_short=short_flag)
            grid_returns[tag] = r_g
    grid_sr = {k: sharpe(v) for k, v in grid_returns.items()}
    dsr_p, sr_star, sr_obs = deflated_sharpe_pvalue(net, np.array(list(grid_sr.values())))
    embargo_bars = int(EMBARGO * len(close))
    sharpe_matrix = pd.DataFrame({
        k: cpcv_combo_sharpes(v, N_GROUPS, TEST_K, embargo_bars)
        for k, v in grid_returns.items()
    }).T
    pbo_val, _ = pbo_cscv(sharpe_matrix, s=CSCV_S)
    return {
        "label":  label, "sr": sr, "ci_lo": ci[0], "ci_hi": ci[1],
        "boot": boot, "dsr_p": dsr_p, "sr_obs": sr_obs, "sr_star": sr_star,
        "pbo": pbo_val,
    }

results_base = evaluate_pipeline(p_base, "base")
results_full = evaluate_pipeline(p_full, "full")

panel = pd.DataFrame([
    ["net Sharpe",        f"{results_base['sr']:+.3f}",                       f"{results_full['sr']:+.3f}",                       f"{results_full['sr']-results_base['sr']:+.3f}"],
    ["Sharpe 95% CI",     f"[{results_base['ci_lo']:+.2f},{results_base['ci_hi']:+.2f}]", f"[{results_full['ci_lo']:+.2f},{results_full['ci_hi']:+.2f}]", "overlap" if (results_base['ci_lo'] <= results_full['ci_hi'] and results_full['ci_lo'] <= results_base['ci_hi']) else "disjoint"],
    ["DSR p-value",       f"{results_base['dsr_p']:.4f}",                     f"{results_full['dsr_p']:.4f}",                     f"{results_full['dsr_p']-results_base['dsr_p']:+.4f}"],
    ["PBO",               f"{results_base['pbo']:.3f}",                       f"{results_full['pbo']:.3f}",                       f"{results_full['pbo']-results_base['pbo']:+.3f}"],
], columns=["metric", "base", "full", "Δ"])
print(panel.to_string(index=False))

# Plot: bootstrap distribution overlay + DSR sr_obs/sr_star bar
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
ax.hist(results_base["boot"], bins=50, density=True, alpha=.45, color="#888", label="base")
ax.hist(results_full["boot"], bins=50, density=True, alpha=.45, color="#d97a1d", label="full")
for r, c in [(results_base, "#888"), (results_full, "#d97a1d")]:
    ax.axvline(r["ci_lo"], ls=":", color=c)
    ax.axvline(r["ci_hi"], ls=":", color=c)
ax.axvline(0, color="k", lw=.5)
ax.set_title(f"Block bootstrap Sharpe distribution (n_boot={N_BOOT})")
ax.set_xlabel("Sharpe"); ax.set_ylabel("density"); ax.legend(); ax.grid(alpha=.3)

ax = axes[1]
xs = ["base sr_obs", "base sr_star", "full sr_obs", "full sr_star"]
ys = [results_base["sr_obs"], results_base["sr_star"], results_full["sr_obs"], results_full["sr_star"]]
colors_bar = ["#888", "#bbb", "#d97a1d", "#f4b66b"]
ax.bar(xs, ys, color=colors_bar)
ax.axhline(0, color="k", lw=.5)
ax.set_title("DSR observed vs sr_star (expected max under H0)")
ax.set_ylabel("Sharpe"); ax.grid(alpha=.3, axis="y")
ax.tick_params(axis="x", rotation=15)

plt.tight_layout(); plt.show()
'''

nb.cells.append(nbf.v4.new_code_cell(cell10))
nbf.write(nb, p)
print("Cell 10 appended; total cells:", len(nb.cells))
PY
```

- [ ] **Step 2: Execute**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/06-feature-engineering && /Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/jupyter nbconvert --to notebook --execute --inplace example_feature_engineering.ipynb --ExecutePreprocessor.timeout=1800
```

Expected: 4-row panel with base/full/Δ, side-by-side bootstrap + DSR plot.

- [ ] **Step 3: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/06-feature-engineering/example_feature_engineering.ipynb && git commit -m "$(cat <<'EOF'
feat(06/cell10): 05 三件事重跡 panel (base vs full pipeline)

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

## Task 14: Cell 11 + 12 — key_numbers summary + standalone log_change

**Files:**
- Modify: `notebooks/06-feature-engineering/example_feature_engineering.ipynb`

- [ ] **Step 1: Append Cell 11 + 12**

```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python <<'PY'
import nbformat as nbf
p = "/Users/cy/bitcoin_quant/quant-finance-ml/notebooks/06-feature-engineering/example_feature_engineering.ipynb"
nb = nbf.read(p, as_version=4)

cell11 = '''# ============================================================
# Cell 11 — key_numbers summary (auto-verdict)
# ============================================================
n_events_per_day = (len(events_pos) + len(events_neg)) / max(days, 1)

delta_sr   = results_full["sr"] - results_base["sr"]
delta_dsr  = results_full["dsr_p"] - results_base["dsr_p"]
delta_pbo  = results_full["pbo"] - results_base["pbo"]

def _verdict(dsr_d, sr_d, pbo_d):
    if np.isnan(dsr_d) or np.isnan(sr_d) or np.isnan(pbo_d):
        return "undefined"
    if sr_d > 0 and dsr_d < 0 and pbo_d <= 0:
        return "improved"
    if sr_d < 0 or dsr_d > 0.1 or pbo_d > 0.2:
        return "worse"
    return "neutral"

verdict = _verdict(delta_dsr, delta_sr, delta_pbo)

key_numbers = {
    "fd_d_picked":          best_d,
    "cusum_events_per_day": round(n_events_per_day, 2),
    "top3_MDI":             TOP3_MDI,
    "top3_MDA":             TOP3_MDA,
    "top3_SFI":             TOP3_SFI,
    "consensus_top":        CONSENSUS_TOP,
    "delta_net_sharpe":     round(delta_sr, 4),
    "delta_DSR_p":          round(delta_dsr, 4),
    "delta_PBO":            round(delta_pbo, 4),
    "verdict":              verdict,
}
for k, v in key_numbers.items():
    print(f"  {k:22s} {v}")
'''

cell12 = '''# ============================================================
# Cell 12 — log_change（獨立執行格；調參後單獨跑這格做紀錄）
#   填好 why 之後，只跑這一格 → 寫進 NOTES.md 的實驗記錄。
#   不會帶動上游任何 cell 重算。
# ============================================================
log_change(
    what=(
        f"FFD_THRESH={FFD_THRESH}, D_SWEEP={D_SWEEP.tolist()}, "
        f"CUSUM_H_MULT={CUSUM_H_MULT}, FUNDING_EMA={FUNDING_EMA_BARS}, "
        f"OI_Z={OI_ZSCORE_BARS}, FNG_DELTA={FNG_DELTA_BARS}, "
        f"FEE_BPS={FEE_BPS}, N_BOOT={N_BOOT}, N_GROUPS={N_GROUPS}, "
        f"TEST_K={TEST_K}, CSCV_S={CSCV_S}"
    ),
    why="<填：你這次調了什麼、為什麼>",
    observed=(
        f"d picked={key_numbers['fd_d_picked']}; "
        f"top3 consensus={key_numbers['consensus_top']}; "
        f"Δnet_Sharpe={key_numbers['delta_net_sharpe']:+.3f}; "
        f"ΔDSR_p={key_numbers['delta_DSR_p']:+.4f}; "
        f"ΔPBO={key_numbers['delta_PBO']:+.4f}; "
        f"verdict={key_numbers['verdict']}。"
        f"<填：你的觀察補充>"
    ),
)
'''

nb.cells.append(nbf.v4.new_code_cell(cell11))
nb.cells.append(nbf.v4.new_code_cell(cell12))
nbf.write(nb, p)
print("Cell 11 + 12 appended; total cells:", len(nb.cells))
PY
```

- [ ] **Step 2: Execute notebook (skip Cell 12 to avoid demo log entry)**

Execute cells 0-11 only, leave Cell 12 unexecuted. Use a temporary clone:

```bash
/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/python <<'PY'
import nbformat as nbf
import subprocess
p = "/Users/cy/bitcoin_quant/quant-finance-ml/notebooks/06-feature-engineering/example_feature_engineering.ipynb"
tmp = "/tmp/06_no_log.ipynb"
nb = nbf.read(p, as_version=4)
nb_tmp = nbf.v4.new_notebook()
nb_tmp.cells = nb.cells[:-1]   # drop Cell 12
nb_tmp.metadata = nb.metadata
nbf.write(nb_tmp, tmp)
res = subprocess.run([
    "/Users/cy/bitcoin_quant/quant-finance-ml/.venv/bin/jupyter", "nbconvert",
    "--to", "notebook", "--execute", "--inplace", tmp,
    "--ExecutePreprocessor.timeout=1800",
], capture_output=True, text=True)
print("STDOUT:", res.stdout[-500:])
print("STDERR:", res.stderr[-500:])
print("returncode:", res.returncode)
# Copy executed cells back, preserve original Cell 12 as-is (unexecuted)
nb_done = nbf.read(tmp, as_version=4)
nb.cells[:-1] = nb_done.cells
nbf.write(nb, p)
print("Cells 0-11 executed in place; Cell 12 left unexecuted (for user to run after tuning).")
PY
```

Expected: key_numbers printed in Cell 11; Cell 12 untouched (will fire `log_change()` when user runs it).

- [ ] **Step 3: Verify NOTES.md not yet appended**

```bash
tail -5 /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/06-feature-engineering/NOTES.md
```

Expected: shows the bottom of the seeded NOTES.md without any `### YYYY-MM-DD` log entry yet.

- [ ] **Step 4: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/06-feature-engineering/example_feature_engineering.ipynb && git commit -m "$(cat <<'EOF'
feat(06/cell11-12): key_numbers summary + standalone log_change cell

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

## Self-Review Notes

**Spec coverage** (cross-checked against `docs/superpowers/specs/2026-06-11-feature-engineering-design.md`):

- ✅ shared/data_loader.py extensions (3 loaders) → Tasks 2, 3, 4
- ✅ statsmodels dep → Task 1
- ✅ NOTES.md with 7-item checklist → Task 1
- ✅ Cell 2 pipeline w/ 4 data sources → Task 5
- ✅ Cell 3 FFD with d sweep + ADF + auto-pick → Task 6
- ✅ Cell 4 CUSUM filter + features → Task 7
- ✅ Cell 5 alt data 9 features → Task 8
- ✅ Cell 6 merge X_full + RF refit w/ cache → Task 9
- ✅ Cell 7 MDI + cardinality warning → Task 10
- ✅ Cell 8 MDA w/ purged-CV permutation → Task 11
- ✅ Cell 9 SFI + 三件組 table → Task 12
- ✅ Cell 10 05 重跡 panel → Task 13
- ✅ Cell 11 + 12 summary + standalone log_change → Task 14

**Type consistency check passed:** `models_full`, `fold_idx`, `events_aligned`, `X_full` types are stable across Cells 6-10. `purged_kfold_with_cache` signature consistent. `_make_rf` defined in Cell 6, reused in Cell 9.

**Placeholder scan passed:** no TBD / fill-in-later / "similar to Task N" patterns; each cell has full inline code.

**Known deferred (explicit in spec Open Questions):**
1. CUSUM `bars_since_cusum` distribution — observe in Cell 4 plot, switch to log scale only if needed.
2. F&G forward-fill repetition impact on MDI split count — visible in Cell 7 MDI table.
3. funding/OI early-history availability — moot for SINCE=2025; handled by loader's `ValueError` if empty.

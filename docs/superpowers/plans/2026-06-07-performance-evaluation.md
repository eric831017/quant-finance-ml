# 05-Performance-Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the 05-performance-evaluation learning notebook covering five directions (net-of-cost evaluation, multi-metric panel, Sharpe bootstrap CI, CPCV Sharpe distribution, DSR + PBO) on top of an extended `shared/metrics.py`, so the user can answer the four open questions from 04 with rigorous statistical evidence.

**Architecture:** Extend `shared/metrics.py` with five asset-neutral rulers (sortino/calmar/mar_ratio/ulcer_index/profit_factor). Self-contained notebook (`notebooks/05-performance-evaluation/`) rebuilds the 04-style pipeline, then introduces a `STRATEGY_GRID` of ~12 bar-level returns series, and applies five analysis cells (cost / multi-metric / bootstrap CI / CPCV / DSR+PBO). Topic-level algorithms (bootstrap, CPCV, DSR, PBO) stay in the notebook per project rule.

**Tech Stack:** Python 3.11, pandas, numpy, scikit-learn, matplotlib, Jupyter (nbformat 4). Normal CDF/ICDF via `scipy.stats.norm` (scipy is a transitive sklearn dep, reliably available). `shared/` modules used: `data_loader`, `experiment_log`, extended `metrics`.

**Project rule (overrides skill default):** This repo forbids unit tests (`docs/phase-1-spec.md`). No pytest/test files are created. Verification = running cells/scripts and observing output and charts. The one-off `python -c` smoke checks below are manual checks, not committed test suites.

**Phase 2 labor division:** Implementer writes runnable cell code + charts; parameters are exposed at the top of each section for the user to tune; `log_change()` lives only in the final cell.

---

## File Structure

- Modify: `shared/metrics.py` — extend with `sortino`, `calmar`, `mar_ratio`, `ulcer_index`, `profit_factor`; expand `summary()` dict; preserve existing four functions.
- Create: `notebooks/05-performance-evaluation/NOTES.md` — learning goals + graduation checklist, pre-seeded (mirrors 01-04). `log_change()` appends below the separator.
- Create: `notebooks/05-performance-evaluation/example_performance_evaluation.ipynb` — 10 logical cells:
  - Cell 0 (md): title + 前情提要
  - Cell 0b (md): 我預期會看到什麼
  - Cell 1 (code): 前情提要 pipeline → `events`
  - Cell 2 (code): strategy factory + `STRATEGY_GRID`
  - Cell 3 (code): direction 1 — net-of-cost evaluation
  - Cell 4 (code): direction 3 — multi-metric panel
  - Cell 5 (code): direction 2 — block bootstrap Sharpe CI
  - Cell 6 (code): direction 4 — CPCV Sharpe distribution (returns-layer)
  - Cell 7 (code): direction 5 — DSR + PBO
  - Cell 8 (code): summary 數字（key_numbers 印出）
  - Cell 9 (code): `log_change()` —— 獨立一格，使用者調參後**獨立執行**這一格做紀錄

All topic algorithms (bootstrap, CPCV, DSR, PBO) live inside the notebook per project constraint #1. Only the asset-neutral rulers go to `shared/metrics.py`.

---

## Task 1: Extend `shared/metrics.py` with five new rulers

**Files:**
- Modify: `shared/metrics.py`

- [ ] **Step 1: Replace the file with the extended version**

The new content adds five functions and updates `summary()`. Preserve the existing four functions verbatim.

```python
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
    """Annualized Sortino ratio: excess mean / down-side stdev.

    Only deviations BELOW the minimum acceptable return (MAR, per period) count
    toward the denominator, so up-side volatility doesn't penalize the score.
    """
    r = returns.dropna()
    if len(r) < 2:
        return float("nan")
    mar_per = mar / periods_per_year
    excess = r - mar_per
    downside = excess[excess < 0]
    if len(downside) < 1 or downside.std(ddof=1) == 0:
        return float("nan")
    return float(excess.mean() / downside.std(ddof=1) * np.sqrt(periods_per_year))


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
    """RMS of percent drawdowns. Penalises persistent drawdown, not just the deepest."""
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

    Includes the four risk-adjusted ratios added in topic 05.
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
```

- [ ] **Step 2: Smoke-check the extensions (manual, not committed)**

Run:
```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && python -c "
import pandas as pd, numpy as np, math
from shared.metrics import (equity_curve, sharpe, max_drawdown, summary,
                            sortino, calmar, mar_ratio, ulcer_index, profit_factor)
np.random.seed(0)
r = pd.Series(np.random.normal(0.0005, 0.01, 252*5))  # 5 years of daily-ish
eq = equity_curve(r)
print('sortino:', round(sortino(r, periods_per_year=252), 4))
print('calmar :', round(calmar(r, periods_per_year=252), 4))
print('mar    :', round(mar_ratio(r, periods_per_year=252, mar=0.02), 4))
print('ulcer  :', round(ulcer_index(eq), 4))
print('pf     :', round(profit_factor(r), 4))
s = summary(r, periods_per_year=252)
assert set(s.keys()) == {'total_return','sharpe','sortino','calmar','mar_ratio','ulcer_index','profit_factor','max_drawdown','n_periods'}, s.keys()
# empty path
empty = summary(pd.Series([np.nan, np.nan]))
assert empty['n_periods'] == 0
import math; assert math.isnan(empty['sortino']) and math.isnan(empty['calmar'])
print('OK')
"
```
Expected: prints sortino/calmar/mar/ulcer/pf as positive-ish floats, then `OK`.

- [ ] **Step 3: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add shared/metrics.py && git commit -m "feat: extend shared/metrics.py with sortino/calmar/mar_ratio/ulcer_index/profit_factor"
```

---

## Task 2: Pre-seed `notebooks/05-performance-evaluation/NOTES.md`

**Files:**
- Create: `notebooks/05-performance-evaluation/NOTES.md`

- [ ] **Step 1: Write NOTES.md** (verbatim)

```markdown
# 05 · Performance Evaluation

> 焦點：**把 04 的最小量尺長成完整工具箱**。
> 你 04 留下四個 Sharpe 答不出來的疑問——這個主題給你五種互補的測法把它們收掉，
> 並建立「下個主題加新特徵之前，要拿哪把尺判斷它真有用」的反射動作。

---

## 學習目標

### 根本問題

04 的最小量尺（Sharpe + 權益曲線 + max DD）回答了「比過 fixed 沒？」這一題，
但你 06-06 / 06-04 / 05-26 / 結業檢核最後一項留下的四個疑問都不在它涵蓋範圍：

1. **手續費衝擊** — 「STEP 0.5 省 40% 手續費 vs 0.25 省 2%」哪個 net 之後真的最好？
2. **「平滑」量化** — conf 比 fixed 平滑，可是 Sharpe 看不出來；該用哪些指標？
3. **單點 Sharpe 的誤差** — Sharpe 0.348 vs −2.668 真的差很多，還是兩個都在噪音範圍？
4. **過擬合** — 一年 40 筆勝率 65% / 跑過 N 組參數最好那組 = 真技還是抽中好籤？

五個方向各打一題：

| 方向 | 工具 | 打哪題 |
|---|---|---|
| 1 | Net-of-cost evaluation | 1 |
| 2 | Block bootstrap Sharpe CI | 3 |
| 3 | 多指標面板（Sortino/Calmar/MAR/Ulcer/Profit Factor）| 2 |
| 4 | CPCV Sharpe 分佈 | 3, 4 |
| 5 | Deflated Sharpe Ratio + PBO via CSCV | 4 |

### Schema 升級

04 的 `pnl_*` 是**事件層**（index=t0）；05 從 Cell 2 起改為**bar 層**（index=close.index），
這樣手續費、CPCV、Sortino/Calmar 才能吃到正確的時間序列。樣本數從 ~8000 events 變
~21000 bars，未持倉時段 return = 0（不影響 Sharpe，但分母波動會略低）。

### 協作分工（Phase 2 沿用）

程式碼由 AI 先做出，你專注在**調參**與**判讀分佈圖**。每段的可調參數開在 Cell 最上方。
log_change() 在最後一個 cell，你調參後自己記錄。

---

## 結業檢核表

完成下列全部才能進入 06-特徵工程：

- [ ] 我能算手續費衝擊後的 net Sharpe，並說出我 06-06 跑的 STEP {0.5, 0.4, 0.3, 0.25} 試驗，淨值之後真正最好的是哪一個——以及它跟原本 gross 看誰最好是否不同。
- [ ] 我能看著 Sortino/Calmar/Ulcer 表，用一句話量化我 06-04「conf 比較平滑」的觀察：在 Calmar 上是 X 倍提升、在 Ulcer 上低 Y%。
- [ ] 我能畫出 fixed 和 conf 的 Sharpe 95% CI，並回答 05-26「差很多是真的還是運氣」——兩條 CI 重疊與否，以及這意味著什麼。
- [ ] 我能用 CPCV 跑出 fixed 與 conf 的 Sharpe 分佈，並說出兩個分佈中位數的差距是不是大於各自的 IQR。
- [ ] 我能用 DSR 校正我跑過的 ~12 組策略，說出最高 Sharpe 扣除多重比較後是否還顯著（p < 0.05）。
- [ ] 我能算 PBO，並用一句話解釋我這族策略「IS 贏家 OOS 輸的機率」是多少，落在哪個過擬合等級。
- [ ] （承接 06）我能說出在加新特徵之前，要用哪個指標／檢驗來判斷新特徵真有貢獻——以及把 06 加完特徵後，要回頭重跑 05 的哪三件事。

---

## 實驗記錄

下方由 `log_change()` 自動 append，請勿手動編輯這條分隔線之上的內容。

---
```

- [ ] **Step 2: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/05-performance-evaluation/NOTES.md && git commit -m "docs: pre-seed 05-performance-evaluation NOTES with goals and graduation checklist"
```

---

## Task 3: Create the notebook skeleton + Cells 0 / 0b / 1 (pipeline)

**Files:**
- Create: `notebooks/05-performance-evaluation/example_performance_evaluation.ipynb`

- [ ] **Step 1: Create an empty valid notebook skeleton**

Write this exact JSON to `notebooks/05-performance-evaluation/example_performance_evaluation.ipynb`:

```json
{
 "cells": [],
 "metadata": {
  "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
  "language_info": {"name": "python", "version": "3.11"}
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
```

- [ ] **Step 2: Insert Cell 0 (markdown intro) via NotebookEdit (`edit_mode: insert`, `cell_type: markdown`)**

```markdown
# 05 · Performance Evaluation

把 04 的最小量尺長成完整工具箱。五個方向對應 04 留下的四個疑問：

1. **Net-of-cost evaluation** — 手續費灌進權益後，STEP 表的最佳值會不會移？
2. **多指標面板** — Sortino/Calmar/MAR/Ulcer/Profit Factor 量化「conf 比較平滑」。
3. **Sharpe 信賴區間** — block bootstrap，回答「差很多是真的還是運氣」。
4. **CPCV Sharpe 分佈** — 把單點 Sharpe 升級成分佈。
5. **DSR + PBO** — 多重比較校正 + 過擬合機率。

**Schema 變化**：從 Cell 2 起 returns 是**bar 層**（index=close.index）而非 04 的事件層。
這樣 fee × turnover、CPCV 切時間、Sortino/Calmar 才會吃到正確的時間序列。

調參請改 Cell 1 / Cell 2 / 各分析 cell 最上方的參數區，由上往下重跑。
```

- [ ] **Step 3: Insert Cell 0b (markdown 我預期會看到什麼) via NotebookEdit (`edit_mode: insert`, `cell_type: markdown`, after Cell 0)**

```markdown
## 我預期會看到什麼

> repo 工作流要求：跑（或調參重跑）**之前**先填這格，跑完才能對照「直覺有沒有被校準」。

- 我預期 net-of-cost 後 STEP 最佳值會（往大／往小）移，因為：______
- 我預期 conf 的 Sortino 相對 fixed 會（高／低／差不多），因為：______
- 我預期 fixed 與 conf 的 Sharpe 95% CI（重疊／分離），所以差距是（噪音／真實）：______
- 我預期 CPCV Sharpe 分佈寬度比起單點，會讓我（更／不那麼）相信原本結論：______
- 我預期 PBO 落在（< 30% / 30~70% / > 70%）區間：______
```

- [ ] **Step 4: Insert Cell 1 (code, pipeline) via NotebookEdit (`edit_mode: insert`, `cell_type: code`)**

Same pipeline as 04 (compact reproduction). Code verbatim:

```python
# ============================================================
# Cell 1 — 前情提要 pipeline：產出 events (side, ret, p, meta_label)
# ============================================================
import sys, math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

# import shared/ (notebook cwd is this folder; repo root is two up)
sys.path.append(str(Path.cwd().parent.parent))
from shared.data_loader import load_ohlcv
from shared.metrics import (
    equity_curve, sharpe, max_drawdown, summary,
    sortino, calmar, mar_ratio, ulcer_index, profit_factor,
)
from shared.experiment_log import log_change

# ---------------- 可調參數區 ----------------
SINCE      = "2024-01-01"   # 資料起點 (>= SINCE)
UNTIL      = None           # 資料截止；None=到最新。設 "YYYY-MM-DD" 截止（上界不含當日）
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
print(f"loaded {len(px)} bars: "
      f"{px.index.min() if len(px) else None} -> {px.index.max() if len(px) else None}")

_MIN_BARS = SLOW_MA + T1_BARS + 100
if len(px) < _MIN_BARS:
    raise ValueError(
        f"SINCE={SINCE}, UNTIL={UNTIL} 只切出 {len(px)} 根 K 線（需要 >= {_MIN_BARS}）。"
        f" 區間可能落在 data/ 快取範圍外或太窄。請放寬 SINCE/UNTIL，"
        f" 或執行 load_ohlcv('BTC/USDT', '1h', since=SINCE, refresh=True) 重新下載更多資料。"
    )

close = px["close"].astype(float)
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


def purged_kfold_oof(X, y, t1, n_splits, embargo_pct, make_model):
    idx = X.index; n = len(idx)
    bounds = np.linspace(0, n, n_splits + 1).astype(int)
    embargo = int(n * embargo_pct)
    oof = pd.Series(np.nan, index=idx, dtype=float)
    idx_series = idx.to_series()
    for k in range(n_splits):
        a, b = bounds[k], bounds[k + 1]
        test_idx = idx[a:b]
        t_lo, t_hi = test_idx.min(), test_idx.max()
        keep = pd.Series(True, index=idx)
        keep.iloc[a:b] = False
        overlap = (t1.reindex(idx) >= t_lo) & (idx_series <= t_hi)
        keep &= ~overlap.values
        keep.iloc[b:min(b + embargo, n)] = False
        ytr = y[keep.values]
        if ytr.nunique() < 2:
            continue
        model = make_model().fit(X[keep.values], ytr)
        oof.loc[test_idx] = model.predict_proba(X.loc[test_idx])[:, 1]
    return oof


fast = close.rolling(FAST_MA).mean()
slow = close.rolling(SLOW_MA).mean()
side = np.sign(fast - slow)

tb = triple_barrier(close, vol, T1_BARS, PT_MULT, SL_MULT)
ev = tb.join(side.rename("side"))
ev = ev[(ev["side"] != 0) & ev["side"].notna()]
# 注意：ret 是帶方向的實現報酬，sign(ret) 幾乎等於 meta_label —— 絕不可當特徵（會洩漏標籤）
ev["meta_label"] = ((ev["ret"] * ev["side"]) > 0).astype(int)

feat = pd.DataFrame(index=close.index)
feat["ret_1"] = ret
feat["ret_6"] = close.pct_change(6)
feat["vol"] = vol
feat["ma_gap"] = (fast - slow) / close
X_all = feat.reindex(ev.index).dropna()
ev = ev.loc[X_all.index]
y = ev["meta_label"]

ev["p"] = purged_kfold_oof(
    X_all, y, ev["t1"], N_SPLITS, EMBARGO,
    lambda: RandomForestClassifier(n_estimators=RF_TREES, random_state=0, n_jobs=-1),
)

events = ev.dropna(subset=["p"])[["t1", "side", "ret", "p", "meta_label"]].copy()
print(f"events: {len(events)} rows")
print(events.head())
print("p describe:\n", events["p"].describe())
```

- [ ] **Step 5: Run the notebook and verify**

Run:
```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/05-performance-evaluation && ../../.venv/bin/jupyter nbconvert --to notebook --execute --inplace example_performance_evaluation.ipynb --ExecutePreprocessor.timeout=900
```
Expected: exits 0; Cell 1 output shows `events: <N> rows` with N in the thousands and `p` describe roughly in [0, 1].

- [ ] **Step 6: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/05-performance-evaluation/example_performance_evaluation.ipynb && git commit -m "feat: add 05-performance-evaluation notebook skeleton and pipeline cell"
```

---

## Task 4: Cell 2 — strategy factory + STRATEGY_GRID

**Files:**
- Modify: `notebooks/05-performance-evaluation/example_performance_evaluation.ipynb` (append code cell)

- [ ] **Step 1: Insert Cell 2 (code) via NotebookEdit (`edit_mode: insert`)**

```python
# ============================================================
# Cell 2 — 策略工廠 + STRATEGY_GRID
#   把「events + 一組下注參數 → bar 層 returns + position」抽出來。
#   下游每個分析 cell 都吃同一個 dict，避免重複建。
# ============================================================
from matplotlib.collections import LineCollection  # （後續 cell 用得到，先 import）

# ---- prob -> size（empty-safe；同 04 Cell 2）----
def _phi(x):
    x = np.asarray(x, dtype=float)
    return 0.5 * (1.0 + np.vectorize(math.erf, otypes=[float])(x / math.sqrt(2.0)))

def prob_to_size(p, side, clip=1.0):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    z = (p - 0.5) / np.sqrt(p * (1.0 - p))
    m = 2.0 * _phi(z) - 1.0
    return np.clip(m, -clip, clip) * np.asarray(side, dtype=float)

# ---- averaging active bets：同 04 Cell 3 邏輯 ----
def avg_active_bets(events_in, index, size_col="size_used"):
    pos = pd.Series(0.0, index=index)
    cnt = pd.Series(0.0, index=index)
    for t0, row in events_in.iterrows():
        seg = (index >= t0) & (index <= row["t1"])
        pos.loc[seg] += row[size_col]
        cnt.loc[seg] += 1.0
    return (pos / cnt.replace(0.0, np.nan)).fillna(0.0)

def discretize(signal, step):
    if step is None or step <= 0:
        return signal.copy()
    return (signal / step).round() * step

# ---- 位置快取：12 個策略只共用 4 種「pre-discretize」位置 ----
_pos_cache = {}

def _get_position(events_base, close, *, allow_short, size_clip, fixed):
    """Return continuous (pre-discretization) bar-level position. Cached by (allow_short, size_clip, fixed)."""
    key = ("fixed",) if fixed else ("conf", allow_short, size_clip)
    if key not in _pos_cache:
        ev = events_base.copy()
        if fixed:
            ev["size_used"] = ev["side"].astype(float)
        else:
            ev["size_used"] = prob_to_size(ev["p"], ev["side"], clip=size_clip)
            if not allow_short:
                ev["size_used"] = ev["size_used"].clip(lower=0.0)
        _pos_cache[key] = avg_active_bets(ev, close.index)
    return _pos_cache[key]

def build_strategy(events_base, close, *, step=None, allow_short=True,
                   size_clip=1.0, fixed=False):
    """Build a bar-level returns + position for a strategy variant.

    Returns dict {'returns': pd.Series, 'position': pd.Series}, both indexed by close.index.
    Returns are computed as lagged position × bar return (上一根倉位 × 本根報酬)，
    avoiding t1 雙計並讓 turnover-based 手續費可算。
    """
    pos = _get_position(events_base, close,
                        allow_short=allow_short, size_clip=size_clip, fixed=fixed)
    pos_d = discretize(pos, step)
    bar_ret = close.pct_change().fillna(0.0)
    returns = (pos_d.shift(1).fillna(0.0) * bar_ret).rename("ret")
    return {"returns": returns, "position": pos_d}

# ---- 展開 STRATEGY_GRID（~12 變體）----
STRATEGY_GRID = {
    "fixed":              build_strategy(events, close, fixed=True),
    "conf":               build_strategy(events, close),
    "conf_long_only":     build_strategy(events, close, allow_short=False),
    "conf_disc_0.25":     build_strategy(events, close, step=0.25),
    "conf_disc_0.50":     build_strategy(events, close, step=0.50),
    "conf_disc_0.75":     build_strategy(events, close, step=0.75),
    "conf_disc_1.00":     build_strategy(events, close, step=1.00),
    "conf_LS_disc_0.25":  build_strategy(events, close, step=0.25, allow_short=False),
    "conf_LS_disc_0.50":  build_strategy(events, close, step=0.50, allow_short=False),
    "conf_LS_disc_0.75":  build_strategy(events, close, step=0.75, allow_short=False),
    "conf_LS_disc_1.00":  build_strategy(events, close, step=1.00, allow_short=False),
    "conf_clip_0.5":      build_strategy(events, close, size_clip=0.5),
}

# 視覺主角：fixed / conf / 一個代表性 disc
NAMED = ["fixed", "conf", "conf_disc_0.50"]

print(f"strategies in grid: {len(STRATEGY_GRID)}")
print(f"pos cache keys (=unique avg_active_bets calls): {list(_pos_cache.keys())}")
print("\n[gross] sharpe / max_dd / n_periods per strategy:")
for k, s in STRATEGY_GRID.items():
    sm = summary(s["returns"])
    print(f"  {k:22s} sharpe={sm['sharpe']:+.3f}  mdd={sm['max_drawdown']:+.4f}  n={sm['n_periods']}")
```

- [ ] **Step 2: Run the notebook and verify**

Run:
```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/05-performance-evaluation && ../../.venv/bin/jupyter nbconvert --to notebook --execute --inplace example_performance_evaluation.ipynb --ExecutePreprocessor.timeout=900
```
Expected: exits 0; Cell 2 prints `strategies in grid: 12`, a position-cache list of 4 keys (1 fixed + 3 conf combos), and 12 gross Sharpe lines (numbers vary with data range). No traceback. Build time ~30-60 seconds.

- [ ] **Step 3: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/05-performance-evaluation/example_performance_evaluation.ipynb && git commit -m "feat: add 05 strategy factory and STRATEGY_GRID (12 variants)"
```

---

## Task 5: Cells 3 + 4 — Net-of-cost + multi-metric panel

Both are easy table/chart cells consuming `STRATEGY_GRID`. Building together keeps one full-notebook execution.

**Files:**
- Modify: `notebooks/05-performance-evaluation/example_performance_evaluation.ipynb` (append two code cells)

- [ ] **Step 1: Insert Cell 3 (code) via NotebookEdit**

```python
# ============================================================
# Cell 3 — 方向 1：Net-of-cost evaluation
#   把 fee × turnover 從 returns 扣掉，看 STEP 表「net 之後誰最好」是否跟 gross 不同。
# ============================================================
# ---------------- 可調 ----------------
FEE_BPS = 4.0   # Binance spot taker ≈ 4 bps = 0.04%。設 0 = 沒手續費的退化驗證
# --------------------------------------

def apply_fee(returns, position, fee_bps):
    turnover = position.diff().abs().fillna(0.0)
    fee = (fee_bps / 10000.0) * turnover
    return returns - fee

# 對全 grid 套手續費 → 給下游所有 cell 用
STRATEGY_GRID_NET = {
    name: apply_fee(s["returns"], s["position"], FEE_BPS)
    for name, s in STRATEGY_GRID.items()
}

# 抽出 conf_disc_* 系列做 STEP vs Sharpe 圖
disc_steps = [None, 0.25, 0.50, 0.75, 1.00]
def _step_to_name(s):
    return "conf" if s is None else f"conf_disc_{s:.2f}"

gross_sharpes = [sharpe(STRATEGY_GRID[_step_to_name(s)]["returns"]) for s in disc_steps]
net_sharpes   = [sharpe(STRATEGY_GRID_NET[_step_to_name(s)]) for s in disc_steps]
x_labels = ["None" if s is None else f"{s:.2f}" for s in disc_steps]

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(x_labels, gross_sharpes, "o-", color="#888", label="gross")
ax.plot(x_labels, net_sharpes, "s--", color="#d97a1d", label=f"net (fee={FEE_BPS} bps)")
ax.set_xlabel("STEP (discretization grid)"); ax.set_ylabel("Sharpe")
ax.set_title("STEP vs Sharpe — gross vs net of fee"); ax.legend(); ax.grid(alpha=.3)
ax.axhline(0, color="k", lw=.5)
plt.tight_layout(); plt.show()

best_gross = disc_steps[int(np.nanargmax(gross_sharpes))]
best_net   = disc_steps[int(np.nanargmax(net_sharpes))]
print(f"best gross STEP = {best_gross}; best net STEP = {best_net}; shifted = {best_gross != best_net}")

print("\nNAMED gross / net Sharpe:")
for name in NAMED:
    g = sharpe(STRATEGY_GRID[name]["returns"])
    n = sharpe(STRATEGY_GRID_NET[name])
    print(f"  {name:22s} gross={g:+.3f}  net={n:+.3f}  drag={g-n:+.3f}")
```

- [ ] **Step 2: Insert Cell 4 (code) via NotebookEdit**

```python
# ============================================================
# Cell 4 — 方向 3：多指標面板（量化「平滑」）
#   Sharpe 抓不到「conf 比 fixed 平滑」這件事；Sortino/Calmar/Ulcer 抓得到。
# ============================================================
# 用 NET returns 做面板（更接近實盤）
panel_rows = {name: summary(STRATEGY_GRID_NET[name]) for name in NAMED}
panel = pd.DataFrame(panel_rows).T

# 排版主要指標
panel_cols = ["sharpe", "sortino", "calmar", "mar_ratio", "ulcer_index", "profit_factor",
              "total_return", "max_drawdown", "n_periods"]
panel = panel[panel_cols]
print(panel.round(4))

# 6 個風險調整指標 bar chart
plot_cols = ["sharpe", "sortino", "calmar", "mar_ratio", "ulcer_index", "profit_factor"]
colors = {"fixed": "#888", "conf": "#3b6ea5", "conf_disc_0.50": "#d97a1d"}
fig, axes = plt.subplots(2, 3, figsize=(15, 7))
for ax, col in zip(axes.flat, plot_cols):
    vals = panel[col].astype(float)
    bar_colors = [colors.get(n, "#666") for n in vals.index]
    vals.plot.bar(ax=ax, color=bar_colors)
    ax.set_title(col); ax.grid(alpha=.3); ax.axhline(0, color="k", lw=.5)
    ax.tick_params(axis="x", rotation=15)
plt.tight_layout(); plt.show()

# 文字判讀提示
def _rel(a, b):
    if b == 0 or np.isnan(b) or np.isnan(a):
        return float("nan")
    return a / b - 1

print("\n判讀（conf 相對 fixed）:")
for col in ["sharpe", "sortino", "calmar", "ulcer_index"]:
    a = panel.loc["conf", col]
    b = panel.loc["fixed", col]
    print(f"  {col:15s} conf={a:+.3f}  fixed={b:+.3f}  conf/fixed-1={_rel(a,b):+.1%}")
print("（若 Sortino/Calmar 提升幅度 >> Sharpe，這就是「平滑」的精確量化。Ulcer 越低越好。）")
```

- [ ] **Step 3: Run the notebook and verify**

Run:
```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/05-performance-evaluation && ../../.venv/bin/jupyter nbconvert --to notebook --execute --inplace example_performance_evaluation.ipynb --ExecutePreprocessor.timeout=900
```
Expected: exits 0; Cell 3 renders STEP-vs-Sharpe line chart and prints best gross/net STEP + per-strategy drag table; Cell 4 prints a 9-column DataFrame and a 6-panel bar grid; no traceback.

- [ ] **Step 4: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/05-performance-evaluation/example_performance_evaluation.ipynb && git commit -m "feat: add 05 net-of-cost cell and multi-metric panel"
```

---

## Task 6: Cell 5 — block bootstrap Sharpe CI

**Files:**
- Modify: `notebooks/05-performance-evaluation/example_performance_evaluation.ipynb` (append code cell)

- [ ] **Step 1: Insert Cell 5 (code) via NotebookEdit**

```python
# ============================================================
# Cell 5 — 方向 2：Block bootstrap Sharpe 95% CI
#   block 長度保留 autocorr 結構（一根 t1 內價格不獨立）。
# ============================================================
# ---------------- 可調 ----------------
N_BOOT    = 1000
BLOCK_LEN = T1_BARS    # 從 Cell 1 繼承
RNG_SEED  = 0
# --------------------------------------

_rng = np.random.default_rng(RNG_SEED)

def block_bootstrap_sharpe(returns, n_boot, block_len,
                           periods_per_year=8760, rng=None):
    """Moving-block bootstrap of Sharpe. Returns np.ndarray of length n_boot."""
    if rng is None:
        rng = np.random.default_rng()
    r = returns.dropna().values
    n = len(r)
    if n < block_len * 2 or block_len < 1:
        return np.array([float("nan")])
    n_blocks = int(np.ceil(n / block_len))
    sharpes = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n - block_len + 1, size=n_blocks)
        sample = np.concatenate([r[s:s+block_len] for s in starts])[:n]
        std = sample.std(ddof=1)
        sharpes[i] = (sample.mean() / std * np.sqrt(periods_per_year)) if std > 0 else float("nan")
    return sharpes

boot_results = {name: block_bootstrap_sharpe(
                    STRATEGY_GRID_NET[name], N_BOOT, BLOCK_LEN, rng=_rng)
                for name in NAMED}

# 分佈直方圖疊圖 + 95% CI 標線
fig, ax = plt.subplots(figsize=(11, 5))
colors_named = {"fixed": "#888", "conf": "#3b6ea5", "conf_disc_0.50": "#d97a1d"}
for name in NAMED:
    samples = boot_results[name]
    ax.hist(samples, bins=50, density=True, alpha=0.45, label=name,
            color=colors_named.get(name, "#666"))
    lo, hi = np.nanpercentile(samples, [2.5, 97.5])
    ax.axvline(lo, color=colors_named.get(name, "#666"), ls=":", lw=1)
    ax.axvline(hi, color=colors_named.get(name, "#666"), ls=":", lw=1)
ax.axvline(0, color="k", lw=.5)
ax.set_xlabel("Sharpe (bootstrap sample)"); ax.set_ylabel("density")
ax.set_title(f"Sharpe block-bootstrap distribution  (n_boot={N_BOOT}, block_len={BLOCK_LEN})")
ax.legend(); ax.grid(alpha=.3)
plt.tight_layout(); plt.show()

print("Sharpe 95% CI:")
for name in NAMED:
    pt = sharpe(STRATEGY_GRID_NET[name])
    samples = boot_results[name]
    lo, hi = np.nanpercentile(samples, [2.5, 97.5])
    print(f"  {name:22s} point={pt:+.3f}  CI=[{lo:+.3f}, {hi:+.3f}]  width={hi-lo:.3f}")

# 兩兩重疊判斷
def _overlap(a, b):
    return (a[0] <= b[1]) and (b[0] <= a[1])
named_cis = {n: tuple(np.nanpercentile(boot_results[n], [2.5, 97.5])) for n in NAMED}
print("\n兩兩 CI 重疊（True = 差距可能只是噪音）:")
for i, a in enumerate(NAMED):
    for b in NAMED[i+1:]:
        print(f"  {a:22s} vs {b:22s}  overlap={_overlap(named_cis[a], named_cis[b])}")
```

- [ ] **Step 2: Run the notebook and verify**

Run:
```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/05-performance-evaluation && ../../.venv/bin/jupyter nbconvert --to notebook --execute --inplace example_performance_evaluation.ipynb --ExecutePreprocessor.timeout=900
```
Expected: exits 0; Cell 5 renders three-color KDE/histogram with dotted CI lines; prints point + CI per strategy; prints pairwise overlap table.

- [ ] **Step 3: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/05-performance-evaluation/example_performance_evaluation.ipynb && git commit -m "feat: add 05 block-bootstrap Sharpe CI cell"
```

---

## Task 7: Cell 6 — CPCV Sharpe distribution (returns-layer, combo-level)

**Files:**
- Modify: `notebooks/05-performance-evaluation/example_performance_evaluation.ipynb` (append code cell)

- [ ] **Step 1: Insert Cell 6 (code) via NotebookEdit**

```python
# ============================================================
# Cell 6 — 方向 4：CPCV Sharpe 分佈（returns 層）
#   設計選擇：在這個學習主題裡，CPCV 操作在 returns 層（不是 meta-model 層）。
#   meta 機率只算一次（Cell 1 的 OOF），CPCV 切的是時間軸 → 每組合一個 Sharpe。
#   嚴格 LdP 路徑會把 C(N,K) 個 combo 重組成 paths = K*C(N,K)/N 條獨立路徑；
#   這裡為了學習清晰度，直接用全部 C(N,K) 個 combo Sharpe 當分佈樣本。
#   它們不嚴格獨立（同一個 group 出現在多個 combo），但對分佈視覺化與 PBO 已夠用。
# ============================================================
from itertools import combinations

# ---------------- 可調 ----------------
N_GROUPS     = 6        # 切成幾段
TEST_K       = 2        # 每組合測幾段 → C(6,2)=15 個 combo
EMBARGO_FRAC = 0.01     # 每段測試前的 embargo（佔總 bar 數比例）
# --------------------------------------

def _cpcv_groups(n_obs, n_groups):
    bounds = np.linspace(0, n_obs, n_groups + 1).astype(int)
    return [(int(bounds[i]), int(bounds[i+1])) for i in range(n_groups)]

def cpcv_combo_sharpes(returns, n_groups, test_k, embargo_bars,
                       periods_per_year=8760):
    """Sharpe per test-combo. Returns np.ndarray of length C(n_groups, test_k)."""
    r = returns.dropna()
    n_obs = len(r)
    groups = _cpcv_groups(n_obs, n_groups)
    combos = list(combinations(range(n_groups), test_k))
    out = np.empty(len(combos))
    for ci, combo in enumerate(combos):
        segs = []
        for g in combo:
            start, end = groups[g]
            # embargo: 第一段不削；其餘段測試前削掉 embargo_bars 根
            seg_start = start + (embargo_bars if g > 0 else 0)
            if seg_start < end:
                segs.append(r.iloc[seg_start:end])
        if not segs:
            out[ci] = float("nan"); continue
        combo_ret = pd.concat(segs)
        out[ci] = sharpe(combo_ret, periods_per_year)
    return out

n_obs_total = len(close)
embargo_bars = int(EMBARGO_FRAC * n_obs_total)

# 對全 grid 算 sharpe matrix（給 Cell 7 PBO 用）
sharpe_matrix = {name: cpcv_combo_sharpes(STRATEGY_GRID_NET[name],
                                           N_GROUPS, TEST_K, embargo_bars)
                 for name in STRATEGY_GRID_NET}
SHARPE_MATRIX = pd.DataFrame(sharpe_matrix).T  # rows=strategy, cols=combo
print(f"SHARPE_MATRIX shape: {SHARPE_MATRIX.shape} (strategies x combos)")
print(SHARPE_MATRIX.loc[NAMED].round(3))

# NAMED 三策略 Sharpe 分佈疊圖
fig, ax = plt.subplots(figsize=(11, 5))
colors_named = {"fixed": "#888", "conf": "#3b6ea5", "conf_disc_0.50": "#d97a1d"}
for name in NAMED:
    vals = SHARPE_MATRIX.loc[name].values
    ax.hist(vals, bins=12, alpha=0.5, label=name, color=colors_named.get(name, "#666"))
    ax.axvline(np.nanmedian(vals), color=colors_named.get(name, "#666"), ls=":", lw=1)
ax.axvline(0, color="k", lw=.5)
ax.set_xlabel("Sharpe per CPCV combo")
ax.set_ylabel("count")
ax.set_title(f"CPCV Sharpe distribution  "
             f"(N={N_GROUPS}, K={TEST_K}, C(N,K)={SHARPE_MATRIX.shape[1]} combos)")
ax.legend(); ax.grid(alpha=.3)
plt.tight_layout(); plt.show()

print("\nCPCV Sharpe stats:")
for name in NAMED:
    v = SHARPE_MATRIX.loc[name].values
    med = np.nanmedian(v)
    q1, q3 = np.nanpercentile(v, [25, 75])
    print(f"  {name:22s} median={med:+.3f}  IQR=[{q1:+.3f}, {q3:+.3f}]  width={q3-q1:.3f}")

# 中位數差距 vs IQR 寬度
print("\n中位數差距 vs IQR 寬度（差距 > IQR 表示分佈明顯分離）:")
for i, a in enumerate(NAMED):
    for b in NAMED[i+1:]:
        va = SHARPE_MATRIX.loc[a].values
        vb = SHARPE_MATRIX.loc[b].values
        med_diff = abs(np.nanmedian(va) - np.nanmedian(vb))
        max_iqr = max(np.nanpercentile(va, 75) - np.nanpercentile(va, 25),
                      np.nanpercentile(vb, 75) - np.nanpercentile(vb, 25))
        print(f"  {a:22s} vs {b:22s}  med_diff={med_diff:.3f}  max_IQR={max_iqr:.3f}  "
              f"separated={med_diff > max_iqr}")
```

- [ ] **Step 2: Run the notebook and verify**

Run:
```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/05-performance-evaluation && ../../.venv/bin/jupyter nbconvert --to notebook --execute --inplace example_performance_evaluation.ipynb --ExecutePreprocessor.timeout=900
```
Expected: exits 0; Cell 6 prints SHARPE_MATRIX shape `(12, 15)`, renders distribution histogram for 3 NAMED strategies, prints median + IQR per strategy, and pairwise separation booleans.

- [ ] **Step 3: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/05-performance-evaluation/example_performance_evaluation.ipynb && git commit -m "feat: add 05 CPCV Sharpe distribution cell (returns-layer, combo-level)"
```

---

## Task 8: Cells 7 + 8 + 9 — DSR + PBO + summary + log_change, then full-run verify

**Files:**
- Modify: `notebooks/05-performance-evaluation/example_performance_evaluation.ipynb` (append three code cells)
- Modify: `notebooks/05-performance-evaluation/NOTES.md` (revert the demo log entry appended by full run)

- [ ] **Step 1: Insert Cell 7 (code, DSR + PBO) via NotebookEdit**

```python
# ============================================================
# Cell 7 — 方向 5：Deflated Sharpe Ratio + Probability of Backtest Overfitting
#   DSR：扣除多重比較後的 Sharpe 顯著性 p-value（Bailey & López de Prado, 2014）。
#   PBO via CSCV：IS 贏家在 OOS 輸的機率（López de Prado, 2014）。
# ============================================================
from scipy.stats import norm   # scipy 是 sklearn 的傳遞依賴，環境已有

# ---------------- 可調 ----------------
CSCV_S    = 8     # PBO 把 paths 切成 s 等份（須為偶數）；C(8,4)=70 個 IS/OS 切分
PSY       = 8760  # periods per year (1h × 24 × 365)
# --------------------------------------

# ---- DSR ----
EULER_MASCHERONI = 0.5772156649015329

def deflated_sharpe_pvalue(returns_observed, sharpes_grid, periods_per_year=PSY):
    """Bailey & López de Prado (2014) DSR.

    Returns (p_value, sr_star_annualized, sr_observed_annualized).
    p_value > 0.95 → observed Sharpe 是真實技能；< 0.5 → 看起來像噪音。
    """
    sharpes_grid = np.asarray(sharpes_grid, dtype=float)
    sharpes_grid = sharpes_grid[~np.isnan(sharpes_grid)]
    n = len(sharpes_grid)
    if n < 2:
        return float("nan"), float("nan"), float("nan")
    sigma_sr = float(np.std(sharpes_grid, ddof=1))
    # 期望最大 Sharpe（年化）—— Bailey & LdP 2014, eq.9
    sr_star = sigma_sr * (
        (1.0 - EULER_MASCHERONI) * norm.ppf(1.0 - 1.0 / n)
        + EULER_MASCHERONI * norm.ppf(1.0 - 1.0 / (n * np.e))
    )

    r = returns_observed.dropna()
    T = len(r)
    if T < 30:
        return float("nan"), float(sr_star), float("nan")
    sr_obs = sharpe(returns_observed, periods_per_year)
    if np.isnan(sr_obs):
        return float("nan"), float(sr_star), float("nan")
    # per-period Sharpe for skew/kurt adjustment
    sr_per = sr_obs / np.sqrt(periods_per_year)
    sr_star_per = sr_star / np.sqrt(periods_per_year)
    std_r = r.std(ddof=0)
    skew_r = ((r - r.mean()) ** 3).mean() / (std_r ** 3) if std_r > 0 else 0.0
    kurt_r = ((r - r.mean()) ** 4).mean() / (std_r ** 4) if std_r > 0 else 3.0
    denom_sq = 1.0 - skew_r * sr_per + (kurt_r - 1.0) / 4.0 * sr_per ** 2
    if denom_sq <= 0:
        return float("nan"), float(sr_star), float(sr_obs)
    z = (sr_per - sr_star_per) * np.sqrt(max(T - 1, 1)) / np.sqrt(denom_sq)
    return float(norm.cdf(z)), float(sr_star), float(sr_obs)

# 對網格內最高 Sharpe 的策略算 DSR
grid_sharpes = {name: sharpe(STRATEGY_GRID_NET[name]) for name in STRATEGY_GRID_NET}
grid_sharpes_arr = np.array(list(grid_sharpes.values()))
best_name = max(grid_sharpes, key=lambda k: grid_sharpes[k] if not np.isnan(grid_sharpes[k]) else -np.inf)

dsr_p, sr_star, sr_obs = deflated_sharpe_pvalue(STRATEGY_GRID_NET[best_name],
                                                grid_sharpes_arr, periods_per_year=PSY)
print(f"[DSR] best strategy: {best_name}  observed Sharpe={sr_obs:+.3f}")
print(f"      expected max under null (sr_star) = {sr_star:+.3f}")
print(f"      DSR p-value = {dsr_p:.4f}  -> "
      f"{'significant after multiple-testing correction' if dsr_p > 0.95 else 'NOT significant (looks like noise)'}")
print("      [註] DSR 假設策略間獨立；網格內變體共用 pipeline → 此值為保守估計。")

# ---- PBO via CSCV ----
def pbo_cscv(sharpe_matrix_df, s=CSCV_S):
    """López de Prado (2014) PBO via CSCV.

    sharpe_matrix_df: rows=strategies, cols=paths (CPCV combos).
    Returns (pbo, logits).
    """
    n_strategies, n_paths = sharpe_matrix_df.shape
    if s % 2 != 0:
        raise ValueError("s must be even")
    if n_paths < s:
        raise ValueError(f"need n_paths >= s={s}, got {n_paths}")
    # 把 paths 平均切成 s 等份
    path_groups = np.array_split(np.arange(n_paths), s)
    half = s // 2
    logits = []
    for is_groups in combinations(range(s), half):
        is_paths = np.concatenate([path_groups[g] for g in is_groups])
        os_paths = np.concatenate([path_groups[g] for g in range(s) if g not in is_groups])
        is_sharpe = sharpe_matrix_df.iloc[:, is_paths].mean(axis=1)
        os_sharpe = sharpe_matrix_df.iloc[:, os_paths].mean(axis=1)
        if is_sharpe.isna().all() or os_sharpe.isna().all():
            continue
        best_is = is_sharpe.idxmax()
        os_rank_pct = os_sharpe.rank(pct=True, method="average")[best_is]
        w = float(min(max(os_rank_pct, 1e-9), 1.0 - 1e-9))
        logits.append(np.log(w / (1.0 - w)))
    logits = np.array(logits)
    pbo = float((logits < 0).mean()) if len(logits) else float("nan")
    return pbo, logits

pbo, logits = pbo_cscv(SHARPE_MATRIX, s=CSCV_S)
print(f"\n[PBO via CSCV] s={CSCV_S}, IS/OS splits={len(logits)}")
print(f"      PBO = {pbo:.3f}  -> "
      f"{'low overfitting (good)' if pbo < 0.3 else 'borderline' if pbo < 0.7 else 'high overfitting (策略族不可信)'}")

# logits 分佈直方圖
fig, ax = plt.subplots(figsize=(10, 4))
ax.hist(logits, bins=30, color="#3b6ea5", alpha=.7)
ax.axvline(0, color="k", lw=.8, label="logit=0 (IS-best at OS median)")
ax.set_xlabel("logit(OS rank of IS-best strategy)"); ax.set_ylabel("count")
ax.set_title(f"PBO logits distribution — PBO = P(logit < 0) = {pbo:.3f}")
ax.legend(); ax.grid(alpha=.3)
plt.tight_layout(); plt.show()
```

- [ ] **Step 2: Insert Cell 8 (code, 實驗總結數字) via NotebookEdit**

純粹收集 + 印出關鍵數字。不含 `log_change`（讓使用者可以重跑這格更新數字、不會被誤打進實驗紀錄）。

```python
# ============================================================
# Cell 8 — 實驗總結（關鍵數字；log_change 在 Cell 9 獨立執行）
# ============================================================
key_numbers = {
    "best_net_step":   best_net,
    "best_gross_step": best_gross,
    "fixed_sharpe":    sharpe(STRATEGY_GRID_NET["fixed"]),
    "conf_sharpe":     sharpe(STRATEGY_GRID_NET["conf"]),
    "fixed_ci":        np.nanpercentile(boot_results["fixed"], [2.5, 97.5]).round(3).tolist(),
    "conf_ci":         np.nanpercentile(boot_results["conf"], [2.5, 97.5]).round(3).tolist(),
    "DSR_p":           round(dsr_p, 4),
    "DSR_best":        best_name,
    "PBO":             round(pbo, 3),
}
for k, v in key_numbers.items():
    print(f"  {k:18s} {v}")
```

- [ ] **Step 2b: Insert Cell 9 (code, log_change 獨立格) via NotebookEdit**

**獨立一格，使用者調參後單獨執行這格做紀錄**。Cell 8 的 `key_numbers` 已存進 kernel，這格直接引用。

```python
# ============================================================
# Cell 9 — log_change（獨立格；調參後單獨執行這格做紀錄）
#   填好 why 之後，只跑這一格 → 寫進 NOTES.md 的實驗記錄。
#   不會帶動上游任何 cell 重算。
# ============================================================
log_change(
    what=(
        f"FEE_BPS={FEE_BPS}, N_BOOT={N_BOOT}, BLOCK_LEN={BLOCK_LEN}, "
        f"N_GROUPS={N_GROUPS}, TEST_K={TEST_K}, CSCV_S={CSCV_S}"
    ),
    why="（在這裡寫：你這次調這些參數想驗證什麼假設）",
    observed=(
        f"best net STEP={key_numbers['best_net_step']} vs gross STEP={key_numbers['best_gross_step']}; "
        f"fixed CI={key_numbers['fixed_ci']} vs conf CI={key_numbers['conf_ci']}; "
        f"DSR p={key_numbers['DSR_p']} on best={key_numbers['DSR_best']}; "
        f"PBO={key_numbers['PBO']}。（補上你的解讀）"
    ),
)
```

- [ ] **Step 3: Run the full notebook and verify**

Run:
```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/05-performance-evaluation && ../../.venv/bin/jupyter nbconvert --to notebook --execute --inplace example_performance_evaluation.ipynb --ExecutePreprocessor.timeout=1800
```
Expected: exit 0; Cell 7 prints DSR p-value (a float in [0,1]), sr_star/sr_obs, and PBO (a float in [0,1]) + logits histogram; Cell 8 prints the 9-row `key_numbers` table; Cell 9 emits a fresh `log_change` entry block.

Then check NOTES.md got the demo `### <timestamp>` block appended:
```bash
tail -n 8 /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/05-performance-evaluation/NOTES.md
```
Expected: shows a single `### <timestamp>` block with the parameter line.

- [ ] **Step 4: Revert the demo log entry from NOTES.md**

The full run appends one demo `log_change` block. Remove that trailing block so the user starts clean. Verify with:
```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git diff notebooks/05-performance-evaluation/NOTES.md
```
Expected: only the demo block is removed; everything above the final `---` separator is unchanged.

- [ ] **Step 5: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/05-performance-evaluation/example_performance_evaluation.ipynb notebooks/05-performance-evaluation/NOTES.md && git commit -m "feat: add 05 DSR + PBO, summary, and standalone log_change cells"
```

---

## Final Verification

- [ ] **Full clean run from a freshly cleared notebook**

Run:
```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/05-performance-evaluation && ../../.venv/bin/jupyter nbconvert --to notebook --execute --inplace example_performance_evaluation.ipynb --ExecutePreprocessor.timeout=1800 && echo "FULL RUN OK"
```
Expected: `FULL RUN OK`, all 9 code cells produce charts/output, no traceback. Total runtime ~2-4 minutes depending on data range.

- [ ] **Graduation-checklist reachability check (manual read)**

Open `notebooks/05-performance-evaluation/NOTES.md` and confirm each checklist item maps to a notebook output:
- 手續費衝擊後 net STEP / gross STEP 不同 → Cell 3
- Sortino/Calmar/Ulcer 量化「平滑」→ Cell 4
- fixed vs conf Sharpe 95% CI → Cell 5
- CPCV 分佈中位數差距 vs IQR → Cell 6
- DSR p-value 多重比較校正後是否顯著 → Cell 7
- PBO IS 贏家 OOS 輸的機率 → Cell 7

- [ ] **Confirm `shared/metrics.py` only additions, no removals**:
```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git log --oneline -n 1 -- shared/metrics.py && git diff HEAD~6 HEAD -- shared/metrics.py | head -40
```
Expected: the most recent metrics.py commit is from Task 1; diff shows only added lines + an updated `summary()` body (existing 4 functions intact).

---

## Notes for the implementer

- **Notebook cwd** is the notebook's folder. `sys.path.append(Path.cwd().parent.parent)` reaches the repo root; `log_change()` targets the correct NOTES.md.
- **First run reads the cached parquet** (data was refreshed earlier in the project to cover 2023-01-01 → present); no network needed.
- **scipy is a transitive sklearn dependency**, reliably available — `from scipy.stats import norm` works without adding to `requirements.txt`.
- **Cell 2 builds 12 strategies via 4 unique `avg_active_bets` calls** (cached). Build time ≈ 30-60s on the first run; cached in subsequent cells.
- **CPCV in this notebook is at the returns layer**, deliberately (per spec section 6 risk note). Do not refactor to per-fold meta-model retraining.
- **DSR scipy.stats.norm.ppf** can yield extreme values for very small `n`; the implementation guards `n >= 2`. No further guards needed.
- **Do not move bootstrap / CPCV / DSR / PBO into `shared/`** — they are the learning content and must stay in the notebook (project constraint #1).

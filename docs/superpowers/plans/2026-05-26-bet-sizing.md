# 04-Bet-Sizing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the 04-bet-sizing learning notebook (LdP bet-sizing methods 1+2+3) plus a minimal asset-neutral performance ruler, so the user can tune parameters and see — via charts and Sharpe — whether confidence-based sizing beats fixed sizing.

**Architecture:** A new `shared/metrics.py` provides equity curve / Sharpe / max-drawdown (the "minimal ruler"). A self-contained notebook (`notebooks/04-bet-sizing/`) rebuilds a compact primary→triple-barrier→meta pipeline (option A, no import from 03), then implements the three bet-sizing methods with visual comparisons. Code is written by the implementer; the user owns parameter tuning.

**Tech Stack:** Python 3.11, pandas, numpy, scikit-learn, matplotlib, Jupyter (nbformat 4). Normal CDF via `math.erf` (no scipy dependency). `shared/` modules: `data_loader`, `experiment_log`, new `metrics`.

**Project rule (overrides skill default):** This repo forbids unit tests (`docs/phase-1-spec.md`). No pytest/test files are created. Verification is done by **running cells / scripts and observing output and charts**. The one-off `python -c` smoke checks below are manual checks, not committed test suites.

**Phase 2 labor division:** Implementer writes runnable cell code + charts; parameters are exposed at the top of each section for the user to tune; `log_change()` lives only in the final cell.

---

## File Structure

- Create: `shared/metrics.py` — asset-neutral ruler: `equity_curve`, `sharpe`, `max_drawdown`, `summary`. ~45 lines. Depends only on numpy/pandas.
- Create: `notebooks/04-bet-sizing/NOTES.md` — learning goals + graduation checklist, pre-seeded (mirrors 01-03). `log_change()` appends below the separator.
- Create: `notebooks/04-bet-sizing/example_bet_sizing.ipynb` — logical cells:
  - Cell 0 (md): title + "前情提要" intro
  - Cell 0b (md): "我預期會看到什麼" — repo workflow requirement (README step 2), user fills before each tuning run
  - Cell 1 (code): params + pipeline → `events` DataFrame
  - Cell 2 (code): method 1 prob→size + fixed-vs-confidence equity comparison
  - Cell 3 (code): method 2 averaging active bets → net position
  - Cell 4 (code): method 3 discretization + turnover comparison
  - Cell 5 (code): formula sanity check (p vs size)
  - Cell 6 (code): summary + `log_change()`

The pipeline helper functions (triple barrier, purged-kfold OOF) live **inside the notebook** (Cell 1), not in `shared/` — they are compact reproductions of the user's Phase 1 work and must stay in the notebook per project constraint #1. Only the asset-neutral ruler goes to `shared/`.

---

## Task 1: Create `shared/metrics.py` (minimal ruler)

**Files:**
- Create: `shared/metrics.py`

- [ ] **Step 1: Write the module**

```python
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
    """Cumulative equity from per-period simple returns, starting at 1.0."""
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
    eq = equity_curve(returns)
    return {
        "total_return": float(eq.iloc[-1] - 1.0),
        "sharpe": sharpe(returns, periods_per_year),
        "max_drawdown": max_drawdown(eq),
        "n_periods": int(returns.notna().sum()),
    }
```

- [ ] **Step 2: Smoke-check the module (manual, not a committed test)**

Run:
```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && python -c "
import pandas as pd, numpy as np
from shared.metrics import equity_curve, sharpe, max_drawdown, summary
r = pd.Series([0.01, -0.02, 0.03, -0.01, 0.0])
eq = equity_curve(r)
print('equity tail:', round(eq.iloc[-1], 5))
print('sharpe:', round(sharpe(r, periods_per_year=252), 4))
print('mdd:', round(max_drawdown(eq), 5))
print('summary keys:', sorted(summary(r).keys()))
assert abs(eq.iloc[-1] - (1.01*0.98*1.03*0.99*1.0)) < 1e-9
assert max_drawdown(eq) <= 0.0
print('OK')
"
```
Expected: prints numbers and `OK` (no AssertionError).

- [ ] **Step 3: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add shared/metrics.py && git commit -m "feat: add shared/metrics.py minimal performance ruler for Phase 2"
```

---

## Task 2: Pre-seed `notebooks/04-bet-sizing/NOTES.md`

**Files:**
- Create: `notebooks/04-bet-sizing/NOTES.md`

- [ ] **Step 1: Write NOTES.md** (content below, verbatim)

```markdown
# 04 · Bet Sizing

> 焦點：**把信心度變成倉位**。
> 這個主題不是再學一個模型，而是把 03 meta model 輸出的「信心度 p」轉成「下注多大」，
> 並用權益曲線/Sharpe 回答你在 03 留下的疑問：把方向和大小分開，到底有沒有用？

---

## 學習目標

### 根本問題

meta model 給你的是一個機率 p（這個 primary 訊號會不會成真）。
如果你對每個訊號都下一樣大的注，等於把 p=0.51 和 p=0.95 當成一樣 —— 浪費了信心度裡的資訊。
López de Prado 第 10 章的處方分三層：

1. **從機率算大小**：z = (p − 0.5)/√(p(1−p))，size = (2·Φ(z) − 1)·side。信心越高，倉位越大。
2. **平均並行下注**：triple-barrier 事件在時間上會重疊，把同時 active 的 bet 平均成逐時淨倉位。
3. **倉位離散化**：把倉位四捨五入到網格，避免信心度微小變動就頻繁調倉、被手續費吃掉。

### 為什麼要量尺

「信心度下注 vs 固定下注」誰好，不能用勝率看 —— 要用 Sharpe、權益曲線、最大回撤。
本主題內建一把最小量尺（shared/metrics.py）。完整的性能評估（Deflated Sharpe、PBO）留給 05。

### 協作分工（Phase 2）

程式碼由 AI 先做出，你專注在**調參**與**看圖**。每段的可調參數開在 Cell 最上方。
log_change() 在最後一個 cell，你調參後自己記錄。

---

## 結業檢核表

完成下列全部才能進入 05-性能評估：

- [ ] 我能用一句話解釋為什麼把信心度 p 轉成倉位、而非固定下注。
- [ ] 我已用 prob→size，在權益曲線上比較固定 vs 信心度，能說出 Sharpe 差多少。
- [ ] 我已看過 averaging active bets，能描述重疊訊號平均前後的淨倉位差異。
- [ ] 我已調過 discretization 的 step，能展示換手率/成本下降並說出代價。
- [ ] 我能用我資料上的 Sharpe/回撤證據回答 05-25 的疑問「獨立一定比較好嗎」，而不是用勝率。
- [ ] 我能從公式性質說明 prob→size 為什麼正確（邊界 p→0.5→0、p→1→1、單調遞增）。
- [ ] （承接 05）我能說出為什麼「一年 40 筆、勝率 65%」不足以判斷好壞，以及 05 要補哪些指標。

---

## 實驗記錄

下方由 `log_change()` 自動 append，請勿手動編輯這條分隔線之上的內容。

---
```

- [ ] **Step 2: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/04-bet-sizing/NOTES.md && git commit -m "docs: pre-seed 04-bet-sizing NOTES with goals and graduation checklist"
```

---

## Task 3: Create the notebook skeleton + Cell 0/1 (pipeline → `events`)

**Files:**
- Create: `notebooks/04-bet-sizing/example_bet_sizing.ipynb`

- [ ] **Step 1: Create an empty valid notebook skeleton**

Write this exact JSON to `notebooks/04-bet-sizing/example_bet_sizing.ipynb`:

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

- [ ] **Step 2: Insert Cell 0 (markdown intro) using NotebookEdit**

Use NotebookEdit with `cell_type: "markdown"`, `edit_mode: "insert"`, `cell_id` omitted (append), content:

```markdown
# 04 · Bet Sizing

把 03 meta model 的信心度 `p` 轉成倉位大小，並比較「固定下注 vs 信心度下注」。

**前情提要（Cell 1）**：本 notebook 自給自足，不從 03 import。Cell 1 用 `shared/` + 緊湊重跑
primary（MA 交叉）→ triple-barrier 標籤 → meta model（RandomForest，PurgedKFold OOF），
產出 `events`：每個事件的 `side`、實現報酬 `ret`、meta 信心度 `p`、meta 標籤。

調參請改 Cell 1 最上方的參數區，由上往下重跑。
```

- [ ] **Step 2b: Insert Cell 0b (markdown, "我預期會看到什麼") using NotebookEdit**

Use NotebookEdit `cell_type: "markdown"`, `edit_mode: "insert"`, content:

```markdown
## 我預期會看到什麼

> repo 工作流要求：跑（或調參重跑）**之前**先填這格，跑完才能對照「直覺有沒有被校準」。

- 我預期信心度下注的 Sharpe 會（高於／低於）固定下注，因為：______
- 我預期 bet size 分布會集中在：______
- 我預期平均並行下注後，淨倉位會比加總（平滑／不變），因為：______
- 我預期離散化 step=____ 會讓換手率下降約 ____%，代價是：______
```

- [ ] **Step 3: Insert Cell 1 (code, the pipeline) using NotebookEdit**

Use NotebookEdit `cell_type: "code"`, `edit_mode: "insert"`, content:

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
from shared.metrics import equity_curve, sharpe, max_drawdown, summary
from shared.experiment_log import log_change

# ---------------- 可調參數區 ----------------
SINCE      = "2023-01-01"   # 資料起點
EWM_SPAN   = 24             # 波動率 EWM 視窗 (1h bars)
PT_MULT    = 3.0            # 上屏障 = PT_MULT * sigma
SL_MULT    = 3.0            # 下屏障 = SL_MULT * sigma
T1_BARS    = 12             # 時間屏障 (bars)
FAST_MA    = 12             # primary 快線
SLOW_MA    = 48             # primary 慢線
N_SPLITS   = 5              # PurgedKFold 折數
EMBARGO    = 0.01           # embargo 比例
RF_TREES   = 200            # meta model 樹數
# --------------------------------------------

px = load_ohlcv("BTC/USDT", "1h", since=SINCE)
close = px["close"].astype(float)
ret = close.pct_change()
vol = ret.ewm(span=EWM_SPAN).std()


def triple_barrier(close, vol, t1_bars, pt, sl):
    """First-touch triple barrier. Returns t1, bin (+1/-1/0), ret at touch."""
    arr = close.to_numpy()
    idx = close.index
    n = len(arr)
    rows = []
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
                touch_j, bin_ = j, 1
                break
            if arr[j] <= dn:
                touch_j, bin_ = j, -1
                break
        rows.append((idx[i], idx[touch_j], bin_, arr[touch_j] / arr[i] - 1.0))
    return pd.DataFrame(rows, columns=["t0", "t1", "bin", "ret"]).set_index("t0")


def purged_kfold_oof(X, y, t1, n_splits, embargo_pct, make_model):
    """Out-of-fold probabilities with purging (t1 overlap) + embargo."""
    idx = X.index
    n = len(idx)
    bounds = np.linspace(0, n, n_splits + 1).astype(int)
    embargo = int(n * embargo_pct)
    oof = pd.Series(np.nan, index=idx, dtype=float)
    idx_series = idx.to_series()
    for k in range(n_splits):
        a, b = bounds[k], bounds[k + 1]
        test_idx = idx[a:b]
        t_lo, t_hi = test_idx.min(), test_idx.max()
        keep = pd.Series(True, index=idx)
        keep.iloc[a:b] = False                                  # the test block
        overlap = (t1.reindex(idx) >= t_lo) & (idx_series <= t_hi)  # purge t1 overlap
        keep &= ~overlap.values
        keep.iloc[b:min(b + embargo, n)] = False                # embargo after test
        ytr = y[keep.values]
        if ytr.nunique() < 2:
            continue
        model = make_model().fit(X[keep.values], ytr)
        oof.loc[test_idx] = model.predict_proba(X.loc[test_idx])[:, 1]
    return oof


# ---- primary signal: MA cross ----
fast = close.rolling(FAST_MA).mean()
slow = close.rolling(SLOW_MA).mean()
side = np.sign(fast - slow)  # +1 long, -1 short, 0 flat

# ---- events + meta label (was the primary side profitable?) ----
tb = triple_barrier(close, vol, T1_BARS, PT_MULT, SL_MULT)
ev = tb.join(side.rename("side"))
ev = ev[(ev["side"] != 0) & ev["side"].notna()]
ev["meta_label"] = ((ev["ret"] * ev["side"]) > 0).astype(int)

# ---- meta features at t0 ----
feat = pd.DataFrame(index=close.index)
feat["ret_1"] = ret
feat["ret_6"] = close.pct_change(6)
feat["vol"] = vol
feat["ma_gap"] = (fast - slow) / close
X_all = feat.reindex(ev.index).dropna()
ev = ev.loc[X_all.index]
y = ev["meta_label"]

# ---- meta model OOF probabilities (purged) ----
ev["p"] = purged_kfold_oof(
    X_all, y, ev["t1"], N_SPLITS, EMBARGO,
    lambda: RandomForestClassifier(n_estimators=RF_TREES, random_state=0, n_jobs=-1),
)

events = ev.dropna(subset=["p"])[["t1", "side", "ret", "p", "meta_label"]].copy()
print(f"events: {len(events)} rows")
print(events.head())
print("p describe:\n", events["p"].describe())
```

- [ ] **Step 4: Run Cell 1 end-to-end and verify**

Run:
```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/04-bet-sizing && jupyter nbconvert --to notebook --execute --inplace example_bet_sizing.ipynb --ExecutePreprocessor.timeout=600
```
Expected: completes with exit 0. Open the notebook and confirm Cell 1 output shows `events: <N> rows` with N in the hundreds–thousands, a `p` column roughly in [0,1], and no traceback.

- [ ] **Step 5: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/04-bet-sizing/example_bet_sizing.ipynb && git commit -m "feat: add 04-bet-sizing notebook skeleton and pipeline cell"
```

---

## Task 4: Cell 2 — method 1 (prob→size) + fixed-vs-confidence comparison

**Files:**
- Modify: `notebooks/04-bet-sizing/example_bet_sizing.ipynb` (append code cell)

- [ ] **Step 1: Insert Cell 2 (code) using NotebookEdit (`edit_mode: insert`)**

```python
# ============================================================
# Cell 2 — 方法 1：從機率算下注大小，比較 固定 vs 信心度
# ============================================================
# ---------------- 可調參數區 ----------------
SIZE_CLIP = 1.0     # 倉位上下限 (|size| <= SIZE_CLIP)
ALLOW_SHORT = True  # False 時只做多 (size<0 設為 0)
# --------------------------------------------

def _phi(x):
    """Standard normal CDF via erf (no scipy dependency)."""
    x = np.asarray(x, dtype=float)
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))

def prob_to_size(p, side, clip=1.0):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    z = (p - 0.5) / np.sqrt(p * (1.0 - p))
    m = 2.0 * _phi(z) - 1.0          # in (-1, 1), grows with confidence
    return np.clip(m, -clip, clip) * np.asarray(side, dtype=float)

events["size"] = prob_to_size(events["p"], events["side"], clip=SIZE_CLIP)
if not ALLOW_SHORT:
    events.loc[events["size"] < 0, "size"] = 0.0

# per-event directional pnl
events["pnl_fixed"] = events["side"] * events["ret"]      # always +-1 unit
events["pnl_conf"]  = events["size"] * events["ret"]      # confidence-scaled

eq_fixed = equity_curve(events["pnl_fixed"])
eq_conf  = equity_curve(events["pnl_conf"])

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].plot(eq_fixed.index, eq_fixed.values, label="fixed (±1)")
ax[0].plot(eq_conf.index, eq_conf.values, label="confidence-sized")
ax[0].set_title("Equity curve (per-event)"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].hist(events["size"], bins=40)
ax[1].set_title("Bet size distribution"); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.show()

print("fixed     :", {k: round(v, 4) for k, v in summary(events["pnl_fixed"]).items()})
print("confidence:", {k: round(v, 4) for k, v in summary(events["pnl_conf"]).items()})
```

- [ ] **Step 2: Run the notebook and verify**

Run:
```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/04-bet-sizing && jupyter nbconvert --to notebook --execute --inplace example_bet_sizing.ipynb --ExecutePreprocessor.timeout=600
```
Expected: exit 0; Cell 2 renders two charts (equity comparison + size histogram) and prints two summary dicts with `sharpe`/`max_drawdown` keys, no traceback.

- [ ] **Step 3: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/04-bet-sizing/example_bet_sizing.ipynb && git commit -m "feat: add bet-sizing method 1 (prob->size) with fixed-vs-confidence comparison"
```

---

## Task 5: Cell 3 — method 2 (averaging active bets)

**Files:**
- Modify: `notebooks/04-bet-sizing/example_bet_sizing.ipynb` (append code cell)

- [ ] **Step 1: Insert Cell 3 (code)**

```python
# ============================================================
# Cell 3 — 方法 2：平均並行下注 (averaging active bets)
# ============================================================
def avg_active_bets(events, index):
    """At each bar, average the size of all bets whose [t0, t1] covers it."""
    pos = pd.Series(0.0, index=index)
    cnt = pd.Series(0.0, index=index)
    for t0, row in events.iterrows():
        seg = (index >= t0) & (index <= row["t1"])
        pos.loc[seg] += row["size"]
        cnt.loc[seg] += 1.0
    return (pos / cnt.replace(0.0, np.nan)).fillna(0.0)

# raw stacked position (sum, not averaged) for contrast
def sum_active_bets(events, index):
    pos = pd.Series(0.0, index=index)
    for t0, row in events.iterrows():
        pos.loc[(index >= t0) & (index <= row["t1"])] += row["size"]
    return pos

net_pos = avg_active_bets(events, close.index)
raw_pos = sum_active_bets(events, close.index)

fig, ax = plt.subplots(figsize=(13, 4))
ax.plot(raw_pos.index, raw_pos.values, alpha=.4, label="summed (overlapping)")
ax.plot(net_pos.index, net_pos.values, label="averaged net position")
ax.set_title("Active-bet position: summed vs averaged"); ax.legend(); ax.grid(alpha=.3)
plt.tight_layout(); plt.show()

print("max |summed| :", round(raw_pos.abs().max(), 3))
print("max |averaged|:", round(net_pos.abs().max(), 3))
print("turnover summed :", round(raw_pos.diff().abs().sum(), 2))
print("turnover averaged:", round(net_pos.diff().abs().sum(), 2))
```

- [ ] **Step 2: Run the notebook and verify**

Run:
```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/04-bet-sizing && jupyter nbconvert --to notebook --execute --inplace example_bet_sizing.ipynb --ExecutePreprocessor.timeout=600
```
Expected: exit 0; Cell 3 renders the summed-vs-averaged position chart; `max |averaged|` <= `max |summed|`; prints two turnover numbers; no traceback.

- [ ] **Step 3: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/04-bet-sizing/example_bet_sizing.ipynb && git commit -m "feat: add bet-sizing method 2 (averaging active bets)"
```

---

## Task 6: Cell 4 — method 3 (discretization)

**Files:**
- Modify: `notebooks/04-bet-sizing/example_bet_sizing.ipynb` (append code cell)

- [ ] **Step 1: Insert Cell 4 (code)**

```python
# ============================================================
# Cell 4 — 方法 3：倉位離散化 (discretization)
# ============================================================
# ---------------- 可調參數區 ----------------
STEP = 0.25   # 倉位網格大小；越大換手越少、精細度越差
# --------------------------------------------

def discretize(signal, step):
    if step <= 0:
        return signal.copy()
    return (signal / step).round() * step

net_pos_disc = discretize(net_pos, STEP)

fig, ax = plt.subplots(figsize=(13, 4))
ax.plot(net_pos.index, net_pos.values, alpha=.5, label="continuous")
ax.plot(net_pos_disc.index, net_pos_disc.values, label=f"discretized (step={STEP})")
ax.set_title("Net position: continuous vs discretized"); ax.legend(); ax.grid(alpha=.3)
plt.tight_layout(); plt.show()

turn_cont = net_pos.diff().abs().sum()
turn_disc = net_pos_disc.diff().abs().sum()
fidelity_loss = (net_pos - net_pos_disc).abs().mean()
print("turnover continuous :", round(turn_cont, 2))
print("turnover discretized:", round(turn_disc, 2))
print("turnover reduction  :", f"{(1 - turn_disc / turn_cont) * 100:.1f}%")
print("avg |position error| (fidelity cost):", round(fidelity_loss, 4))
```

- [ ] **Step 2: Run the notebook and verify**

Run:
```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/04-bet-sizing && jupyter nbconvert --to notebook --execute --inplace example_bet_sizing.ipynb --ExecutePreprocessor.timeout=600
```
Expected: exit 0; Cell 4 renders continuous-vs-discretized chart; `turnover discretized` <= `turnover continuous`; prints reduction % and fidelity cost; no traceback.

- [ ] **Step 3: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/04-bet-sizing/example_bet_sizing.ipynb && git commit -m "feat: add bet-sizing method 3 (discretization) with turnover comparison"
```

---

## Task 7: Cell 5 — formula sanity check (p vs size)

**Files:**
- Modify: `notebooks/04-bet-sizing/example_bet_sizing.ipynb` (append code cell)

- [ ] **Step 1: Insert Cell 5 (code)**

```python
# ============================================================
# Cell 5 — 健全性檢查：prob -> size 的公式性質
# ============================================================
pp = np.linspace(0.01, 0.99, 99)
ss = prob_to_size(pp, np.ones_like(pp), clip=SIZE_CLIP)  # side=+1

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(pp, ss)
ax.axhline(0, color="k", lw=.6); ax.axvline(0.5, color="k", lw=.6, ls="--")
ax.set_xlabel("meta probability p"); ax.set_ylabel("bet size (side=+1)")
ax.set_title("prob -> size: boundary & monotonicity"); ax.grid(alpha=.3)
plt.tight_layout(); plt.show()

mid = prob_to_size([0.5], [1], clip=SIZE_CLIP)[0]
hi  = prob_to_size([0.999], [1], clip=SIZE_CLIP)[0]
monotonic = bool(np.all(np.diff(ss) >= -1e-12))
print(f"size at p=0.5  : {mid:.6f} (expect ~0)")
print(f"size at p->1   : {hi:.6f} (expect ~{SIZE_CLIP})")
print(f"monotonic increasing: {monotonic}")
assert abs(mid) < 1e-6, "size at p=0.5 should be ~0"
assert monotonic, "size must be monotonic increasing in p"
print("sanity check passed")
```

- [ ] **Step 2: Run the notebook and verify**

Run:
```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/04-bet-sizing && jupyter nbconvert --to notebook --execute --inplace example_bet_sizing.ipynb --ExecutePreprocessor.timeout=600
```
Expected: exit 0; Cell 5 renders the S-curve; prints `size at p=0.5 : ~0`, monotonic `True`, and `sanity check passed` (no AssertionError).

- [ ] **Step 3: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/04-bet-sizing/example_bet_sizing.ipynb && git commit -m "feat: add bet-sizing formula sanity check (p vs size)"
```

---

## Task 8: Cell 6 — summary + `log_change()` (bottom cell)

**Files:**
- Modify: `notebooks/04-bet-sizing/example_bet_sizing.ipynb` (append code cell)

- [ ] **Step 1: Insert Cell 6 (code)**

```python
# ============================================================
# Cell 6 — 實驗總結 + log_change（調參後在這裡記錄）
# ============================================================
# 把本次跑出的關鍵數字收集起來，方便寫進 observed。
s_fixed = summary(events["pnl_fixed"])
s_conf  = summary(events["pnl_conf"])
print("fixed     :", {k: round(v, 4) for k, v in s_fixed.items()})
print("confidence:", {k: round(v, 4) for k, v in s_conf.items()})

# 調參後修改下面三個欄位再執行這個 cell（what / why 必填）。
log_change(
    what=(
        f"EWM_SPAN={EWM_SPAN}, PT={PT_MULT}, SL={SL_MULT}, T1={T1_BARS}, "
        f"MA={FAST_MA}/{SLOW_MA}, STEP={STEP}, clip={SIZE_CLIP}, short={ALLOW_SHORT}"
    ),
    why="（在這裡寫：你這次調這些參數想驗證什麼假設）",
    observed=(
        f"fixed Sharpe={s_fixed['sharpe']:.3f} mdd={s_fixed['max_drawdown']:.3f}; "
        f"conf Sharpe={s_conf['sharpe']:.3f} mdd={s_conf['max_drawdown']:.3f}; "
        f"turnover cont->disc reduction 見 Cell 4。（補上你的解讀）"
    ),
)
```

- [ ] **Step 2: Run the full notebook top-to-bottom and verify**

Run:
```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/04-bet-sizing && jupyter nbconvert --to notebook --execute --inplace example_bet_sizing.ipynb --ExecutePreprocessor.timeout=900
```
Expected: exit 0; Cell 6 prints both summary dicts and the `log_change` entry; verify a new dated entry was appended to `notebooks/04-bet-sizing/NOTES.md`:
```bash
tail -n 8 /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/04-bet-sizing/NOTES.md
```
Expected: a `### <timestamp>` block with the `what:` parameter line.

- [ ] **Step 3: Revert the demo log entry from NOTES.md**

The full-run appends one demo `log_change` entry. Remove that single trailing `### ...` block so the user starts clean (keep everything above the final separator). Verify with `git diff notebooks/04-bet-sizing/NOTES.md` that only the demo block is removed.

- [ ] **Step 4: Commit**

```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git add notebooks/04-bet-sizing/example_bet_sizing.ipynb notebooks/04-bet-sizing/NOTES.md && git commit -m "feat: add 04-bet-sizing summary + log_change cell"
```

---

## Final Verification

- [ ] **Full clean run**

Run:
```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml/notebooks/04-bet-sizing && jupyter nbconvert --to notebook --execute --inplace example_bet_sizing.ipynb --ExecutePreprocessor.timeout=900 && echo "FULL RUN OK"
```
Expected: `FULL RUN OK`, all 6 code cells produce charts/output, no traceback.

- [ ] **Graduation-checklist reachability check (manual read)**

Open `notebooks/04-bet-sizing/NOTES.md` and confirm each checklist item maps to a notebook output:
- prob→size + fixed-vs-confidence Sharpe → Cell 2
- averaging active bets net position → Cell 3
- discretization turnover/step → Cell 4
- formula property (boundary/monotonic) → Cell 5
- "獨立一定比較好嗎" answerable via Sharpe/mdd → Cell 2 + Cell 6 numbers

- [ ] **Confirm `shared/metrics.py` is the only `shared/` addition** (bet-sizing logic stays in the notebook, per project constraint #1):
```bash
cd /Users/cy/bitcoin_quant/quant-finance-ml && git diff --stat e77e73c..HEAD -- shared/
```
Expected: only `shared/metrics.py` added under `shared/`.
```

---

## Notes for the implementer

- **Notebook cwd** is the notebook's folder (`notebooks/04-bet-sizing/`), which is why `log_change()` targets the right NOTES.md and `sys.path.append(parent.parent)` reaches the repo root. Keep that assumption.
- **First run downloads data** via ccxt and caches to `data/` (network needed once). Subsequent runs read the parquet cache. The BTC/USDT 1h parquet may already exist in `data/`.
- **Pipeline numbers are not the user's exact Phase 1 results** — Cell 1 is a compact reproduction. If the user wants Cell 1 to match their 03 setup exactly, adjust the parameter block; that is a tuning task, not a code change.
- **Do not move bet-sizing functions into `shared/`** — they are the learning content and must stay in the notebook.
```

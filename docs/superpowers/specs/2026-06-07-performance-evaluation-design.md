# Phase 2 · 05-Performance-Evaluation 設計文件

> 定案日期：2026-06-07
> 第二個 Phase 2 主題的設計規格，承接 04-bet-sizing。
> 後續迭代若與本文件不一致，請以本文件為準——或更新本文件後再改程式碼。

---

## 0. Phase 2 整體地圖中的位置

```
03 Meta-Labeling (已完成)
        ▼
04 Bet Sizing (已完成；最小量尺：shared/metrics.py 的 Sharpe / equity / max_dd)
        ▼
05 性能評估                  ◀── 本文件
        │  把最小量尺長成完整工具箱：多指標、Sharpe 信賴區間、
        │  CPCV Sharpe 分佈、Deflated Sharpe、PBO
        ▼
06 特徵工程     (依賴 05 的尺才能判斷新特徵是否真有貢獻)
        ▼
07 實盤連線     (capstone)
```

**為什麼是它**：使用者在 04 留下四個關鍵疑問，全都不是「裸 Sharpe + 權益曲線」回答得了的——

- 06-06：「STEP 0.5/0.4/0.3/0.25 各省 40%/20%/5%/2% 手續費，部位差異 10%/9%/7%/6%」——**沒換算 net Sharpe**，到底哪一個最好說不出口。
- 06-04：「conf 不見得比較準，但資產比較平滑」——Sharpe 不分上下行波動，**抓不到「平滑」**這件事。
- 05-26：「conf Sharpe = -2.668 比 fixed -0.348 差，可能 primary 模型真的太差了」——**Sharpe 無誤差棒**，差別可能在噪音範圍內。
- 結業檢核最後一項：「一年 40 筆、勝率 65% 不足以判斷好壞」——這是**多重比較 + 過擬合**的本質問題。

05 給的工具就是專門答這四題。

---

## 1. Phase 2 協作分工（沿用 04）

- cell 程式碼由 **AI 先做出**（可跑、含視覺化）。
- 使用者專注**架構規劃 + 調參 + 看圖/判讀分佈**。
- 每段可調參數開在 cell 最上方；`log_change()` 集中在最底一格。
- 不再重述細節，見 04 spec `docs/superpowers/specs/2026-05-26-bet-sizing-design.md` 第 1 節。

---

## 2. 學習主題範圍

涵蓋本次討論定案的「方向 1~5」，主題序列由淺入深：

| 方向 | 解決的疑問 | 工具 |
|---|---|---|
| 1. **Net-of-cost evaluation** | 06-06 的 STEP 表 net 之後誰最好 | 對 turnover 扣手續費，重畫 Sharpe |
| 2. **Sharpe 信賴區間** | 05-26 的「差很多是不是運氣」 | Block bootstrap |
| 3. **多指標面板** | 06-04 的「比較平滑」量化 | Sortino / Calmar / MAR / Ulcer / Profit Factor |
| 4. **CPCV** | 把單點 Sharpe 升級成分佈 | Combinatorial Purged CV，路徑層級 |
| 5. **DSR + PBO** | 結業檢核最後一項 | Deflated Sharpe Ratio + Probability of Backtest Overfitting via CSCV |

**不涵蓋**（留給未來）：方向 6（null 對照 / signal attribution）、完整的 nested CV、walk-forward 滾動回測、live performance tracking。

---

## 3. 檔案結構

```
notebooks/05-performance-evaluation/
  ├── example_performance_evaluation.ipynb
  └── NOTES.md                # 學習目標 + 結業檢核表（預先寫好），log_change 往下 append
shared/
  └── metrics.py              # 擴充（asset-neutral、純量尺）
```

### shared/metrics.py 新增（純擴充，不動既有四個函式）

| 函式 | 簽名 | 用途 |
|---|---|---|
| `sortino(returns, periods_per_year=8760, mar=0.0)` | 下行波動年化 ratio | 06-04「平滑」量化 |
| `calmar(returns, periods_per_year=8760)` | 年化報酬 / `|max_drawdown|` | 05-27「避免一次 DD」 |
| `mar_ratio(returns, periods_per_year=8760, mar=0.0)` | 同 calmar 但用 MAR 為基準 | 風險調整收益基準可調 |
| `ulcer_index(equity)` | 持續性回撤的 RMS | 「不只看最深那次」 |
| `profit_factor(returns)` | 總獲利 / 總虧損 | 勝負幅度比 |

擴充 `summary(returns, ...)` 回傳的 dict 加上以上五個 key，所有 cell 直接讀 dict。

**留在 notebook 的學習內容**（依專案約束 #1）：
- Block bootstrap Sharpe CI（方向 2）
- CPCV 路徑生成器與 Sharpe-by-path 矩陣（方向 4）
- DSR 公式（方向 5）
- PBO via CSCV（方向 5）

---

## 4. Notebook 學習流程（10 cells）

### Cell 0（md）— 標題 + 前情提要
「05 把 04 的最小量尺長成完整工具箱，五個方向對應你 04 留下的四個疑問。」

### Cell 0b（md）— 我預期會看到什麼
工作流要求，跑前先填。預期欄位例：
- 我預期 net-of-cost 後 STEP 最佳值會（往大／往小）移，因為：______
- 我預期 conf 的 Sortino 比 fixed 高，因為 conf 把高信心壓在低信心上方，下行波動會（變大／變小）：______
- 我預期 fixed 與 conf 的 Sharpe 95% CI（重疊／分離），所以兩者差距是（噪音／真實）：______
- 我預期 CPCV 給出的 Sharpe 分佈寬度約是裸 Sharpe 的（X 倍）：______
- 我預期 PBO 落在（< 30% / 30~70% / > 70%）區間：______

### Cell 1（code）— 前情提要 pipeline
複用 04 Cell 1 的 pipeline（`SINCE`/`UNTIL`、triple-barrier、PurgedKFold OOF）產出 `events`（同 04 schema）。包含資料防呆。

```python
# 同 04 Cell 1，產出
events  # columns: t1, side, ret, p, meta_label, size
close   # for averaging
```

### Cell 2（code）— 策略工廠 + STRATEGY_GRID
這是 05 的**新建設**。把「策略 = events + 一組參數 → returns Series」抽出來，下游所有 cell 都吃同一個 dict。

```python
def build_strategy(events, close, *, step=None, allow_short=True, size_clip=1.0,
                   averaging=True):
    """從 events 衍生一個策略的逐 bar returns Series。"""
    # 1. size = prob_to_size(p, side, clip=size_clip)
    # 2. ALLOW_SHORT=False -> size = max(size, 0)
    # 3. averaging=True -> 用 04 Cell 3 的 avg_active_bets 算 net_pos；否則用 size 直接
    # 4. discretize(net_pos, step) 若 step 提供
    # 5. returns = net_pos.shift(1) * close.pct_change()  # 用上一根的倉位 × 本根報酬
    return returns  # pd.Series indexed by close.index

# 顯式展開的網格，方便調整
STRATEGY_GRID = {
    "fixed":              build_strategy(events, close, step=None, allow_short=True),
    "conf":               build_strategy(events, close, step=None, allow_short=True),
    "conf_long_only":     build_strategy(events, close, step=None, allow_short=False),
    "conf_disc_0.25":     build_strategy(events, close, step=0.25, allow_short=True),
    "conf_disc_0.50":     build_strategy(events, close, step=0.50, allow_short=True),
    "conf_disc_0.75":     build_strategy(events, close, step=0.75, allow_short=True),
    "conf_disc_1.00":     build_strategy(events, close, step=1.00, allow_short=True),
    # 上述 4 個 disc 變體 × allow_short=False = 再 4 組
    # ... 共 ~12 組
}
NAMED = ["fixed", "conf", "conf_disc_0.50"]   # 視覺主角，後續 cell 用
```

**關鍵設計**：returns 一律以「**上一根倉位 × 本根報酬**」算（`net_pos.shift(1) * close.pct_change()`），這樣才能避免 t1 雙計問題、且能算 turnover-based 手續費。

**Schema 轉變要點**：04 Cell 2 的 `pnl_*` 是「事件層」（index=t0、值=該事件的 PnL）；05 從 Cell 2 起改為「**bar 層**」（index=close.index、值=當根 K 線的 PnL）。原因：手續費要算每根之間的倉位變動、CPCV 要對齊時間軸切片、Sortino/Calmar 等指標也是 bar-level 報酬序列的標準輸入。事件層在 04 是教學簡化，05 進到「更貼近實盤」的算法。樣本數從 ~8000 events 變 ~21000 bars，未持倉時段 return = 0（不影響 Sharpe，但會把分母波動拉低一點）。

### Cell 3（code）— 方向 1：Net-of-cost evaluation
扣手續費的回測。

```python
# ---- 可調 ----
FEE_BPS = 4.0   # 0.04% Binance spot taker
# ---- 邏輯 ----
def apply_fee(returns, position, fee_bps):
    # turnover_per_bar = |Δposition|；fee_drag = fee_bps/10000 * turnover
    # return returns - fee_drag
    ...

# 對 STRATEGY_GRID 全部套用 apply_fee → STRATEGY_GRID_NET
# 畫：x = STEP, y = Sharpe；兩條線（gross / net），標出 net 最佳 STEP
```

**輸出**：一張 STEP vs Sharpe 雙線圖、印出「net 之後最佳 STEP = X，與 gross 最佳 = Y 是否相同」、印出 NAMED 三策略的 gross/net Sharpe 對照。

### Cell 4（code）— 方向 3：多指標面板
對 NAMED 三策略全部跑 `summary()`，並排比較表 + 雙群組 bar chart。

```python
panel = pd.DataFrame({name: summary(STRATEGY_GRID_NET[name]) for name in NAMED}).T
# 印表：columns = [sharpe, sortino, calmar, mar_ratio, ulcer_index, profit_factor, total_return, max_drawdown]
# 圖：每個指標一個 bar group
```

**輸出**：對照表 + 一張多指標 bar chart。**判讀重點**寫在 cell 末尾的 markdown 提示裡：「如果 conf 的 Sortino/Calmar 顯著高於 fixed 但 Sharpe 接近，這就是『conf 比較平滑』的精確量化」。

### Cell 5（code）— 方向 2：Sharpe 信賴區間（block bootstrap）
```python
# ---- 可調 ----
N_BOOT     = 1000
BLOCK_LEN  = T1_BARS   # 保留 autocorr 結構
# ---- 邏輯 ----
def block_bootstrap_sharpe(returns, n_boot, block_len, periods_per_year=8760):
    # 1. 把 returns 切成長度 block_len 的塊（最後一塊可能短）
    # 2. 重抽 ceil(n_returns/block_len) 個塊拼回原長度
    # 3. 算 Sharpe，重複 n_boot 次 → 回傳 np.ndarray of shape (n_boot,)
    ...

# 對 NAMED 三策略各跑 → 三條 KDE 疊圖 + 95% CI 線
# 印出：每個策略的 (sharpe_point, sharpe_lo, sharpe_hi)
```

**輸出**：KDE 疊圖 + 數值表。**判讀重點**：fixed 與 conf 的 95% CI 是否重疊。

### Cell 6（code）— 方向 4：CPCV Sharpe 分佈
**設計選擇**：在這個學習主題裡，CPCV 操作在 **returns 層**（不是 meta-model 層），也就是「把同一段 returns 切成 N 組，組合不同的 OOS 路徑」。**不**重訓 meta（meta 用 Cell 1 的 OOF 機率，只算一次）。

理由：
- 我們要比較的是「策略」，不是「meta model」；策略間共用同一份 p，公平。
- 重訓 meta 一次要 5 秒以上，12 策略 × 15 path = 180 fit ≈ 15 分鐘——對學習目標不必要。
- 完整的「per-fold 重訓 meta」CPCV 留給日後想玩。

```python
# ---- 可調 ----
N_GROUPS = 6
TEST_K   = 2     # → C(6,2) = 15 combinations, paths = C(N-1, k-1) = C(5,1) = 5
EMBARGO  = 0.01
# ---- 邏輯 ----
def cpcv_paths(strategy_returns, n_groups, test_k, embargo):
    # 1. 把時間軸切 n_groups 段
    # 2. 列出 C(n_groups, test_k) 個 test-group 組合
    # 3. 每個組合：embargo 後拼接 test 段為一條 OOS returns
    # 4. 把組合分配到 paths = C(n_groups-1, test_k-1) 條獨立路徑
    # 5. 回傳 shape (paths,) 的 Sharpe array
    ...

# NAMED 三策略各跑 → 三條 Sharpe 分佈直方圖疊圖
# 加上「strategy × path 的 Sharpe matrix」存為 SHARPE_MATRIX (rows=strategy, cols=path) 給 Cell 7 用
```

**輸出**：3 條 Sharpe 分佈疊圖 + 印出每個策略「median Sharpe、IQR、與 Cell 5 bootstrap CI 的對照」。

### Cell 7（code）— 方向 5：DSR + PBO
```python
# ---- DSR：扣除多重比較的 Sharpe 顯著性閾值 ----
def deflated_sharpe_ratio(sharpe_observed, sharpes_grid, n_obs):
    # 用 Bailey & Lopez de Prado (2014) 公式
    # 輸入：被檢驗的策略 Sharpe、全部試驗的 Sharpe array、樣本長度
    # 輸出：DSR p-value（被檢驗的 Sharpe > 隨機產生的最大 Sharpe 的機率）
    ...

# 對 STRATEGY_GRID (全部 ~12 組) 算 Sharpe array，取 argmax；對它算 DSR
# 印出：「最高 Sharpe = X (策略名)；DSR p = Y；扣除多重比較後 [顯著 / 不顯著]」

# ---- PBO via CSCV ----
def pbo_cscv(sharpe_matrix, s):
    # sharpe_matrix: (n_strategies, n_paths) 來自 Cell 6
    # 1. 把 paths 切成 s 等份（s 必須偶數，預設 8）
    # 2. 對 C(s, s/2) 種「半 IS / 半 OS」切分
    # 3. 每種切分：找 IS 最佳策略，看它在 OS 的 rank percentile w
    # 4. logit(w) → 累積分佈，PBO = P(logit(w) < 0) 也就是 P(rank < median)
    ...

# 印出：「PBO = Z%；> 50% 代表你的策略族在過擬合」
```

**輸出**：DSR 與 PBO 兩個數值結論。**判讀重點**：DSR 顯著但 PBO > 50% 表示「最高 Sharpe 看起來真，但你的策略族整體在過擬合」——這正是結業檢核最後一項要的精確答案。

### Cell 8（code）— 實驗總結 + log_change
集中在最底，同 04 慣例。

```python
log_change(
    what="...參數摘要...",
    why="（在這裡寫你這次調這些參數想驗證什麼假設）",
    observed="（fixed CI / conf CI / DSR / PBO 的數字 + 你的解讀）",
)
```

---

## 5. 結業檢核表（預寫進 NOTES.md）

完成下列全部才能進入 06-特徵工程：

- [ ] 我能算手續費衝擊後的 net Sharpe，並說出我 06-06 跑的 STEP {0.5, 0.4, 0.3, 0.25} 試驗，**淨值之後真正最好的是哪一個**——以及它跟原本 gross 看誰最好是否不同。
- [ ] 我能看著 Sortino/Calmar/Ulcer 表，用一句話量化我 06-04「conf 比較平滑」的觀察：在 Calmar 上是 X 倍提升、在 Ulcer 上低 Y%。
- [ ] 我能畫出 fixed 和 conf 的 Sharpe 95% CI，並回答 05-26「差很多是真的還是運氣」——兩條 CI 重疊與否，以及這意味著什麼。
- [ ] 我能用 CPCV 跑出 fixed 與 conf 的 Sharpe 分佈，並說出「兩個分佈中位數的差距是不是大於各自的 IQR」——一句話判斷統計分離度。
- [ ] 我能用 DSR 校正我跑過的 ~12 組策略，說出最高 Sharpe **扣除多重比較後是否還顯著**（p < 0.05）。
- [ ] 我能算 PBO，並用一句話解釋我這族策略「IS 贏家 OOS 輸的機率」是多少，落在哪個過擬合等級。
- [ ] （承接 06）我能說出在加新特徵之前，要用哪個指標 / 檢驗來判斷新特徵真有貢獻——以及把 06 加完特徵後，要回頭重跑 05 的哪三件事。

---

## 6. 待確認風險與處理

- **DSR 假設策略間獨立，但網格內變體共享 pipeline**。處理：在 Cell 7 用 markdown 註明「DSR 在這裡是相對保守估計；PBO 沒這個假設，更可信」。學習目的優先於統計完美。
- **CPCV 用「returns 層 resampling」而非「meta-model 重訓」**。處理：在 Cell 6 註明這個設計選擇與它的 trade-off；完整 nested CPCV 留給日後。
- **`build_strategy` 的 returns 計算**用 `net_pos.shift(1) * close.pct_change()`，這個遲一根的執行假設要在 Cell 2 註明，未來接 07 實盤時要對齊。
- **CPCV 路徑數 5 條偏少**，分佈估計的不確定性可能不小。處理：在 Cell 6 加碼用 bootstrap 對 path-Sharpe 再抽一次得到 CI 是 over-engineering，先不做；如果你跑完覺得分佈太抖，再調 `N_GROUPS=8`。

---

## 7. 不在 05 範圍內

- 不做 null 對照（方向 6） / signal attribution——留給日後 phase 3+。
- 不做完整 nested CPCV（per-fold 重訓 meta）——CPCV 在這裡是 returns-level resampling。
- 不做 walk-forward 滾動回測。
- 不做 live performance 追蹤——留給 07。
- 不在 shared/ 放入 bootstrap / CPCV / DSR / PBO——這些是學習內容，待在 notebook。
- 不做特徵工程——留給 06。

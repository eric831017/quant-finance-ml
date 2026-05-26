# Phase 2 · 04-Bet-Sizing 設計文件

> 定案日期：2026-05-26
> 這份文件是 Phase 2 第一個主題（Bet Sizing）的設計規格，並附帶 Phase 2 的整體地圖。
> 後續迭代若與本文件不一致，請以本文件為準——或更新本文件後再改程式碼。

---

## 0. Phase 2 整體地圖

Phase 1（01-triple-barrier、02-purged-kfold、03-meta-labeling）已大致完成。Phase 2 在其基礎上加四個延伸主題，依「做出來 → 學會量它 → 改善輸入 → 上線」的依賴鏈排序：

```
03 Meta-Labeling (已完成) ──> meta model 輸出機率 p
        ▼
04 Bet Sizing        信心度 p → 倉位大小。內建最小量尺。  ◀── 本文件
        ▼
05 性能評估           把最小量尺長成完整：Deflated Sharpe、PBO、過擬合機率
        ▼
06 特徵工程           分數微分、結構斷點、微結構、funding/OI/F&G 特徵化
        ▼
07 實盤連線           ccxt 接單、paper trading、訂單管理（風險最高，壓最後）
```

排序核心邏輯：**沒有 05 的量尺，無法判斷 06 的特徵是否真的有用；07 動到真錢，必須等前面驗證過。** 05~07 各自開自己的 spec，本文件只深入 04。

**為何從 Bet Sizing 起**：使用者在 03 的最後記錄（2026-05-25）質疑「為什麼開倉大小要獨立、獨立一定比較好嗎」，且用「勝率 65%、一年 40 筆」這種錯誤尺度判斷 meta-labeling。Bet Sizing 正好用 Sharpe／權益曲線閉合這個迴路。

---

## 1. Phase 2 協作分工決策（明確的設計變更）

**這是對 Phase 1 約束的刻意修改，不是違反。**

- **Phase 1 約束 #1**（docs/phase-1-spec.md）：核心演算法必須由使用者自己在 notebook 實作，框架只提供鷹架。
- **Phase 2 新分工**：
  - cell 中的程式碼由 **Claude 先做出**（可跑、含視覺化）。
  - 使用者專注於**高層次架構規劃**與**參數調整**：改 cell 裡的參數、觀察圖表變化。
  - 呈現結果時**適當使用圖表**（權益曲線、倉位曲線、分布圖），讓調參效果可被看見。
  - `log_change()` 放在 notebook **最下方的 cell**，使用者在有調整時自行記錄（不散落各 cell）。

**理由**：使用者的學習焦點從「手刻演算法」轉移到「架構決策 + 調參直覺 + 判讀圖表」。Phase 1 的鷹架（shared/、NOTES.md 工作流、log_change）原封不動沿用。

---

## 2. 學習主題範圍

涵蓋 López de Prado《AFML》第 10 章 Bet Sizing 的方法 1+2+3（方法 4 動態做市式不做）：

1. **從機率算下注大小** — meta model 機率 p → z-score → sigmoid → 倉位大小。核心，直接接 meta-labeling。
2. **平均並行下注**（averaging active bets） — 時間重疊的多個 bet 平均成逐時淨倉位。對 24/7、訊號常重疊的 BTC 特別 relevant。
3. **倉位離散化**（discretization） — 倉位四捨五入到網格，避免微小信心度變動就頻繁調倉被手續費吃掉。

判斷「信心度下注 vs 固定下注」需要量尺，故在 04 內建**最小量尺**（權益曲線 + Sharpe + 最大回撤）。完整性能評估（Deflated Sharpe、PBO）留給 05。

---

## 3. 檔案結構

```
notebooks/04-bet-sizing/
  ├── example_bet_sizing.ipynb
  └── NOTES.md          # 學習目標 + 結業檢核表（預先寫好），log_change 往下 append
shared/
  └── metrics.py        # 新增。資產中立的最小量尺
```

### shared/metrics.py（職責邊界：只做量尺，不碰下注邏輯，約 30~40 行）

- `equity_curve(returns) -> pd.Series`：累積權益。
- `sharpe(returns, periods_per_year=8760) -> float`：年化 Sharpe（8760 = 24×365，因為 1h、24/7）。
- `max_drawdown(equity) -> float`：最大回撤。
- `summary(returns) -> dict`：包裝上述三者方便列印。

僅依賴 numpy / pandas。這不是學習主題本體，故由 Claude 提供、放 shared（資產中立、後續主題共用）。

---

## 4. Notebook 學習流程

**輸入取得方式：方案 A — 自給自足的「前情提要」pipeline。** 04 不從 03 notebook import 任何東西，而是用 shared/ + 幾格精簡重跑整條鏈。

### Cell 0 — 前情提要 pipeline
用 `shared/data_loader` + `shared/alt_data` + 幾個 cell，精簡重跑：primary（MA 交叉）→ triple-barrier 標籤 → meta model（RandomForest，PurgedKFold OOF），產出 `events` DataFrame：

| 欄位 | 意義 |
|---|---|
| `t0`(index) / `t1` | 事件起訖（給 averaging 用） |
| `side` | primary 方向 ±1 |
| `ret` | 該事件實現報酬 |
| `p` | meta model 的 out-of-fold 信心度 |
| `label` | meta 標籤（primary 是否成真，0/1） |

### Cell 1 — 「我預期會看到什麼」
repo 工作流硬性要求，跑前先填（此格保留給使用者填寫）。

### Cell 2 — 方法 1：從機率算大小
- `z = (p − 0.5) / sqrt(p·(1−p))`，`size = (2·Φ(z) − 1) · side`。
- **圖表**：固定下注（永遠 ±1）vs 信心度下注（size）兩條權益曲線疊圖，並列印 Sharpe / 最大回撤對照。
- 此格直接回答 05-25 的困惑「獨立一定比較好嗎」——用 Sharpe 而非勝率。
- **可調參數**（開在顯眼處）：z-score 是否裁切、size 上下限、是否做空。

### Cell 3 — 方法 2：平均並行下注
- 對每個時間 t，把所有 `[t0,t1]` 涵蓋 t 的 bet size 平均，得到逐時淨目標倉位。
- **圖表**：重疊訊號平均前 vs 平均後的淨倉位曲線；換手率對照。

### Cell 4 — 方法 3：倉位離散化
- 倉位四捨五入到網格 `step`。
- **圖表**：離散化前後倉位曲線、換手率/估算成本下降，標出倉位精細度的代價。
- **可調參數**：`step`（網格大小）。

### Cell 5 — 健全性檢查（formula sanity check）
不跟外部 library 對照。bet sizing 是封閉形式的確定公式，正確性直接從公式性質驗證，比「跟某 library 跑出相同數字」更有學習意義：
- 畫 `p` vs `size` 曲線，確認：`p→0.5` 時 size→0、`p→1` 時 size→1、整段單調遞增。
- 確認方法 2 平均後淨倉位落在合理界內（不超過同時 active bet 數的上限）。

（設計變更 2026-05-26：原為「對照 mlfinpy bet_sizing」。因 Phase 2 改由 Claude 寫程式碼，「驗證手刻版本」的理由消失，且 bet sizing 數學簡單、有封閉形式，故降級為公式性質檢查。mlfinpy 對照留在它真正有價值的 01~03。）

### Cell 6 — 實驗總結 + log_change
- 實驗總結 cell（使用者填）。
- `log_change()` 置於**最下方**，使用者調參後自行記錄。

---

## 5. 結業檢核表（預寫進 NOTES.md）

完成下列全部才能進入 05-性能評估：

- [ ] 我能用一句話解釋為什麼把信心度 p 轉成倉位、而非固定下注。
- [ ] 我已用 prob→size，在權益曲線上比較固定 vs 信心度，能說出 Sharpe 差多少。
- [ ] 我已看過 averaging active bets，能描述重疊訊號平均前後的淨倉位差異。
- [ ] 我已調過 discretization 的 step，能展示換手率/成本下降並說出代價。
- [ ] 我能用**我資料上的 Sharpe/回撤證據**回答 05-25 的疑問「獨立一定比較好嗎」，而不是用勝率。
- [ ] 我能從公式性質說明 prob→size 為什麼正確（邊界 p→0.5→0、p→1→1、單調遞增）。
- [ ] （承接 05）我能說出為什麼「一年 40 筆、勝率 65%」不足以判斷好壞，以及 05 要補哪些指標。

---

## 6. 待確認風險與處理

- **前情提要 pipeline 與 03 的重複**：方案 A 接受少量重複以換取自給自足與可重現。若 03 的 primary/meta 設定有更動，04 的 Cell 0 需同步。

---

## 7. 不在 04 範圍內

- 不做動態做市式下注（AFML 方法 4）。
- 不做完整性能評估（Deflated Sharpe、PBO、CPCV）——留給 05。
- 不接實盤、不下真單——留給 07。
- 不做特徵工程——留給 06。

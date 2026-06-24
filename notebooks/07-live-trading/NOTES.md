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

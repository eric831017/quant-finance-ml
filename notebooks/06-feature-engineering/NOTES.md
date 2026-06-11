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

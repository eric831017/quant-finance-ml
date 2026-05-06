# Phase 1 — 專案需求文件

> 這份文件是 Phase 1 啟動時提供給 AI 助手的完整需求規格，留存作為設計決策的存檔。
>
> 後續迭代如果跟這份文件不一致，請以這份文件為準 —— 或在更新此文件後，再更新程式碼。

---

## 專案目的

建立一個個人化的金融機器學習研究環境，用於系統性學習與實作 López de Prado 在《Advances in Financial Machine Learning》中的三個核心技術。重點不在「快速產出可運作的系統」，而在「累積每一次實驗的痛感、判斷力與獨特知識」。

## 核心理念

- **Notebook 是思考的存檔，不只是程式碼。**
- **每一次參數調整都必須留下三樣東西：做了什麼、為什麼、觀察到什麼。缺一不可。**
- **慢思考優先於快執行。AI 用來加速框架建立，不用來省略人腦的理解過程。**

---

## 標的物與資料範圍

**主要標的物：加密貨幣（以 BTC/USDT 為主）**

選擇加密貨幣作為學習載體的理由：
- 24/7 市場，沒有開收盤斷層，時間序列乾淨
- 高波動率，ML 訊號的對比更明顯，痛感更強烈
- 替代資料源豐富（Funding Rate、Open Interest、鏈上資料、Fear & Greed Index）
- 已有 ccxt + Binance 的整合經驗，可立即接上現有資料管線

**主要資料源：**
- 價量資料：透過 ccxt 從 Binance 取得
- 替代資料：Binance Futures 的 Funding Rate、Open Interest；Alternative.me 的 Fear & Greed Index

**設計原則：**
- 框架的**核心邏輯**（Triple-Barrier、Purged K-Fold、Meta-Labeling）必須保持資產中立，輸入只接受標準化的 OHLCV DataFrame
- 框架的**範例與預設值**可以針對加密貨幣特性調整（例如波動率倍數的初始建議值、時間屏障的 K 線數）
- 未來若要遷移到其他資產類別（股票、外匯），只需替換資料載入層，核心方法論可以複用

---

## 三個主題的焦點

- **01-triple-barrier**：焦點是「**參數直覺**」。學會用波動率調整的標籤方法，建立對停利停損閾值的手感。
- **02-purged-kfold**：焦點是「**世界觀校準**」。理解為什麼標準交叉驗證在金融資料上會欺騙自己，建立對所有回測結果的健康懷疑。
- **03-meta-labeling**：焦點是「**架構決策**」。理解為什麼分離「方向預測」與「下注大小」是更好的設計哲學。

---

## Phase 1 不在範圍內的事項

- 不實作實盤交易程式
- 不整合 Telegram 通知
- 不建立 CI/CD
- 不寫單元測試（這是研究專案，不是生產系統）
- 不實作三個學習主題的演算法本體（必須由使用者自己在 notebook 中完成）
- 不建立 web dashboard
- 不實作鏈上資料整合（Glassnode、Dune Analytics）
- 不實作多交易所聚合（先聚焦 Binance）
- 不實作即時資料串流（websocket），只實作歷史資料下載與快取

---

## 設計約束（必須遵守）

1. **不替使用者實作三個主題的核心演算法**。Triple-Barrier、Purged K-Fold、Meta-Labeling 的實作必須由使用者自己在 notebook 中完成 —— 這是學習的核心。框架只提供鷹架。
2. **不要過度抽象化**。每個工具函式都應該短小、直接、可讀。
3. **預設 git 已初始化**。`.gitignore` 排除 `data/`、`__pycache__/`、`.ipynb_checkpoints/`、虛擬環境。
4. **所有檔案 UTF-8 編碼**。NOTES.md 將包含繁體中文。

---

## 技術選擇

- Python 3.11+
- 套件管理優先用 `uv`，fallback 為 `pip + requirements.txt`
- 核心套件：pandas、numpy、scikit-learn、matplotlib、seaborn、jupyterlab、ccxt、requests、pyarrow、mlfinlab
- **mlfinlab 的角色**：對照與驗證使用者自己實作的版本，**不可用 mlfinlab 取代使用者的實作**
- 不安裝 MLflow / W&B / Optuna 等重型實驗管理工具

---

## 長期 narrative

這個專案的最終目標，是成為「**一個半導體工程師如何用 AI 學會加密貨幣量化機器學習**」這個故事的技術骨幹。

所有的程式碼、notebook、NOTES.md，都應該服務於這個 narrative。

三個月後，這個 repo 應該能讓另一個工程師讀懂：我為什麼選擇加密貨幣、為什麼按這個順序學、踩過哪些坑、最終建立了什麼。

# quant-finance-ml

> 一個半導體工程師如何用 AI 學會加密貨幣量化機器學習。
>
> 這個 repo 不是一個量化系統，是一個**學習與獨特知識累積的容器**。

---

## 長期目標

這個專案最終要成為一個故事的技術骨幹：**一個非金融背景的工程師，如何系統性地學會 López de Prado《Advances in Financial Machine Learning》中的核心方法，並把每一次參數調整、每一個錯誤直覺、每一個踩過的坑都留下證據**。

短期目標（Phase 1）是用三個主題建立基礎：
1. **Triple-Barrier Labeling** — 學會用波動率調整的方式產生有意義的訓練標籤。
2. **Purged K-Fold CV** — 學會在金融時間序列上做不會欺騙自己的交叉驗證。
3. **Meta-Labeling** — 學會把「方向預測」與「下注大小」分離為兩個模型。

長期目標（Phase 2+）會在前三個主題的基礎上，加入特徵工程、Bet Sizing、實盤連線、性能評估等延伸主題。Phase 1 的核心鷹架（`shared/`、`NOTES.md` 工作流、實驗記錄器）會原封不動繼續使用。

---

## 為什麼是加密貨幣

選擇 BTC/USDT 為主要學習載體，理由很實際：

- **24/7 市場、無開收盤斷層**：時間序列乾淨，時間屏障可以用「N 根 K 線」直觀表達。
- **波動率高、ML 訊號的對比強烈**：好的方法會明顯有效，壞的方法會明顯失敗 —— 痛感更真。
- **替代資料豐富且免費**：Funding Rate、Open Interest、Fear & Greed Index 都能直接用 API 取得。
- **既有經驗**：我已經用過 ccxt + Binance 的整合，可以立即接上現有資料管線。

但是 —— **`shared/` 中的核心方法論必須保持資產中立**。Triple-Barrier、Purged K-Fold、Meta-Labeling 的實作只接受標準化的 OHLCV DataFrame。未來要遷移到股票、外匯時，只需新增一個 loader，notebook 不用改。

---

## 三個主題的順序與依賴關係

**必須按 01 → 02 → 03 的順序學。** 這不是建議，是依賴關係：

```
01 Triple-Barrier  ──┐
                     │
                     ├──> 03 Meta-Labeling
                     │    (primary 訊號需要 barrier 標籤；
02 Purged K-Fold  ───┘     meta model 必須用 purged CV)
```

- 02 用到 01 產出的 `(t0, t1, label)` 結構（沒有 t1，purging 沒辦法定義）。
- 03 同時依賴 01（拿來當 primary 的標籤）和 02（meta model 不用 purged CV 等於沒做）。

每個主題的資料夾裡都有 `NOTES.md`，**結業檢核表**列出進入下個主題前該完成的具體事項。

---

## 每次實驗的標準工作流程

從打開電腦到結束一次實驗的完整步驟：

1. **打開對應主題的 notebook**（例如 `notebooks/01-triple-barrier/example_triple_barrier.ipynb`）。
2. **在 notebook 開頭寫下「我預期會看到什麼」** —— 這格永遠先填，跑完才能對照「直覺被校準」。
3. **跑資料載入 cell**：第一次會從 Binance 下載並快取到 `data/`，之後免費讀取。
4. **修改參數或實作邏輯**。
5. **呼叫 `log_change(what=..., why=...)`** —— 在跑實驗**之前**就要記。`what` 與 `why` 都是必填，工具會強制報錯。
6. **跑實驗、看結果、做視覺化**。
7. **回來補一筆 `log_change(what=..., why=..., observed=...)`** 把觀察寫進去。
8. **填寫 notebook 結尾的「實驗總結」cell**。
9. （未來）git commit。

`log_change()` 會把每一筆同步寫到對應主題的 `NOTES.md`，並在 cell output 印出 —— **同一份證據存在兩個地方**：notebook 是當下的工作檯、NOTES.md 是這個主題的累積記憶。

---

## 「夠了」的判斷標準

什麼時候可以從一個主題進入下一個？看那個主題 `NOTES.md` 的「結業檢核表」。

每個檢核項目都是具體可驗證的（「跑過 5 組對比」、「能畫出 X 圖」、「能用 200 字寫總結」）。**不要為了趕進度勾掉自己沒真正做到的格子。** 這個 repo 的價值在三個月後回頭看的時候才會浮現 —— 那時候欺騙自己的代價最大。

判斷標準：
- 我可以打開隨便一個 NOTES.md 的實驗記錄，跟另一個工程師講清楚「我那時候為什麼這樣調」。
- 我有至少 5 筆實驗記錄、不只是寫「跑了一下」。
- 我在 notebook 結尾的「下一步」是具體的、不是「再多跑點實驗」。

---

## 目錄結構

```
quant-finance-ml/
├── notebooks/
│   ├── 01-triple-barrier/        # 主題 1：標籤的痛感
│   ├── 02-purged-kfold/          # 主題 2：對回測結果的健康懷疑
│   └── 03-meta-labeling/         # 主題 3：架構分離原則
├── production/                   # 未來：整合後的實盤程式
├── articles/                     # 未來：技術文章草稿
├── shared/                       # 框架與鷹架（不含三個主題的核心演算法）
│   ├── experiment_log.py         # log_change()
│   ├── data_loader.py            # OHLCV (ccxt + parquet 快取)
│   └── alt_data.py               # Funding Rate / Open Interest / Fear & Greed
├── data/                         # 市場資料快取（git 忽略）
├── docs/                         # 設計文件存檔
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## 環境設定

需要 Python 3.11+。優先使用 [uv](https://github.com/astral-sh/uv)：

```bash
uv venv
source .venv/bin/activate
uv pip install -e .
```

或者用 pip：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

啟動 JupyterLab：

```bash
jupyter lab
```

---

## 未來擴充方向

- **`production/`**：當三個主題都通過結業檢核、且我已經跑出穩定的 paper trading 結果時，把驗證過的元件整合成可以連到 Binance 實盤的程式。Phase 1 完全不碰這個資料夾。
- **`articles/`**：把每個主題的 `NOTES.md` 累積記錄整理成可發表的技術文章。NOTES 採用 Markdown 格式正是為了這個 —— 直接複製就能成文。
- **更多資料源**：鏈上資料（Glassnode、Dune）、其他交易所、其他資產類別（股票 via yfinance、外匯 via OANDA）。新增方式：在 `shared/` 寫一個輸出格式相同的 loader，notebook 不需要改。
- **更多主題**：Sample Weights、Fractional Differentiation、Bet Sizing、回測引擎。每個都會獲得自己的 `notebooks/NN-topic/` 資料夾與 `NOTES.md`。

---

## 設計哲學備忘

- **Notebook 是思考的存檔，不只是程式碼。**
- **每一次參數調整都必須留下三樣東西：做了什麼、為什麼、觀察到什麼。缺一不可。**
- **慢思考優先於快執行。AI 用來加速框架建立，不用來省略人腦的理解過程。**
- 完整 Phase 1 的設計決策見 [`docs/phase-1-spec.md`](docs/phase-1-spec.md)。

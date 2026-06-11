# 06 · Feature Engineering — Design Spec

> 把「閉源 OHLCV + MA cross primary」升級成「資訊驅動特徵 + 真實 BTC alt data」，
> 並建立「加新特徵前用什麼判斷它真有貢獻」的可重複範式：LdP 三件組驗證
> （MDI / MDA / SFI）加上對 05 三把尺（net Sharpe / DSR / PBO）的重跑。
>
> 這份 spec 回答 05 結業檢核表的橋接題：
> 「加新特徵之前要用哪個指標／檢驗來判斷新特徵真有貢獻——以及加完後要回頭重跑 05 的哪三件事。」

---

## 動機與背景

05 完成後留下三項觀察：

1. **Primary 訊號弱**：MA cross 在 2024-2026 1h BTC 上 net Sharpe 全 grid 為負；多數 STRATEGY 退化到「step=1.0 不交易就贏」。
2. **基礎特徵只剩 4 個**：`ret_1, ret_6, vol, ma_gap`。Meta-model（RF）的可用資訊面狹窄。
3. **驗證範式還缺一塊**：05 知道**怎麼判斷一個策略好不好**，但不知道**怎麼判斷一個新加的特徵有沒有貢獻**——這個工具還沒建。

06 同時補這兩塊：
- 把特徵面**加寬**且**加深**（3 個方向 × 各 3 個變體 ≈ 9 個新特徵）。
- 把判斷新特徵的**方法論建起來**（MDI / MDA / SFI 三件組 + 05 三件事 delta）。

---

## 範圍 Scope

### 三個特徵主題（Phase 2 roadmap 四選三）

| # | 主題 | LdP 對應 | 為什麼選 |
|---|---|---|---|
| 1 | 分數微分（FFD） | Ch.5 | 解 ML 進場時「stationarity vs memory」的核心張力 |
| 2 | 結構斷點（CUSUM filter） | Ch.2.5.2 | 資訊驅動採樣的特徵化版本 |
| 3 | BTC 替代資料 | — | funding / OI / F&G 是 1h OHLCV 拿不到的正交資訊 |

**砍掉**：微結構（tick / order book），需要 1m 以下資料與 LOB snapshot，現在的 1h OHLCV 走不到。留到 07 實盤再考慮。

### 驗證範式

**模型層 — LdP 三件組**：

| 方法 | 一句話 | 抓什麼 |
|---|---|---|
| MDI | 樹分裂時 impurity 下降的平均 | 快、但偏好高 cardinality 連續特徵 |
| MDA | 把該欄 permute 後 OOS log-loss 漲多少 | 生態中立、purged CV 下無洩漏 |
| SFI | 單獨用該特徵訓練看 OOF log-loss | 打掉特徵互相代理的盲點 |

**策略層 — 05 三件事重跑**：net Sharpe / DSR p-value / PBO，base-features vs full-features 並排。

### 替代資料來源

- **funding rate**：Binance perpetual（`BTC/USDT:USDT`），8h 週期，via ccxt `fetch_funding_rate_history`
- **open interest**：Binance perpetual，1h 聚合，via ccxt `fetch_open_interest_history`
- **fear & greed**：alternative.me 公開 API（`/fng/?limit=N`），日頻，無金鑰

策略 OHLCV 仍走 **現貨**（`BTC/USDT`）；alt data 走 **永續**作情緒／持倉訊號（標準做法，spot/perp 高度同步）。

### 維持不動

- Primary 訊號維持 MA cross（換 primary 是 Phase 3 議題）
- 三重屏障參數、purged kfold 參數、bet sizing 公式維持 04/05 預設
- shared/metrics.py、shared/experiment_log.py 不動

---

## 架構

### Notebook 結構（13 cells = 2 md + 11 code）

```
Cell  0  md   標題 + 三個方向總覽
Cell  1  md   我預期會看到什麼（跑前填）
Cell  2  py   Pipeline：4 個資料源 + triple-barrier + meta-label + base 特徵 X_base
Cell  3  py   分數微分 FFD（d sweep + ADF + corr plot + 自動挑 d）
Cell  4  py   結構斷點 CUSUM filter + 距離 / 比例特徵
Cell  5  py   替代資料特徵化（funding / OI / F&G 各 3 個變體）
Cell  6  py   合併特徵矩陣 X_full + RF refit purged-CV OOF
Cell  7  py   MDI（fold-平均 + cardinality 警告）
Cell  8  py   MDA（permutation × purged CV，log-loss 為度量）
Cell  9  py   SFI（單特徵 RF × purged CV）+ 三件組 side-by-side 表
Cell 10  py   05 三件事重跑：net Sharpe / DSR / PBO base vs full 並排
Cell 11  py   key_numbers summary
Cell 12  py   log_change（獨立執行格）
```

### 特徵分層命名

| 名稱 | 內容 | 來源 cell |
|---|---|---|
| `X_base` | 4 個 05 基礎特徵：`ret_1, ret_6, vol, ma_gap` | Cell 2 |
| `X_fd` | + `fd_close, fd_close_lag1, fd_close_zscore_24h` | Cell 3 |
| `X_struct` | + `bars_since_cusum, cusum_pos_ratio, cusum_neg_ratio` | Cell 4 |
| `X_alt` | + 9 個 funding/OI/F&G 變體 | Cell 5 |
| `X_full` | 全合併（4 + 3 + 3 + 9 = 19 個特徵） | Cell 6 |

Cell 10 重跡只比較 `X_base` vs `X_full`；中間層留給日後消融實驗。

### shared/ 擴充

`shared/data_loader.py` 加 3 個 loader（與 OHLCV 同模式：ccxt → parquet 快取於 `data/`）：

```python
load_funding_rate(symbol="BTC/USDT:USDT", since, until, exchange="binance", refresh=False)
  → DataFrame[funding_rate], UTC DatetimeIndex
  → cache: data/binance_BTC-USDT_USDT_funding.parquet

load_open_interest(symbol="BTC/USDT:USDT", timeframe="1h", since, until, refresh=False)
  → DataFrame[open_interest], UTC DatetimeIndex
  → cache: data/binance_BTC-USDT_USDT_oi_1h.parquet

load_fear_greed(since, until, refresh=False)
  → DataFrame[fng_value, fng_classification], UTC DatetimeIndex (date-aligned, 00:00 UTC)
  → cache: data/alternativeme_fng_1d.parquet
  → 來源: https://api.alternative.me/fng/?limit=...&format=json
```

每個 loader：
- 沿用 `_slice(df, since, until)` 切片邏輯
- `refresh=True` 強制重抓
- 空資料時拋 `ValueError`（與 OHLCV 行為一致）

### 新增 dependency

`statsmodels>=0.14`（給 ADF 用）→ 加入 `requirements.txt` 與 `pyproject.toml`。

---

## 各 cell 詳細設計

### Cell 2 — Pipeline

可調參數區（cell 頂端）：
```python
SINCE       = "2025-01-01"
UNTIL       = None
EWM_SPAN    = 24
PT_MULT     = 3.0
SL_MULT     = 3.0
T1_BARS     = 12
FAST_MA     = 12
SLOW_MA     = 48
N_SPLITS    = 5
EMBARGO     = 0.01
RF_TREES    = 200
```

流程：
1. `close = load_ohlcv("BTC/USDT", "1h", SINCE, UNTIL)["close"]`
2. `funding = load_funding_rate("BTC/USDT:USDT", SINCE, UNTIL)` → ffill 到 `close.index`
3. `oi = load_open_interest("BTC/USDT:USDT", "1h", SINCE, UNTIL)` → 對齊 `close.index`
4. `fng = load_fear_greed(SINCE, UNTIL)` → ffill 日頻 → 1h
5. 計算 `vol`, `side`（MA cross），跑 `triple_barrier` → events
6. `meta_label = (events["ret"] * events["side"]) > 0`
7. 算 `X_base`（與 05 同 4 個特徵）
8. 印每個資料源 `min/max timestamp` + events 行數 + 4 個資料源時間範圍交集

guard：與 05 同 `_MIN_BARS = SLOW_MA + T1_BARS + 100`，加 alt data 覆蓋檢查（funding/OI/F&G 至少蓋 SINCE-UNTIL 50% 才放行）。

### Cell 3 — 分數微分 FFD

可調參：`FFD_THRESH=1e-5, D_SWEEP=np.arange(0.0, 1.05, 0.1), SIGNIF_LEVEL=0.05`

演算法：
```python
def ffd_weights(d, thresh):
    w = [1.0]
    k = 1
    while True:
        w_k = -w[-1] * (d - k + 1) / k
        if abs(w_k) < thresh:
            break
        w.append(w_k); k += 1
    return np.array(w[::-1])  # reverse for convolution

def ffd(series, d, thresh):
    w = ffd_weights(d, thresh)
    L = len(w)
    out = pd.Series(index=series.index, dtype=float)
    arr = series.values
    for i in range(L - 1, len(series)):
        if np.isnan(arr[i - L + 1: i + 1]).any():
            continue
        out.iloc[i] = float(np.dot(w, arr[i - L + 1: i + 1]))
    return out
```

對 `np.log(close)` 跑每個 d：
- 算 ADF p-value（`statsmodels.tsa.stattools.adfuller`）
- 算 `corr(ffd_d, log_close)`

圖：x=d，左軸 ADF p（虛線標 0.05），右軸 corr。

自動挑 d：`best_d = min(d for d in D_SWEEP if adf_p[d] < SIGNIF_LEVEL)`。若無，回退到 1.0 並印警告。

衍生特徵：
- `fd_close = ffd(log(close), best_d)`
- `fd_close_lag1 = fd_close.shift(1)`
- `fd_close_zscore_24h = (fd_close - rolling_mean_24) / rolling_std_24`

### Cell 4 — 結構斷點 CUSUM

可調參：`CUSUM_H_MULT=2.0, VOL_WINDOW=24`

演算法：
```python
def cusum_filter(returns, h_series):
    s_pos = 0.0; s_neg = 0.0
    events = []
    pos_track = np.zeros(len(returns))
    neg_track = np.zeros(len(returns))
    for i, r in enumerate(returns):
        h_i = h_series.iloc[i]
        s_pos = max(0.0, s_pos + r)
        s_neg = min(0.0, s_neg + r)
        pos_track[i] = s_pos
        neg_track[i] = s_neg
        if s_pos > h_i:
            events.append((returns.index[i], +1))
            s_pos = 0.0
        elif s_neg < -h_i:
            events.append((returns.index[i], -1))
            s_neg = 0.0
    return events, pos_track, neg_track
```

`h_series = CUSUM_H_MULT * log_ret.rolling(VOL_WINDOW).std()`

衍生特徵：
- `bars_since_cusum`：每根 bar 距上次 CUSUM 觸發的 bar 數
- `cusum_pos_ratio = pos_track / h_series`
- `cusum_neg_ratio = |neg_track| / h_series`

圖：
- 上：close 上疊 CUSUM 觸發點（紅 = +1，藍 = −1）
- 下：`bars_since_cusum` 隨時間

### Cell 5 — 替代資料特徵化

可調參：`FUNDING_EMA_BARS=24, OI_ZSCORE_BARS=168, FNG_DELTA_BARS=24*7`

```python
# funding (8h forward-fill 到 1h)
funding_aligned = funding.reindex(close.index, method="ffill")
funding_level         = funding_aligned["funding_rate"]
funding_ema24         = funding_level.ewm(span=FUNDING_EMA_BARS).mean()
funding_sign_streak   = sign_streak(funding_level)  # 連續同號的 bar 數

# OI (1h)
oi_aligned     = oi.reindex(close.index, method="ffill")
oi_change_24h  = oi_aligned["open_interest"].pct_change(24)
oi_zscore_168h = (oi - oi.rolling(OI_ZSCORE_BARS).mean()) / oi.rolling(OI_ZSCORE_BARS).std()
oi_trend_sign  = np.sign(oi.ewm(span=12).mean() - oi.ewm(span=48).mean())

# F&G (1d forward-fill 到 1h)
fng_aligned    = fng.reindex(close.index, method="ffill")
fng_level      = fng_aligned["fng_value"]
fng_change_7d  = fng_level - fng_level.shift(FNG_DELTA_BARS)
fng_extreme    = ((fng_level <= 25) | (fng_level >= 75)).astype(int)
```

圖：3 個資料源各 1 張，特徵時序疊 close 在背景（雙 y 軸）。

### Cell 6 — 合併 + RF refit

```python
X_full = pd.concat([X_base, fd_feats, struct_feats, alt_feats], axis=1)
X_full = X_full.reindex(events.index).dropna()
events_aligned = events.loc[X_full.index]
y = events_aligned["meta_label"]

# 沿用 05 Cell 1 的 purged_kfold_oof，但要保留 fold-level model 給後續 reuse
p_full, models_per_fold, fold_idx = purged_kfold_oof_with_cache(
    X_full, y, events_aligned["t1"], N_SPLITS, EMBARGO,
    lambda: RandomForestClassifier(n_estimators=RF_TREES, random_state=0, n_jobs=-1),
)

# baseline 對照
p_base, _, _ = purged_kfold_oof_with_cache(
    X_base.reindex(X_full.index), y, events_aligned["t1"], N_SPLITS, EMBARGO, ...
)
```

`purged_kfold_oof_with_cache` 與 05 同邏輯但回傳 `(oof_series, models_per_fold, fold_indices)`。寫在 Cell 6 內（topic-level helper，不進 shared/）。

### Cell 7 — MDI

```python
mdi_per_fold = np.array([m.feature_importances_ for m in models_per_fold])
mdi_mean = mdi_per_fold.mean(axis=0)
mdi_std  = mdi_per_fold.std(axis=0)
```

圖：條形圖，error bar = std。文字塊警告 cardinality 偏誤。

### Cell 8 — MDA

可調參：`N_PERMUTATIONS=1`

```python
mda = np.zeros((len(X_full.columns), len(models_per_fold)))
for fold_i, (model, test_idx) in enumerate(zip(models_per_fold, fold_idx)):
    X_test = X_full.iloc[test_idx]; y_test = y.iloc[test_idx]
    ll_base = log_loss(y_test, model.predict_proba(X_test))
    for j, col in enumerate(X_full.columns):
        ll_perm_runs = []
        for _ in range(N_PERMUTATIONS):
            X_perm = X_test.copy()
            X_perm[col] = np.random.permutation(X_perm[col].values)
            ll_perm_runs.append(log_loss(y_test, model.predict_proba(X_perm)))
        mda[j, fold_i] = np.mean(ll_perm_runs) - ll_base
mda_mean = mda.mean(axis=1)
mda_std  = mda.std(axis=1)
t_stat   = mda_mean / (mda_std / np.sqrt(len(models_per_fold)))
```

圖：條形圖按 mda_mean 排序，紅標 `t_stat > 2` 的特徵。side-by-side 表：feature × {MDI rank, MDA rank, MDA t-stat}。

### Cell 9 — SFI + 三件組總表

```python
sfi = []
for col in X_full.columns:
    oof_j, _, _ = purged_kfold_oof_with_cache(
        X_full[[col]], y, events_aligned["t1"], N_SPLITS, EMBARGO,
        lambda: RandomForestClassifier(n_estimators=RF_TREES, random_state=0, n_jobs=-1),
    )
    ll_j = log_loss(y, oof_j.dropna())
    sfi.append(np.log(2.0) - ll_j)  # baseline = log(2) for uniform binary
```

最後一張表：`feature × {MDI mean, MDA mean, SFI, MDI_rank, MDA_rank, SFI_rank}`，按三 rank 平均排序。Markdown print 「三榜交集 top 3」與「兩榜共識 top 5」。

### Cell 10 — 05 重跡 panel

可調參：`FEE_BPS=4.0, N_BOOT=1000, BLOCK_LEN=T1_BARS, N_GROUPS=6, TEST_K=2, CSCV_S=8`

兩條 pipeline 並排：

```python
def evaluate(p_series, label):
    # 沿用 05 公式
    sizes = prob_to_size(p_series, events_aligned["side"], clip=1.0)
    pos   = avg_active_bets(...)  # 用 best disc step = 1.0
    ret   = pos.shift(1) * close.pct_change().fillna(0.0)
    net   = apply_fee(ret, pos, FEE_BPS)
    sr    = sharpe(net)
    ci    = np.nanpercentile(block_bootstrap_sharpe(net, N_BOOT, BLOCK_LEN), [2.5, 97.5])
    # 對 12 策略 grid 算 DSR （參考 05 Cell 7）
    grid_sharpes = compute_strategy_grid_sharpes(p_series, ...)
    dsr_p, sr_star, sr_obs = deflated_sharpe_pvalue(net, grid_sharpes)
    # PBO
    sharpe_matrix = cpcv_sharpe_matrix(p_series, ...)
    pbo, _ = pbo_cscv(sharpe_matrix)
    return dict(sr=sr, ci=ci, dsr_p=dsr_p, sr_star=sr_star, pbo=pbo)

results_base = evaluate(p_base, "base")
results_full = evaluate(p_full, "full")
```

panel：
```
                       base        full        Δ
net Sharpe             ...         ...         ...
Sharpe 95% CI          [..,..]     [..,..]     重疊？
DSR p-value            ...         ...         ...
PBO                    ...         ...         ...
```

圖：左 bootstrap Sharpe 分佈疊圖（base 灰、full 橘 + dotted CI lines）；右 DSR `sr_obs vs sr_star` 條形對照。

### Cell 11 — key_numbers

```python
key_numbers = {
    "fd_d_picked":          best_d,
    "cusum_events_per_day": ...,
    "top3_MDI":             [...],
    "top3_MDA":             [...],
    "top3_SFI":             [...],
    "consensus_top":        list(set(top3_MDI) & set(top3_MDA) & set(top3_SFI)),
    "delta_net_sharpe":     results_full["sr"] - results_base["sr"],
    "delta_DSR_p":          results_full["dsr_p"] - results_base["dsr_p"],
    "delta_PBO":            results_full["pbo"] - results_base["pbo"],
    "verdict":              _verdict(...),
}
```

`_verdict` 規則（明確、可重複）：
- `improved`：Δnet_sharpe > 0 **且** ΔDSR_p < 0（更顯著）**且** ΔPBO ≤ 0
- `worse`：Δnet_sharpe < 0 **或** ΔDSR_p > 0.1（明顯不顯著化）**或** ΔPBO > 0.2
- `neutral`：其餘

### Cell 12 — log_change

獨立 cell（與 05 模式同），from-scratch 可單獨重跑、不會觸發上游。

---

## 錯誤處理 / 失敗模式

| 失敗 | 偵測 | 處理 |
|---|---|---|
| ccxt funding/OI API 改名或下架 | loader 抓不到資料 | 拋 `ValueError` 並指引切回 `refresh=False` 用快取 |
| alternative.me 限流 | HTTP 429 | 退避 + 重試 1 次；仍失敗則回退到 cache |
| 4 個資料源時間範圍不重疊 | Cell 2 交集為空 | 拋訊息提示縮 SINCE / UNTIL |
| FFD 在 d sweep 全段都 non-stationary | `best_d` undefined | 回退 d=1.0 並印警告 |
| ADF 對短序列回 NaN | 警告並跳過該 d | 不終止 |
| MDA 的 log_loss 在 y 全是 0 或 1 時崩 | 預先 `y.nunique() < 2` 檢查 | 跳過該 fold |
| SFI 在某特徵 NaN 過多訓不出 | RF fit 失敗 | 該特徵 SFI = NaN，圖上灰色標出 |

---

## 測試

Notebook 與 05 同樣不寫 unit test（per Phase 2 約定），靠：
1. **Cell 2 列印**：4 個資料源時間範圍交集 + events 數
2. **Cell 3 ADF 圖**：可肉眼確認 d sweep 單調趨勢
3. **Cell 6 NaN 表**：每個特徵漏掉幾筆
4. **Cell 10 panel verdict**：自動判讀避免主觀

`shared/data_loader.py` 三個新 loader 寫小型 smoke test 於 notebook Cell 2 內：印第一筆與最後一筆 timestamp，肉眼比對是否合理。

---

## 結業檢核表（NOTES.md 用）

完成下列全部才能進入 07-實盤連線：

- [ ] 我能說出 d 選 0.X 是因為 ADF p 在那裡跨過 0.05、corr 還剩 ~Y
- [ ] 我能比較 MDI / MDA / SFI 三張榜，指出至少 1 個「MDI 高但 MDA 低」的 cardinality 偏誤案例
- [ ] 我能指出三件組交集的 top 3 特徵，並解釋為什麼三榜都進前段才可信
- [ ] 我能說出加完特徵後 net Sharpe / DSR p / PBO 各漲了多少、verdict 是什麼
- [ ] 我能說出 funding / OI / F&G 哪個對我的策略最有用（用 MDA 或 SFI 排名說）
- [ ] 我能說出哪個特徵是「相依性高 → MDA 看不見、SFI 看得見」的代表案例
- [ ] （承接 07）我能說出實盤連線前要先解決的兩個資料延遲問題

---

## 開放問題（spec 階段先標出，實作時或實驗後解）

1. CUSUM event 觸發稀疏時，`bars_since_cusum` 可能長時間單調遞增——是否要 log scale？(實作時觀察分佈再決定)
2. F&G 是日頻、forward-fill 到 1h 會造成 24 根重複值——對 MDI 的 split count 是否有影響？(視結果調整)
3. funding/OI 的 perpetual 資料早期（< 2020）可能缺；若 SINCE 推到更早需要 warmup 切片邏輯。(目前 SINCE=2025 沒這問題)

---

## 與 04 / 05 spec 的差異點摘要

| | 04 Bet Sizing | 05 Performance Eval | **06 Feature Engineering** |
|---|---|---|---|
| 主要演算法位置 | notebook | notebook | notebook |
| shared/ 動的東西 | `metrics.py`（新增） | `metrics.py`（擴充 6 個指標） | **`data_loader.py`（擴 3 個 loader）** |
| 新 dependency | — | — | **statsmodels** |
| cell 數 | 6 | 11 | **13** |
| log_change 位置 | 與 summary 同 cell | 獨立 cell（Cell 9） | 獨立 cell（Cell 12） |
| 驗證/評估範圍 | 最小尺（Sharpe + DD） | 五個方向 | **三件組 + 05 三件事重跑** |

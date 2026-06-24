# 07 · Live Trading — Design Spec

> 把 04~06 累積的「策略 + bet sizing + 特徵 + 性能評估」接成一條可實際下單的迴路：
> 在永續資料上重訓模型 → live-equivalent 特徵流（lookahead-safe）→
> 本地 PaperBroker 跑歷史 replay → fapi-testnet 真實 API snapshot demo。
>
> 這份 spec 回答 06 結業檢核表的橋接題：
> 「實盤連線前要先解決的兩個資料延遲問題」（funding 8h、fng 1d → 1h decision grid）
> 以及把訓練資料從現貨切到永續所衍生的所有 ripple effects（funding cost、basis、槓桿風險）。

---

## 動機與背景

06 完成後留下三項觀察：

1. **訓練資料／執行資料口徑不一致**：06 整章策略 OHLCV 走現貨（`BTC/USDT`），alt-data 卻走永續（`BTC/USDT:USDT`）。要進 live 交易就得統一 — 而且現實上開倉的會是永續（槓桿、流動性、做空便利）。
2. **資料延遲問題還沒解**：06 的 funding／fng 是「全段一次 ffill 再切片」做法，沒有實際模擬 live 收到資料的延遲，潛在 lookahead bias 從未被驗證過。
3. **永續特有的 PnL／風險還沒納入**：funding cost 是真實 PnL 拖累、槓桿放大波動、liquidation 是 backtest 沒有的單向風險。06 的 net Sharpe / DSR / PBO 沒蓋這些。

07 同時補三塊：
- 把訓練資料切到永續、重跑 06 的訓練 pipeline（產出 artifact）。
- 建出 live-equivalent 特徵流，並用兩道 assert 證明 lookahead bias 被釘死。
- 把 funding / 槓桿 / liquidation / kill switch 全納入 PaperBroker 的 PnL accounting。
- 最後接 fapi-testnet snapshot 證明訂單狀態機真的接得起來。

---

## 範圍 Scope

### 包進來的

| # | 主題 | 對應 06 ↔ 07 改變 |
|---|---|---|
| 1 | **訓練資料切到永續** | OHLCV 改 `BTC/USDT:USDT`，重跑 06 簡化版（不再重複 MDI/MDA/SFI 診斷圖） |
| 2 | **Live feature pipeline** | funding／fng 用「分鐘級可調 lag」+ asof-merge，淘汰 06 的 `shift(1)` 黑盒 |
| 3 | **Lookahead bias 驗證** | bar-by-bar vs full-batch、random-prefix injection 兩道 assert |
| 4 | **PaperBroker** | replay 模式下完整 PnL accounting（fee + slippage + funding + liquidation + kill switch） |
| 5 | **BinanceTestnetBroker** | ccxt sandbox 模式，snapshot 一筆 LIMIT，看 order lifecycle |
| 6 | **Live vs backtest 對照** | net Sharpe / DSR / PBO 三把尺 × {no funding, with funding} × {06 spot, 07 perp} |
| 7 | **風險旋鈕互動** | leverage × daily_loss_pct heatmap，看 kill switch 觸發頻率怎麼變 |

### 砍掉（YAGNI / 留 Phase 3）

- **真錢下單**：07 完全不接生產 API。phase 3 才談監控、警示、災難復原。
- **多策略並行 / 跨幣**：07 鎖定 BTC perpetual 單一 instrument。
- **Real-time tick 主迴圈**：07 走歷史 replay 加速。real-time cron loop 是 phase 3 議題。
- **模型衰退偵測**：07 用固定 artifact、不在線上重訓。
- **OI 特徵**：沿用 06 的 `USE_OI=False` 決策（Binance 30 天限制未解）。

### 維持不動

- 04 bet sizing 公式、05 DSR/PBO 度量、06 FFD/CUSUM/alt-data feature engineering 公式都不動。
- `shared/metrics.py`、`shared/experiment_log.py`、`shared/data_loader.py` 三個現有模組不動（只新增 loader call、不改 signature）。
- `requirements.txt` 不新增依賴（ccxt、xgboost、joblib 已在內）。

---

## 架構

### 檔案佈局

```
shared/
  data_loader.py          (existing, unchanged)
  metrics.py              (existing, unchanged)
  experiment_log.py       (existing, unchanged)
  live_features.py        (NEW)
  broker.py               (NEW)

data/
  perp_meta_model_v1.joblib   (NEW artifact, by Section 2)

notebooks/07-live-trading/
  example_live_trading.ipynb  (NEW)
  NOTES.md                    (NEW, 結業檢核表 + log_change tail)
```

### Notebook 結構（7 sections / ~21 cells）

```
Cell 0       md   標題 + 06→07 改變總覽
Cell 1       md   我預期會看到什麼（跑前填）

# --- Section 1: Config + Data --------------------------
Cell 2       py   全 notebook 可調參數
Cell 3       py   load_ohlcv("BTC/USDT:USDT", "1h") + load_funding + load_fng

# --- Section 2: Re-train on perpetual -------------------
Cell 4       py   FFD + CUSUM + alt-data feature engineering（套 06 公式）
Cell 5       py   triple-barrier + meta-label + XGB fit (purged-CV refit)
Cell 6       py   save_model_artifact() → data/perp_meta_model_v1.joblib
Cell 7       py   artifact roundtrip assert

# --- Section 3: Live feature pipeline -------------------
Cell 8       py   shared/live_features.py 載入 + LAG_CFG
Cell 9       py   build_live_feature_vector() 示範 + 印一筆 t 的特徵向量
Cell 10      py   ASSERT 1: bar-by-bar vs full-batch 50 隨機 t
Cell 11      py   ASSERT 2: random-prefix injection 20 隨機 t

# --- Section 4: Replay paper trading --------------------
Cell 12      py   PaperBroker 初始化 + 風險旋鈕（LEVERAGE / DAILY_LOSS_PCT / SLIPPAGE_BPS）
Cell 13      py   replay 主迴圈
Cell 14      py   ASSERT 3: 同 seed 重跑兩次 equity byte-equal

# --- Section 5: Live vs backtest 對照 -------------------
Cell 15      py   equity / daily PnL / position 三列 × {no funding, with funding} 兩欄
Cell 16      py   verdict 表（net Sharpe / DSR / PBO × 06 spot vs 07 perp no-funding vs 07 perp with-funding）
Cell 17      py   leverage × daily_loss_pct heatmap（4×3 sweep）

# --- Section 6: Testnet snapshot ------------------------
Cell 18      md   ⚠ banner：以下會打真實 testnet API
Cell 19      py   BinanceTestnetBroker 初始化 + sandbox URL assert
Cell 20      py   下一筆 LIMIT + poll lifecycle

# --- Section 7: log_change ------------------------------
Cell 21      py   log_change（獨立執行格）
```

### 共用模組設計

#### `shared/live_features.py`

職責：把低頻 alt-data（funding 8h、fng 1d）align 到 1h 決策 grid，且**精確套用 lag（分鐘級）**保證沒有 lookahead bias。

```python
LAG_CFG = {"funding_lag_min": 5, "fng_lag_min": 240}

def align_funding_to_1h(funding_8h, target_1h_index, lag_minutes) -> pd.Series:
    """asof-merge backward；shifted index = target - lag。"""

def align_fng_to_1h(fng_1d, target_1h_index, lag_minutes) -> pd.Series:
    """同上，給日頻 fng 用。"""

def build_live_feature_vector(
    t: pd.Timestamp,
    ohlcv: pd.DataFrame,        # caller 必須已 .loc[:t]
    funding: pd.DataFrame,      # 同上
    fng: pd.DataFrame,          # 同上
    feature_config: dict,       # 從 artifact 載入：column 順序、FFD d 等
    lag_cfg: dict,
) -> pd.Series:
    """組出單個 t 的特徵向量。Column 順序 = feature_config["feature_columns"]。"""
```

#### `shared/broker.py`

```python
class BrokerInterface(Protocol):
    def submit_market(self, side, qty) -> Order: ...
    def submit_limit(self, side, qty, price) -> Order: ...
    def cancel(self, order_id) -> None: ...
    def fetch_order(self, order_id) -> Order: ...
    def fetch_position(self) -> Position: ...
    def equity(self) -> float: ...

@dataclass
class PaperBroker:
    ohlcv: pd.DataFrame
    funding_8h: pd.DataFrame
    fee_bps: float = 4.0
    slippage_bps: float = 0.0
    starting_equity: float = 10_000.0
    leverage: float = 1.0
    liq_maint_margin: float = 0.005
    daily_loss_pct: float = 0.03

    # internal state (post-init)
    _now: pd.Timestamp
    _cash: float
    _position_qty: float
    _open_orders: dict[str, Order]
    _fills: list[Fill]
    _funding_pnl: list[tuple[pd.Timestamp, float]]
    _day_anchor_equity: dict[pd.Timestamp, float]
    _killed_days: set[pd.Timestamp]

    def step(self, t: pd.Timestamp) -> None: ...
    def submit_market(self, side, qty) -> Order: ...
    def submit_limit(self, side, qty, price) -> Order: ...
    # ... rest of interface ...

class BinanceTestnetBroker:
    def __init__(self, leverage: float = 1.0):
        """Reads ENV BINANCE_TESTNET_API_KEY / _SECRET. set_sandbox_mode(True).
        Asserts ccxt URL contains 'testnet.' — refuses to start otherwise."""
```

### Artifact 設計

`save_model_artifact()` 寫入的 dict：

```python
{
    "model": xgb_classifier,
    "feature_columns": list[str],          # 訓練時 X 欄位順序
    "ffd_d": float,                        # FFD 參數
    "training_window": (since, until),
    "training_symbol": "BTC/USDT:USDT",
    "lag_cfg": LAG_CFG,                    # 訓練時用的 lag — live 也必須相同
    "shared_module_hash": git_commit_sha,
    "saved_at": utcnow(),
}
```

`load_model_artifact()` 三項 assert：
- `feature_columns` 跟當下 `build_live_feature_vector()` 產出對得上
- `training_symbol == LIVE_SYMBOL`
- `lag_cfg == LAG_CFG`（不一致就拋錯，避免「訓練時 lag=5 但 live 用 lag=60」）

`shared_module_hash` 對不上只 print warning（不阻斷）。

---

## 各 Section 詳細設計

### Section 1 — Config + Data（Cells 2-3）

可調參數區（全 notebook 唯一一處）：

```python
# === Symbol / data window ===
LIVE_SYMBOL    = "BTC/USDT:USDT"
SINCE          = "2025-01-01"
UNTIL          = None
REPLAY_DAYS    = 60                  # Section 4 replay 視窗

# === 06 carry-over：FFD / CUSUM / alt-data ===
FFD_THRESH     = 1e-5
D_SWEEP        = np.arange(0.0, 1.05, 0.1)
SIGNIF_LEVEL   = 0.05
CUSUM_H_MULT   = 3.0
VOL_WINDOW     = 24
FUNDING_EMA    = 24
USE_OI         = False               # 沿用 06 決策
FNG_DELTA      = 168

# === Live feature lag（07 新增）===
FUNDING_LAG_MIN = 5
FNG_LAG_MIN     = 240

# === Risk knobs（07 新增 — 連動，請成對調）===
LEVERAGE         = 1.0
LIQ_MAINT_MARGIN = 0.005
DAILY_LOSS_PCT   = 0.03
SLIPPAGE_BPS     = 0
FEE_BPS          = 4.0

# === 05 carry-over：metrics ===
N_BOOT     = 1000
N_GROUPS   = 6
TEST_K     = 2
CSCV_S     = 8
```

Cell 3 抓 4 個資料源（OHLCV 改永續、funding 與 fng 同 06），印每個資料源的 timestamp 範圍 + 交集視窗 + Replay 視窗起訖。

### Section 2 — Re-train on perpetual（Cells 4-7）

複用 06 的 FFD / CUSUM / alt-data feature engineering 公式（直接抄 cell 程式碼進來，不抽 shared module；公式短、抽掉反而難調）。但跳過 06 的診斷面：
- **不畫** MDI / MDA / SFI（06 已驗過，phase 2 知識已建立）
- **不畫** d sweep panel（只印挑到的 best_d 與 corr）
- **不畫** CUSUM ratio 圖
- 只印 key numbers：`best_d, n_events, label_distribution, training_OOF_logloss`

Cell 6 `save_model_artifact()` 後 Cell 7 跑 roundtrip assert（3 筆 sample X 進 model 跟進 loaded model，`np.allclose`）。

### Section 3 — Live feature pipeline（Cells 8-11）

Cell 9 印一筆示範：取 `t = recent_index[-100]`，呼叫 `build_live_feature_vector(t, ...)`，印出每個欄位的值 + 對應低頻來源時間戳，肉眼確認 lag 落點對。

Cell 10 — ASSERT 1（bar-by-bar vs full-batch）：

```python
full_batch = build_full_feature_panel(
    ohlcv, funding, fng, feature_config, LAG_CFG
)
for t in random.sample(list(target_index[100:]), 50):
    live_x = build_live_feature_vector(
        t, ohlcv.loc[:t], funding.loc[:t], fng.loc[:t],
        feature_config, LAG_CFG,
    )
    assert np.allclose(live_x.values, full_batch.loc[t].values), f"lookahead at {t}"
print("PASS: bar-by-bar == full-batch on 50 random timestamps")
```

Cell 11 — ASSERT 2（random-prefix injection）：

```python
for t in random.sample(list(target_index[100:-100]), 20):
    poisoned = funding.copy()
    poisoned.loc[poisoned.index > t] = 99.0
    x_poisoned = build_live_feature_vector(
        t, ohlcv.loc[:t], poisoned.loc[:t], fng.loc[:t],
        feature_config, LAG_CFG,
    )
    x_clean = build_live_feature_vector(
        t, ohlcv.loc[:t], funding.loc[:t], fng.loc[:t],
        feature_config, LAG_CFG,
    )
    assert np.array_equal(x_poisoned.values, x_clean.values), f"future leaked at {t}"
print("PASS: future poisoning has no effect on 20 random timestamps")
```

### Section 4 — Replay paper trading（Cells 12-14）

Cell 12 初始化 PaperBroker，印初始 equity / leverage / daily loss 預算。

Cell 13 主迴圈骨架：

```python
artifact = load_model_artifact("data/perp_meta_model_v1.joblib")
model = artifact["model"]
feature_columns = artifact["feature_columns"]

replay_start = ohlcv.index[-REPLAY_DAYS * 24]
replay_index = ohlcv.loc[replay_start:].index

for t in replay_index:
    broker.step(t)                       # settle funding, resolve fills, check kill switch
    x = build_live_feature_vector(
        t,
        ohlcv.loc[:t], funding.loc[:t], fng.loc[:t],
        artifact, LAG_CFG,
    )
    p = model.predict_proba(x.values.reshape(1, -1))[0, 1]
    size = bet_size(p, side, ...)        # 04 bet sizing 公式
    if size != 0:
        broker.submit_market(side, abs(size))
```

Cell 14 — ASSERT 3：同 seed 重跑兩次，equity series byte-equal（捕捉 PaperBroker 內任何 non-deterministic 狀態）。

### Section 5 — Live vs backtest 對照（Cells 15-17）

Cell 15 — 三列 × 兩欄 panel（matplotlib subplot）：

```
                    no funding cost          with funding cost
              ┌──────────────────────┬──────────────────────┐
   Equity     │  equity curve        │  equity curve        │
   curve      │  + kill switch dots  │  + kill switch dots  │
              ├──────────────────────┼──────────────────────┤
   Daily      │  green/red bars      │  green/red bars      │
   PnL        │                      │                      │
              ├──────────────────────┼──────────────────────┤
   Position   │  shaded long/short   │  shaded long/short   │
   over time  │                      │                      │
              └──────────────────────┴──────────────────────┘
```

所有 axis label / title / legend 純 ASCII（沿 CLAUDE.md 規則）。

Cell 16 — verdict 並排表（DataFrame.to_string）：

```
                   06 spot   07 perp (no funding)   07 perp (with funding)
net_Sharpe         X.XX      X.XX                   X.XX
DSR_p              X.XX      X.XX                   X.XX
PBO                X.XX      X.XX                   X.XX
total_fees ($)     X         X                      X
total_funding ($)  0         0                      X
kill_switch_days   0         N                      N
verdict            neutral   ?                      ?
```

06 spot verdict 從 Cell 2 頂端的 hard-coded dict 讀（避免解 06 NOTES 字串）：

```python
BASELINE_06_VERDICT = {
    "net_Sharpe": 2.32,    # 06 最終 log 觀察值
    "DSR_p":      0.082,
    "PBO":        0.0,
    "verdict":    "neutral",
}
```

Cell 17 — leverage × daily_loss_pct heatmap：

```python
LEV_SWEEP  = [1, 2, 3, 5]
LOSS_SWEEP = [0.01, 0.03, 0.05]
results = {}
for lev in LEV_SWEEP:
    for loss in LOSS_SWEEP:
        sub_broker = PaperBroker(..., leverage=lev, daily_loss_pct=loss)
        run_replay(sub_broker, ...)
        results[(lev, loss)] = (sub_broker.kill_switch_count, sub_broker.equity())
```

兩張 heatmap 並排：左 = `kill_switch_days`、右 = `final_equity`。X 軸 leverage、Y 軸 daily_loss_pct。

執行成本估計：4 × 3 = 12 次 replay × ~1440 個 1h step = ~17k step，整體 ~1-3 分鐘。可接受。

### Section 6 — Testnet snapshot（Cells 18-20）

Cell 18 — markdown banner：

```markdown
---
## ⚠ Section 6 — 以下會打真實 fapi-testnet API
這段會用 ENV var `BINANCE_TESTNET_API_KEY` / `_SECRET` 連 https://testnet.binancefuture.com。
如果只想看 replay 結果，可以直接跳到 Section 7 log_change。
---
```

Cell 19 — broker 初始化 + sanity check：

```python
testnet = BinanceTestnetBroker(leverage=LEVERAGE)
print("API URL:", testnet.ex.urls["api"]["public"])
assert "testnet" in testnet.ex.urls["api"]["public"]
bal = testnet.ex.fetch_balance()
print(f"USDT free: {bal['USDT']['free']}")
assert bal["USDT"]["free"] > 0, "請去 https://testnet.binancefuture.com 領模擬 USDT"
testnet.ex.set_leverage(int(LEVERAGE), LIVE_SYMBOL)
```

Cell 20 — 下一筆 LIMIT + poll：

```python
now = pd.Timestamp.utcnow().floor("1h")
recent_ohlcv   = data_loader.load_ohlcv(LIVE_SYMBOL, "1h", since=str((now - pd.Timedelta(days=7)).date()))
recent_funding = data_loader.load_funding_rate(LIVE_SYMBOL, since=str((now - pd.Timedelta(days=7)).date()))
recent_fng     = data_loader.load_fear_greed(since=str((now - pd.Timedelta(days=30)).date()))
x = build_live_feature_vector(now, recent_ohlcv, recent_funding, recent_fng, artifact, LAG_CFG)
p = model.predict_proba(x.values.reshape(1, -1))[0, 1]
side = "buy" if p > 0.55 else ("sell" if p < 0.45 else None)
if side:
    last = testnet.ex.fetch_ticker(LIVE_SYMBOL)["last"]
    px = last * (0.999 if side == "buy" else 1.001)
    order = testnet.submit_limit(LIVE_SYMBOL, side, qty=0.001, price=px)
    for _ in range(20):
        time.sleep(3)
        o = testnet.fetch_order(order.id)
        print(f"{o.status}: filled {o.filled_qty}/{o.qty}")
        if o.status in ("filled", "canceled"):
            break
else:
    print(f"p={p:.3f} in neutral zone, no order placed")
```

### Section 7 — log_change（Cell 21）

獨立 cell，與其他 cell 不混。沿 Phase 2 慣例（[[phase2-labor-division]]）：

```python
log_change(
    notebook="07-live-trading",
    what=f"REPLAY_DAYS={REPLAY_DAYS}, FUNDING_LAG_MIN={FUNDING_LAG_MIN}, "
         f"FNG_LAG_MIN={FNG_LAG_MIN}, FEE_BPS={FEE_BPS}, SLIPPAGE_BPS={SLIPPAGE_BPS}, "
         f"LEVERAGE={LEVERAGE}, DAILY_LOSS_PCT={DAILY_LOSS_PCT}, USE_OI={USE_OI}",
    why=REASON,
    observed=f"net_Sharpe(no_funding)={s_nf:.3f}, "
             f"net_Sharpe(with_funding)={s_wf:.3f}, "
             f"funding_drag={s_nf - s_wf:.3f}, "
             f"kill_switch_days={kill_days}, "
             f"testnet_last_order_status={last_status}",
)
```

---

## Safety / 錯誤處理（6 道閘門）

| # | 閘門 | 在哪裡 | 抓什麼 |
|---|---|---|---|
| 1 | Sandbox-only assert | `BinanceTestnetBroker.__init__` 結尾 | ccxt URL 沒有 `testnet.` 前綴就 hard-fail |
| 2 | 模型 artifact 版本鎖 | `load_model_artifact()` | feature_columns / training_symbol / lag_cfg 對不上就拋錯 |
| 3 | Replay/live 邏輯隔離 | 整個 notebook 結構 | PaperBroker 跟 testnet broker 不共用 state；markdown banner 隔開 |
| 4 | log_change 獨立 cell | Cell 21 | 不會被前面重跑成本拖累，可獨立紀錄 |
| 5 | Daily loss kill switch | PaperBroker.step / submit | 當日 equity 跌破 `DAILY_LOSS_PCT` 後當日 reject 新單；跨日重設 |
| 6 | Leverage + liquidation | PaperBroker._check_liquidation | equity ≤ notional × `LIQ_MAINT_MARGIN` 強平到平倉 |

---

## 驗證層（5 個 ASSERT）

| # | Cell | 抓什麼 |
|---|---|---|
| 1 | Cell 7 — artifact roundtrip | model 儲存／載入後預測結果不變 |
| 2 | Cell 10 — bar-by-bar vs full-batch | 任何 rolling 偷看未來的運算式都會被攔 |
| 3 | Cell 11 — random-prefix injection | 切片邏輯漏看一格都會被攔（比 #2 嚴） |
| 4 | Cell 14 — replay 確定性 | 同 seed 跑兩次 equity byte-equal |
| 5 | Cell 19 — sandbox URL | ccxt URL 必含 `testnet.`、testnet USDT > 0 |

---

## 結業檢核表（寫進 `notebooks/07-live-trading/NOTES.md`）

完成下列全部才算 07 ok（也才完成 Phase 2）：

- [ ] 我能說出 `FUNDING_LAG_MIN` / `FNG_LAG_MIN` 預設值（5 / 240）是怎麼來的
- [ ] 我能描述兩道 lookahead bias assert 各自抓什麼、為什麼 random-prefix injection 更嚴格
- [ ] 我能說出加 funding cost 後 net Sharpe 從 X.XX 掉到 Y.YY、drag 約 N bps/day，並說明 long bias 對 funding drag 的方向偏好
- [ ] 我能對照 06 spot verdict vs 07 perp（no funding）vs 07 perp（with funding）三組三把尺；解耦「訓練資料切換」與「funding cost 加進來」哪個是 verdict 改變的主因
- [ ] 我看著 leverage × daily_loss_pct heatmap 能說出自己 risk budget 落哪一格、為什麼選那格
- [ ] 我能描述 fapi-testnet LIMIT 從 `new` → `partial` → `filled` 中間每個狀態的意義
- [ ] （Bridge to Phase 3）我能說出 paper trading → 真錢上線中間還缺哪三件事
      —— hint: 監控/警示、模型衰退偵測、災難復原

---

## 不做的事（YAGNI / phase 3）

- 真錢 API、生產環境連線
- 多策略 / 多 instrument
- Real-time tick loop（cron job、persistent process）
- 模型在線重訓 / 衰退偵測
- OI 特徵（沿用 06 的 `USE_OI=False`）
- Slack / Discord 告警、PagerDuty 整合
- Order book / tick-level microstructure feature

---

## 相關文件

- `docs/superpowers/specs/2026-06-11-feature-engineering-design.md` — 06 spec，FFD/CUSUM/alt-data 公式來源
- `notebooks/06-feature-engineering/NOTES.md` — 06 結業檢核表 + 最末 log_change 觀察值（baseline）
- memory [[phase2-roadmap]] — 07 是 Phase 2 最後一章
- memory [[phase2-labor-division]] — Claude 寫 cell、使用者調參的分工
- memory [[feedback-matplotlib-ascii-only]] — 圖表 ASCII-only 規則

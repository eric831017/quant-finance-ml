"""Broker abstraction for 07-live-trading.

Two implementations:

- PaperBroker — offline replay. Drives off pre-loaded 1h OHLCV plus 8h funding
  history. Market fill = next bar's open. Limit fill = first subsequent bar
  whose high/low touches the limit price. fee_bps and slippage_bps charged on
  every fill (slippage adds adverse price impact). Funding cost settled every
  8h on the position notional. Daily loss kill switch and leverage liquidation.

- BinanceTestnetBroker — thin ccxt sandbox wrapper. Used only by Section 6 of
  the notebook for a one-shot snapshot demo. Refuses to start if ccxt's URL
  doesn't contain 'testnet.'.

The two share BrokerInterface; the notebook never silently substitutes one for
the other.
"""
from __future__ import annotations

import os
import uuid
from dataclasses import dataclass, field
from typing import Optional, Protocol

import numpy as np
import pandas as pd


# ---------- shared dataclasses ----------

@dataclass
class Order:
    id: str
    side: str            # 'buy' or 'sell'
    qty: float
    order_type: str      # 'market' or 'limit'
    price: Optional[float] = None
    status: str = "new"  # new | filled | partial | canceled | rejected_*
    filled_qty: float = 0.0
    filled_avg_price: float = 0.0


@dataclass
class Fill:
    timestamp: pd.Timestamp
    side: str
    qty: float
    price: float
    fee: float


@dataclass
class Position:
    qty: float = 0.0       # signed: + long, - short
    avg_price: float = 0.0


# ---------- protocol ----------

class BrokerInterface(Protocol):
    def submit_market(self, side: str, qty: float) -> Order: ...
    def submit_limit(self, side: str, qty: float, price: float) -> Order: ...
    def cancel(self, order_id: str) -> None: ...
    def fetch_order(self, order_id: str) -> Order: ...
    def fetch_position(self) -> Position: ...
    def equity(self) -> float: ...


# ---------- PaperBroker ----------

@dataclass
class PaperBroker:
    ohlcv: pd.DataFrame                # index UTC, columns include open/high/low/close
    funding_8h: pd.DataFrame           # index UTC, column 'funding_rate'
    fee_bps: float = 4.0
    slippage_bps: float = 0.0
    starting_equity: float = 10_000.0
    leverage: float = 1.0
    liq_maint_margin: float = 0.005
    daily_loss_pct: float = 0.03

    _now: pd.Timestamp = field(init=False, default=pd.Timestamp("1970-01-01", tz="UTC"))
    _cash: float = field(init=False, default=0.0)
    _position: Position = field(init=False, default_factory=Position)
    _position_open_ts: Optional[pd.Timestamp] = field(init=False, default=None)
    _open_orders: dict = field(init=False, default_factory=dict)
    _orders_by_id: dict = field(init=False, default_factory=dict)
    _fills: list = field(init=False, default_factory=list)
    _funding_settled: set = field(init=False, default_factory=set)
    funding_pnl_series: dict = field(init=False, default_factory=dict)
    equity_series: dict = field(init=False, default_factory=dict)
    _day_anchor_equity: dict = field(init=False, default_factory=dict)
    kill_switch_days: set = field(init=False, default_factory=set)
    liquidated: bool = field(init=False, default=False)

    def __post_init__(self):
        self._cash = self.starting_equity
        # Normalize funding index to settle timestamps once
        self._funding_idx = self.funding_8h.sort_index().index
        self._funding_vals = self.funding_8h.sort_index()["funding_rate"].values

    # ----- public API -----

    def step(self, t: pd.Timestamp) -> None:
        """Advance broker time to t. Settles funding, fills open limit orders
        whose price touched within bar t, checks kill switch and liquidation,
        then records equity.
        """
        self._now = t
        if self.liquidated:
            self.equity_series[t] = self.equity()
            return

        self._settle_funding_through(t)
        self._resolve_limit_orders(t)
        self._check_liquidation(t)
        self._check_kill_switch(t)
        self.equity_series[t] = self.equity()

    def submit_market(self, side: str, qty: float) -> Order:
        return self._submit(side, qty, order_type="market", price=None)

    def submit_limit(self, side: str, qty: float, price: float) -> Order:
        return self._submit(side, qty, order_type="limit", price=price)

    def cancel(self, order_id: str) -> None:
        if order_id in self._open_orders:
            self._open_orders[order_id].status = "canceled"
            del self._open_orders[order_id]

    def fetch_order(self, order_id: str) -> Order:
        try:
            return self._orders_by_id[order_id]
        except KeyError:
            raise KeyError(order_id)

    def fetch_position(self) -> Position:
        return Position(qty=self._position.qty, avg_price=self._position.avg_price)

    def equity(self) -> float:
        return self._cash + self._unrealized_pnl()

    # ----- internals -----

    def _submit(self, side: str, qty: float, order_type: str, price: Optional[float]) -> Order:
        if side not in ("buy", "sell"):
            raise ValueError(f"side must be buy/sell, got {side}")
        if qty <= 0:
            raise ValueError(f"qty must be > 0, got {qty}")

        if self.liquidated:
            return Order(id=str(uuid.uuid4()), side=side, qty=qty, order_type=order_type,
                         price=price, status="rejected_liquidated")

        day = self._now.normalize()
        if day in self.kill_switch_days:
            return Order(id=str(uuid.uuid4()), side=side, qty=qty, order_type=order_type,
                         price=price, status="rejected_kill_switch")

        mark = self._mark_price()
        notional = qty * mark
        required_margin = notional / self.leverage
        if required_margin > self._cash + self._unrealized_pnl():
            return Order(id=str(uuid.uuid4()), side=side, qty=qty, order_type=order_type,
                         price=price, status="rejected_insufficient_margin")

        order = Order(id=str(uuid.uuid4()), side=side, qty=qty, order_type=order_type,
                      price=price, status="new")
        self._orders_by_id[order.id] = order
        if order_type == "market":
            self._fill_at_next_open(order)
        else:
            self._open_orders[order.id] = order
        return order

    def _fill_at_next_open(self, order: Order) -> None:
        idx = self.ohlcv.index
        loc = idx.searchsorted(self._now, side="right")
        if loc >= len(idx):
            order.status = "rejected_no_next_bar"
            return
        next_bar = self.ohlcv.iloc[loc]
        px = float(next_bar["open"])
        # slippage: adverse price impact in bps
        if order.side == "buy":
            px *= (1.0 + self.slippage_bps / 10_000.0)
        else:
            px *= (1.0 - self.slippage_bps / 10_000.0)
        self._apply_fill(order, qty=order.qty, price=px, ts=idx[loc])
        order.status = "filled"

    def _resolve_limit_orders(self, t: pd.Timestamp) -> None:
        if not self._open_orders or t not in self.ohlcv.index:
            return
        bar = self.ohlcv.loc[t]
        hi = float(bar["high"])
        lo = float(bar["low"])
        to_remove = []
        for oid, order in self._open_orders.items():
            if order.price is None:
                continue
            touched = (order.side == "buy" and lo <= order.price) or \
                      (order.side == "sell" and hi >= order.price)
            if touched:
                self._apply_fill(order, qty=order.qty, price=order.price, ts=t)
                order.status = "filled"
                to_remove.append(oid)
        for oid in to_remove:
            del self._open_orders[oid]

    def _apply_fill(self, order: Order, qty: float, price: float, ts: pd.Timestamp) -> None:
        signed_qty = qty if order.side == "buy" else -qty
        fee = abs(qty) * price * self.fee_bps / 10_000.0
        # futures-style: only fees debit cash on entry; realized PnL credited on close
        self._cash -= fee
        # position update (weighted avg if same direction; reduces/reverses otherwise)
        old_qty = self._position.qty
        new_qty = old_qty + signed_qty
        if old_qty == 0 or (old_qty * signed_qty) > 0:
            # Opening or adding to position — no realized PnL
            total_cost = old_qty * self._position.avg_price + signed_qty * price
            self._position.qty = new_qty
            self._position.avg_price = total_cost / new_qty if new_qty != 0 else 0.0
        else:
            # Reducing or reversing position — credit realized PnL for closed portion
            closed_qty = min(abs(old_qty), abs(signed_qty))
            old_sign = 1.0 if old_qty > 0 else -1.0
            realized_pnl = old_sign * closed_qty * (price - self._position.avg_price)
            self._cash += realized_pnl
            self._position.qty = new_qty
            if new_qty == 0:
                self._position.avg_price = 0.0
            elif (new_qty * old_qty) < 0:
                # Position reversed; new avg_price is the fill price
                self._position.avg_price = price
        # Track when position transitions open/closed for funding scope
        if old_qty == 0 and new_qty != 0:
            self._position_open_ts = ts
        elif new_qty == 0:
            self._position_open_ts = None
        order.filled_qty += qty
        order.filled_avg_price = price
        f = Fill(timestamp=ts, side=order.side, qty=qty, price=price, fee=fee)
        f._order_id = order.id
        self._fills.append(f)

    def _mark_price(self) -> float:
        idx = self.ohlcv.index
        if self._now in idx:
            return float(self.ohlcv.loc[self._now]["close"])
        loc = idx.searchsorted(self._now, side="right") - 1
        if loc < 0:
            return float(self.ohlcv.iloc[0]["open"])
        return float(self.ohlcv.iloc[loc]["close"])

    def _unrealized_pnl(self) -> float:
        if self._position.qty == 0:
            return 0.0
        return self._position.qty * (self._mark_price() - self._position.avg_price)

    def _settle_funding_through(self, t: pd.Timestamp) -> None:
        if self._position.qty == 0:
            return
        # iterate funding settles <= t that have not been applied
        loc_end = self._funding_idx.searchsorted(t, side="right")
        for i in range(loc_end):
            ts = self._funding_idx[i]
            if ts in self._funding_settled:
                continue
            # Skip funding events that pre-date this position's open
            if self._position_open_ts is not None and ts < self._position_open_ts:
                self._funding_settled.add(ts)
                continue
            rate = float(self._funding_vals[i])
            mark = float(self.ohlcv.loc[self.ohlcv.index.asof(ts), "close"])
            # convention: long pays when rate > 0
            pnl = -self._position.qty * mark * rate
            self._cash += pnl
            self.funding_pnl_series[ts] = self.funding_pnl_series.get(ts, 0.0) + pnl
            self._funding_settled.add(ts)

    def _check_liquidation(self, t: pd.Timestamp) -> None:
        if self._position.qty == 0:
            return
        notional = abs(self._position.qty) * self._mark_price()
        if self.equity() <= notional * self.liq_maint_margin:
            self._force_flat(t, reason="liquidated")
            self.liquidated = True

    def _force_flat(self, t: pd.Timestamp, reason: str) -> None:
        if self._position.qty == 0:
            return
        side = "sell" if self._position.qty > 0 else "buy"
        order = Order(id=str(uuid.uuid4()), side=side, qty=abs(self._position.qty),
                      order_type="market", status="new")
        self._fill_at_next_open(order)
        order.status = f"filled_{reason}"

    def _check_kill_switch(self, t: pd.Timestamp) -> None:
        day = t.normalize()
        if day not in self._day_anchor_equity:
            self._day_anchor_equity[day] = self.equity()
            return
        anchor = self._day_anchor_equity[day]
        daily_pnl_pct = (self.equity() - anchor) / max(anchor, 1e-9)
        if daily_pnl_pct <= -self.daily_loss_pct:
            self.kill_switch_days.add(day)


# ---------- BinanceTestnetBroker ----------

class BinanceTestnetBroker:
    """ccxt sandbox wrapper for Binance fapi-testnet.

    Reads ENV BINANCE_TESTNET_API_KEY / BINANCE_TESTNET_API_SECRET.
    Refuses to start if either is missing OR if ccxt's URL doesn't contain
    'testnet.' after set_sandbox_mode.
    """

    def __init__(self, leverage: float = 1.0, symbol: str = "BTC/USDT:USDT"):
        import ccxt
        key = os.environ.get("BINANCE_TESTNET_API_KEY")
        secret = os.environ.get("BINANCE_TESTNET_API_SECRET")
        if not key or not secret:
            raise RuntimeError(
                "Missing BINANCE_TESTNET_API_KEY / BINANCE_TESTNET_API_SECRET. "
                "Get a free testnet key at https://testnet.binancefuture.com."
            )
        self.symbol = symbol
        self.leverage = leverage
        self.ex = ccxt.binanceusdm({
            "apiKey": key, "secret": secret, "enableRateLimit": True,
        })
        self.ex.set_sandbox_mode(True)
        public_url = self.ex.urls.get("api", {}).get("public", "")
        if "testnet." not in str(public_url):
            raise RuntimeError(
                f"Sandbox failed — ccxt URL = {public_url}. REFUSING TO TRADE."
            )

    def set_leverage(self) -> dict:
        return self.ex.set_leverage(int(self.leverage), self.symbol)

    def submit_market(self, side: str, qty: float) -> Order:
        r = self.ex.create_order(self.symbol, "market", side, qty)
        return self._to_order(r)

    def submit_limit(self, side: str, qty: float, price: float) -> Order:
        r = self.ex.create_order(self.symbol, "limit", side, qty, price)
        return self._to_order(r)

    def cancel(self, order_id: str) -> None:
        self.ex.cancel_order(order_id, self.symbol)

    def fetch_order(self, order_id: str) -> Order:
        r = self.ex.fetch_order(order_id, self.symbol)
        return self._to_order(r)

    def fetch_position(self) -> Position:
        positions = self.ex.fetch_positions([self.symbol])
        for p in positions:
            if p.get("contracts", 0):
                contracts = float(p["contracts"])
                side_sign = 1.0 if p.get("side") == "long" else -1.0
                return Position(qty=contracts * side_sign, avg_price=float(p.get("entryPrice", 0.0)))
        return Position(qty=0.0, avg_price=0.0)

    def equity(self) -> float:
        bal = self.ex.fetch_balance()
        return float(bal.get("USDT", {}).get("total", 0.0))

    @staticmethod
    def _to_order(r: dict) -> Order:
        return Order(
            id=str(r.get("id", "")),
            side=str(r.get("side", "")),
            qty=float(r.get("amount", 0.0)),
            order_type=str(r.get("type", "")),
            price=float(r["price"]) if r.get("price") is not None else None,
            status=str(r.get("status", "open")),
            filled_qty=float(r.get("filled", 0.0)),
            filled_avg_price=float(r.get("average") or 0.0),
        )

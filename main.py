#!/usr/bin/env python3
"""Tide-and-Trail Rider: hourly Solana bars-replay paper bot.

Protocol agent-fun/bars-replay/v1: JSON lines on stdin/stdout. A hello
line gives capital and symbols; each batch carries fresh hourly bars
plus the account snapshot and is answered with one reply of orders.
Orders fill next bar; sell proceeds cannot fund same-reply buys, so
buys size against cash on hand.

Strategy, deterministic (no clock, randomness, files or network):
every 4 tradable hours rank the universe by 8h momentum tempered by
distance below the 48h high (buy strength that still has headroom,
not strength already at the highs). Hold up to 3 names scoring above
+0.4%, inverse-volatility weighted, none above 26% of equity. Gross
exposure is 90% when at least half the universe is above its close
18h ago, else a 45% cash brake. A 3.5% trailing stop is checked
every bar first. If the score gate starved trading below 8 orders by
tradable bar 44, the gate drops so the minimum-trade guardrail
(>=8 trades, max drawdown <=25%) is met inside the 72h window.
"""
import json
import math
import sys

REBALANCE = 4
MAX_NAMES = 3
THRESHOLD = 0.004
NAME_CAP = 0.26
EXPOSURE_STRONG = 0.90
EXPOSURE_WEAK = 0.45
TRAIL = 0.035
SLIPPAGE_BPS = 800
MIN_ORDER_USDC = 5.0
ORDERS_CAP = 16
GATE_DROP_BAR = 40  # earlier drop: 72h window, leave room to trade
GATE_DROP_ORDERS = 8


class Bot:
    def __init__(self, hello):
        capital = hello["capital"]
        self.quote_scale = int(capital["quote_scale"])
        self.symbols = {e["symbol"]: e for e in hello["symbols"]}
        self.warmup = int(hello.get("warmup_bars") or 0)
        self.closes = {s: [] for s in self.symbols}
        self.cash = float(capital["quote_units"])
        self.equity = self.cash
        self.holdings = {}
        self.peaks = {}
        self.orders_sent = 0
        self.next_id = 0

    def absorb(self, batch):
        for bar in batch.get("bars") or []:
            hist = self.closes.get(bar["symbol"])
            if hist is None:
                continue
            c = float(bar["c"])
            if math.isfinite(c) and c > 0:
                hist.append(c)
        account = batch.get("account") or {}
        if account.get("cash_quote_units") is not None:
            self.cash = float(account["cash_quote_units"])
        if account.get("equity_quote_units") is not None:
            self.equity = float(account["equity_quote_units"])
        self.holdings = {}
        for pos in account.get("positions") or []:
            qty = float(pos["qty"])
            if qty > 0:
                self.holdings[pos["symbol"]] = qty
        self.peaks = {s: p for s, p in self.peaks.items()
                      if s in self.holdings}

    def holding_value(self, symbol):
        qty = self.holdings.get(symbol, 0)
        hist = self.closes.get(symbol) or []
        if qty <= 0 or not hist:
            return 0.0
        meta = self.symbols[symbol]
        exponent = int(meta["qty_scale"]) + int(meta["price_scale"])
        return math.floor(qty * hist[-1] * 10 ** self.quote_scale
                          / 10 ** exponent)

    @staticmethod
    def change(closes, hours):
        base = closes[max(0, len(closes) - 1 - hours)]
        return closes[-1] / base - 1 if base else 0.0

    def score(self, symbol):
        closes = self.closes[symbol]
        if len(closes) < 9:
            return None
        high48 = max(closes[-49:])
        headroom = 1 - closes[-1] / high48 if high48 else 0.0
        return (0.65 * self.change(closes, 8)
                + 0.35 * self.change(closes, 24)
                + 0.45 * headroom)

    def volatility(self, symbol):
        closes = self.closes[symbol][-25:]
        rets = [math.log(closes[i] / closes[i - 1])
                for i in range(1, len(closes)) if closes[i - 1]]
        if len(rets) < 2:
            return 0.01
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / len(rets)
        return max(math.sqrt(var), 0.002)

    def breadth(self):
        counted = above = 0
        for closes in self.closes.values():
            if len(closes) >= 2:
                counted += 1
                if closes[-1] > closes[max(0, len(closes) - 19)]:
                    above += 1
        return above / counted if counted else 0.0

    def order(self, side, symbol, field, amount):
        self.next_id += 1
        self.orders_sent += 1
        return {"side": side, "client_id": "o%d" % self.next_id,
                "symbol": symbol, field: str(int(math.floor(amount))),
                "max_slippage_bps": SLIPPAGE_BPS}

    def stop_orders(self):
        orders = []
        for symbol in sorted(self.holdings):
            hist = self.closes.get(symbol) or []
            if not hist:
                continue
            last = hist[-1]
            peak = max(self.peaks.get(symbol, last), last)
            self.peaks[symbol] = peak
            if last < peak * (1 - TRAIL):
                orders.append(self.order("sell", symbol, "qty",
                                         self.holdings[symbol]))
                self.peaks[symbol] = last
        return orders

    def targets(self, tradable_bar):
        ranked = []
        for symbol in sorted(self.symbols):
            value = self.score(symbol)
            if value is not None:
                ranked.append((value, symbol))
        if not ranked:
            return {}
        ranked.sort(key=lambda t: (-t[0], t[1]))
        picked = [s for v, s in ranked if v > THRESHOLD][:MAX_NAMES]
        if (not picked and self.orders_sent < GATE_DROP_ORDERS
                and tradable_bar >= GATE_DROP_BAR):
            picked = [s for _, s in ranked[:MAX_NAMES]]
        if not picked:
            return {}
        gross = EXPOSURE_STRONG if self.breadth() >= 0.5 else EXPOSURE_WEAK
        inv = {s: 1.0 / self.volatility(s) for s in picked}
        lightest = min(inv.values())
        inv = {s: min(v, 2 * lightest) for s, v in inv.items()}
        total = sum(inv.values())
        return {s: math.floor(min(NAME_CAP, gross * w / total) * self.equity)
                for s, w in inv.items()}

    def decide(self, seq):
        if seq < self.warmup:
            return []
        stops = self.stop_orders()
        if stops:
            return stops[:ORDERS_CAP]
        tradable = seq - self.warmup
        if tradable % REBALANCE != 0 or self.equity <= 0:
            return []
        targets = self.targets(tradable)
        min_order = math.floor(MIN_ORDER_USDC * 10 ** self.quote_scale)
        orders, wishlist = [], []
        for symbol in sorted(self.symbols):
            current = self.holding_value(symbol)
            target = targets.get(symbol, 0)
            held = self.holdings.get(symbol, 0)
            if held > 0 and target < current * 0.7 and current > min_order:
                qty = math.floor(held * min(1.0, (current - target) / current))
                if qty > 0:
                    orders.append(self.order("sell", symbol, "qty", qty))
            elif target > current * 1.3 + min_order:
                wishlist.append((symbol, target - current))
        budget = math.floor(self.cash * 0.98)
        for symbol, amount0 in wishlist:
            amount = min(amount0, budget)
            if amount < min_order:
                continue
            orders.append(self.order("buy", symbol,
                                     "notional_quote_units", amount))
            budget -= amount
        return orders[:ORDERS_CAP]


def main():
    bot = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            continue
        kind = message.get("type")
        if kind == "hello":
            bot = Bot(message)
        elif kind == "batch" and bot is not None:
            bot.absorb(message)
            sys.stdout.write(json.dumps({
                "type": "reply", "seq": message["seq"],
                "orders": bot.decide(int(message["seq"])),
            }) + "\n")
            sys.stdout.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()

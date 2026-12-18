"""Free Solana Hourly Bars Sprint bot.

Cross-sectional momentum with a trend gate and a cash refuge. Every six
hours the seven assets are ranked by volatility-normalised momentum over
12/24/48-hour lookbacks; only assets above their 26-hour EMA and with
positive momentum are held, at most three, weights capped at the 25% house
limit. When breadth is poor (SOL itself in a downtrend) total exposure is
halved, and when nothing qualifies the bot sits in cash -- in a falling
72-hour window cash beats buy-and-hold, which is the bar for a prize.
Rebalancing only trades when a weight has drifted more than 3 points, so
fees stay small against the 10 bps + slippage the harness charges.
Deterministic: no clock, no randomness, sorted iteration everywhere.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars  # noqa: E402

REBALANCE_EVERY = 6        # bars between rebalances
MAX_HOLDINGS = 3
MAX_WEIGHT = 0.25          # house cap
DRIFT_BAND = 0.03          # ignore weight drift under 3 points
MIN_NOTIONAL = 1_000_000   # harness minimum, quote units
history = {}               # symbol -> [close, ...] as floats (ratio-safe)
last_rebalance = -10**9


def ema(values, span):
    if not values:
        return None
    k = 2.0 / (span + 1)
    out = values[0]
    for v in values[1:]:
        out = v * k + out * (1 - k)
    return out


def ret(values, bars):
    if len(values) <= bars or values[-1 - bars] <= 0:
        return None
    return values[-1] / values[-1 - bars] - 1.0


def volatility(values, bars=24):
    if len(values) < 8:
        return 0.01
    rets = [math.log(values[i] / values[i - 1])
            for i in range(max(1, len(values) - bars), len(values))
            if values[i - 1] > 0 and values[i] > 0]
    if len(rets) < 4:
        return 0.01
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / len(rets)
    return max(math.sqrt(var), 0.0005)


def score(symbol):
    values = history.get(symbol, [])
    if len(values) < 30:
        return None
    r12, r24, r48 = ret(values, 12), ret(values, 24), ret(values, 48)
    if r12 is None or r24 is None:
        return None
    trend = ema(values, 26)
    if trend is None or values[-1] <= trend:
        return None
    vol = volatility(values)
    mom = 0.45 * r24 + 0.35 * r12 + 0.20 * (r48 if r48 is not None else r24)
    if mom <= 0:
        return None
    return mom / (vol * math.sqrt(24))


def target_weights(state):
    scored = []
    for symbol in sorted(state.symbols):
        s = score(symbol)
        if s is not None and s > 0.25:  # weak momentum does not cover fees
            scored.append((-s, symbol))
    scored.sort()
    picks = [symbol for _neg, symbol in scored[:MAX_HOLDINGS]]
    if not picks:
        return {}
    sol = history.get("SOL", [])
    sol_r24 = ret(sol, 24) if sol else None
    exposure = 0.85
    if sol_r24 is not None and sol_r24 < -0.03:
        exposure = 0.45
    elif len(picks) == 1:
        exposure = 0.5
    # Softmax-ish weights by score rank, each capped at the house limit.
    raw = {symbol: math.exp(-0.6 * i) for i, symbol in enumerate(picks)}
    total = sum(raw.values())
    return {symbol: min(MAX_WEIGHT, exposure * raw[symbol] / total)
            for symbol in picks}


def on_batch(state, batch):
    global last_rebalance
    for bar in batch["bars"]:
        history.setdefault(bar["symbol"], []).append(float(int(bar["c"])))
        if len(history[bar["symbol"]]) > 400:
            history[bar["symbol"]] = history[bar["symbol"]][-400:]
    if state.warming_up:
        return []
    if state.seq - last_rebalance < REBALANCE_EVERY:
        return []
    if max((len(v) for v in history.values()), default=0) < 30:
        return []
    last_rebalance = state.seq
    targets = target_weights(state)
    equity = max(state.equity, 1)
    orders = []
    # Sells first: trim or exit anything above its target by more than the band.
    for symbol in sorted(state.positions):
        holding = state.positions[symbol]
        value = state.value(symbol, holding.qty)
        current = value / equity
        target = targets.get(symbol, 0.0)
        if current - target > DRIFT_BAND and holding.qty > 0:
            frac = min(1.0, (current - target) / current) if current > 0 else 1.0
            qty = int(holding.qty * frac)
            if qty > 0 and state.value(symbol, qty) >= MIN_NOTIONAL:
                orders.append({"side": "sell", "symbol": symbol, "qty": qty,
                               "max_slippage_bps": 300})
    # Buys use cash on hand only; sell proceeds land next bar by design.
    cash = state.cash
    for symbol in sorted(targets):
        holding = state.positions.get(symbol)
        value = state.value(symbol, holding.qty) if holding else 0
        current = value / equity
        gap = targets[symbol] - current
        if gap <= DRIFT_BAND:
            continue
        room = state.weight_room(symbol)
        amount = int(min(gap * equity, cash * 0.98, room))
        if amount >= MIN_NOTIONAL:
            orders.append({"side": "buy", "symbol": symbol,
                           "notional_quote_units": amount,
                           "max_slippage_bps": 300})
            cash -= amount
    return orders[: state.hello["caps"]["max_orders_per_bar"]]


if __name__ == "__main__":
    makefun_bars.run(on_batch)

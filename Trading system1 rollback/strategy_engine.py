import numpy as np


def detect_support_resistance(prices, window=20):
    levels = []
    for i in range(window, len(prices) - window):
        segment = prices[i - window:i + window]
        if prices[i] == min(segment):
            levels.append(("support", prices[i]))
        if prices[i] == max(segment):
            levels.append(("resistance", prices[i]))
    return levels


def detect_liquidity_grab(highs, lows):
    signals = []
    for i in range(2, len(highs)):
        if highs[i] > highs[i - 1] and highs[i] > highs[i - 2]:
            signals.append(("buy_liquidity", i))
        if lows[i] < lows[i - 1] and lows[i] < lows[i - 2]:
            signals.append(("sell_liquidity", i))
    return signals


def detect_market_structure(prices):
    hh = 0
    ll = 0
    for i in range(1, len(prices)):
        if prices[i] > prices[i - 1]:
            hh += 1
        else:
            ll += 1
    if hh > ll:
        return "uptrend"
    if ll > hh:
        return "downtrend"
    return "range"


def detect_structure_shift(prices):
    shifts = []
    for i in range(2, len(prices)):
        if prices[i] > prices[i - 1] and prices[i - 1] < prices[i - 2]:
            shifts.append(("bullish_shift", i))
        if prices[i] < prices[i - 1] and prices[i - 1] > prices[i - 2]:
            shifts.append(("bearish_shift", i))
    return shifts


def analyze_structure(candles):
    closes = np.array([c[3] for c in candles])
    highs = np.array([c[1] for c in candles])
    lows = np.array([c[2] for c in candles])

    return {
        "support_resistance": detect_support_resistance(closes),
        "liquidity": detect_liquidity_grab(highs, lows),
        "trend": detect_market_structure(closes),
        "structure_shifts": detect_structure_shift(closes),
        "prices": closes,
    }


def _latest_liquidity_signal(liquidity_events):
    if not liquidity_events:
        return None

    latest_kind = str(liquidity_events[-1][0])
    if latest_kind == "sell_liquidity":
        return "BUY"
    if latest_kind == "buy_liquidity":
        return "SELL"
    return None


def rank_strategies(structure):
    prices = structure["prices"]
    last = prices[-1]
    trend = structure.get("trend")
    liquidity_events = structure.get("liquidity") or []

    strategies = []

    if trend == "uptrend":
        strategies.append({
            "name": "Trend Pullback Buy",
            "probability": 0.78,
            "entry": last,
            "stop": last + 20,
            "target": last - 40,
            "signal": "BUY",
        })

    if trend == "downtrend":
        strategies.append({
            "name": "Trend Pullback Sell",
            "probability": 0.76,
            "entry": last,
            "stop": last - 20,
            "target": last + 40,
            "signal": "SELL",
        })

    if liquidity_events:
        liquidity_signal = _latest_liquidity_signal(liquidity_events)
        if liquidity_signal not in {"BUY", "SELL"}:
            if trend == "downtrend":
                liquidity_signal = "SELL"
            else:
                liquidity_signal = "BUY"

        if liquidity_signal == "BUY":
            liquidity_name = "Liquidity Grab Reversal Buy"
            stop_level = last + 25
            target_level = last - 35
        else:
            liquidity_name = "Liquidity Grab Reversal Sell"
            stop_level = last - 25
            target_level = last + 35

        strategies.append({
            "name": liquidity_name,
            "probability": 0.72,
            "entry": last,
            "stop": stop_level,
            "target": target_level,
            "signal": liquidity_signal,
        })

    strategies.sort(key=lambda x: x["probability"], reverse=True)
    return strategies

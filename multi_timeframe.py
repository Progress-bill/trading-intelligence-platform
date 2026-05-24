def _strategy_signal(strategy):
    if not isinstance(strategy, dict):
        return None

    explicit = str(strategy.get("signal") or "").strip().upper()
    if explicit in {"BUY", "SELL"}:
        return explicit

    name = str(strategy.get("name") or "").lower()
    if "buy" in name:
        return "BUY"
    if "sell" in name:
        return "SELL"
    return None


def combine_timeframes(ltf, htf):
    htf_bias = None
    htf_signal = _strategy_signal((htf or {}).get("best_strategy") if isinstance(htf, dict) else None)
    if htf_signal == "BUY":
        htf_bias = "bullish"
    elif htf_signal == "SELL":
        htf_bias = "bearish"

    ranked = []

    for strat in (ltf or {}).get("ranking", []) if isinstance(ltf, dict) else []:
        try:
            score = float(strat.get("probability", 0.0))
        except (TypeError, ValueError):
            score = 0.0

        strat_signal = _strategy_signal(strat)

        if htf_bias == "bullish" and strat_signal == "BUY":
            score += 0.10
        if htf_bias == "bearish" and strat_signal == "SELL":
            score += 0.10

        ranked.append({
            **strat,
            "signal": strat_signal,
            "probability": min(score, 0.95),
        })

    ranked.sort(key=lambda x: x["probability"], reverse=True)

    best_strategy = ranked[0] if ranked else None

    return {
        "HTF_bias": htf_bias,
        "entry_signal": _strategy_signal(best_strategy) if best_strategy else None,
        "best_strategy": best_strategy,
        "ranking": ranked,
    }

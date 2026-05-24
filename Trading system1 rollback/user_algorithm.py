from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd


def load_chart(path):
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Image not found: {path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    return img, edges


def detect_candles(edges):
    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    candles = []

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)

        if h > 20 and w < 30:
            candles.append((x, y, w, h))

    candles = sorted(candles, key=lambda item: item[0])
    return candles


def candle_data(candles):
    data = []

    for candle in candles:
        x, y, w, h = candle
        high = y
        low = y + h
        close = (high + low) / 2
        data.append({
            "high": high,
            "low": low,
            "close": close,
        })

    return data


def detect_strategies(data):
    signals = []

    for i in range(1, len(data)):
        prev = data[i - 1]
        cur = data[i]

        # Break previous high
        if cur["high"] < prev["high"]:
            signals.append({
                "strategy": "Break Previous High",
                "entry": "BUY",
            })

        # Break previous low
        if cur["low"] > prev["low"]:
            signals.append({
                "strategy": "Break Previous Low",
                "entry": "SELL",
            })

        # Inside bar
        if cur["high"] > prev["high"] and cur["low"] < prev["low"]:
            signals.append({
                "strategy": "Inside Bar Breakout",
                "entry": "WAIT",
            })

    return signals


def detect_range(data):
    if not data:
        return None

    window = data[-5:]
    highs = [d["high"] for d in window]
    lows = [d["low"] for d in window]

    if not highs or not lows:
        return None

    if max(highs) - min(highs) < 15:
        return "Trading Range"

    return None


def candles_to_dataframe(data):
    if not data:
        return None

    df = pd.DataFrame(data)
    df = df.rename(columns={"high": "High", "low": "Low", "close": "Close"})
    return df


def compute_indicators(df):
    df = df.copy()
    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    tr = pd.concat(
        [
            (high - low).abs(),
            (high - close.shift()).abs(),
            (low - close.shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)

    df["ATR"] = tr.rolling(window=14, min_periods=1).mean()

    exp1 = close.ewm(span=12, adjust=False).mean()
    exp2 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = exp1 - exp2

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=14, min_periods=1).mean()
    avg_loss = loss.rolling(window=14, min_periods=1).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))
    df["RSI"] = df["RSI"].fillna(50)

    return df


def atr_volatility_strategy(df):
    if df is None or df.empty:
        return None

    latest = df.iloc[-1]
    atr = float(latest["ATR"])
    price = float(latest["Close"])
    macd = float(latest["MACD"])
    rsi = float(latest["RSI"])

    atr = max(5.0, atr)
    stop_distance = 0.20 * atr
    take_profit_distance = 1.5 * stop_distance

    if macd > 0 and rsi > 50:
        entry = price
        stop = price + stop_distance
        target = price - take_profit_distance
        direction = "BUY"
    else:
        entry = price
        stop = price - stop_distance
        target = price + take_profit_distance
        direction = "SELL"

    return direction, entry, stop, target


def analyze_chart(path):
    img, edges = load_chart(path)
    candles = detect_candles(edges)
    data = candle_data(candles)
    strategies = detect_strategies(data)
    range_pattern = detect_range(data)

    print("Detected Strategies:\n")
    for strat in strategies:
        print("Strategy:", strat["strategy"])
        print("Signal:", strat["entry"])
        print()

    if range_pattern:
        print("Pattern:", range_pattern)

    return {
        "strategies": strategies,
        "range_pattern": range_pattern,
        "candle_count": len(candles),
    }


def _clamp_similarity(value):
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        numeric = 0.0
    return max(0.0, min(100.0, round(numeric, 2)))


def _clamp_entry_level(value):
    try:
        numeric = int(round(float(value)))
    except (TypeError, ValueError):
        numeric = 1
    return max(1, min(3, numeric))


_TARGET_MODEL = None
_TARGET_MODEL_PATH = Path(__file__).resolve().parent / "profit_model.pkl"


def _get_target_model():
    global _TARGET_MODEL
    if _TARGET_MODEL is None and _TARGET_MODEL_PATH.exists():
        _TARGET_MODEL = joblib.load(_TARGET_MODEL_PATH)
    return _TARGET_MODEL


def _predict_target_offset(features, fallback):
    model = _get_target_model()
    if model is None:
        return fallback, False

    try:
        pred = model.predict(np.array(features).reshape(1, -1))[0]
        if isinstance(pred, (list, tuple, np.ndarray)) and len(pred) >= 3:
            entry_val, _, tp_val = pred[:3]
            offset = abs(float(tp_val) - float(entry_val))
        else:
            offset = abs(float(pred))
        return max(10, int(round(offset))), True
    except Exception:
        return fallback, False


def customize_analysis(result, features, image_path, context=None):
    """
    Plug your coded rules here.

    Inputs:
    - result: dict with base values from trained model:
        - similarity (float)
        - entry_level (int)
    - features: extracted feature vector (numpy array)
    - image_path: full path to screenshot
    - context: optional metadata from local runner, for example:
        - image_name, base_similarity, base_entry_level, feature_count

    Return:
    - dict containing updated similarity and/or entry_level
      plus any extra keys you want logged to analysis_log_local.json.
    """

    out = dict(result or {})
    similarity = float(out.get("similarity", 0.0))
    entry_level = int(out.get("entry_level", 1))

    abs_mean = float(np.mean(np.abs(features))) if len(features) else 0.0
    feature_std = float(np.std(features)) if len(features) else 0.0

    img, edges = load_chart(image_path)
    candles = detect_candles(edges)
    data = candle_data(candles)
    strategies = detect_strategies(data)
    range_pattern = detect_range(data)

    structure_trend = None
    structure_strategy = None
    structure_probability = None
    structure_ranked = None
    mtf_bias = None
    mtf_strategy = None
    mtf_probability = None
    if data:
        try:
            from strategy_engine import analyze_structure, rank_strategies

            candles_for_engine = [
                (0.0, float(item["high"]), float(item["low"]), float(item["close"]))
                for item in data
            ]
            structure_info = analyze_structure(candles_for_engine)
            structure_trend = structure_info.get("trend")
            structure_ranked = rank_strategies(structure_info)
            if structure_ranked:
                def _coerce_number(value):
                    try:
                        return float(value)
                    except (TypeError, ValueError):
                        return value

                sanitized_ranked = []
                for strat in structure_ranked:
                    sanitized_ranked.append({
                        "name": str(strat.get("name", "")),
                        "probability": _coerce_number(strat.get("probability")),
                        "entry": _coerce_number(strat.get("entry")),
                        "stop": _coerce_number(strat.get("stop")),
                        "target": _coerce_number(strat.get("target")),
                    })
                structure_ranked = sanitized_ranked
                top = structure_ranked[0]
                structure_strategy = top.get("name")
                structure_probability = top.get("probability")

            if structure_ranked:
                try:
                    from multi_timeframe import combine_timeframes

                    htf_data = data[::3] if len(data) >= 6 else data
                    htf_candles = [
                        (0.0, float(item["high"]), float(item["low"]), float(item["close"]))
                        for item in htf_data
                    ]
                    htf_info = analyze_structure(htf_candles)
                    htf_ranked = rank_strategies(htf_info)
                    htf_best = htf_ranked[0] if htf_ranked else None

                    ltf = {
                        "best_strategy": structure_ranked[0] if structure_ranked else None,
                        "ranking": structure_ranked or [],
                    }
                    htf = {
                        "best_strategy": htf_best,
                        "ranking": htf_ranked or [],
                    }

                    combined = combine_timeframes(ltf, htf)
                    mtf_bias = combined.get("HTF_bias")
                    mtf_best = combined.get("best_strategy") or {}
                    mtf_strategy = mtf_best.get("name")
                    mtf_probability = mtf_best.get("probability")
                except Exception as exc:
                    out["multi_timeframe_error"] = str(exc)
        except Exception as exc:
            out["strategy_engine_error"] = str(exc)

    entry_signal = "WAIT"
    entry_strategy = "None"
    entry_source = "strategy"

    if strategies:
        last_signal = strategies[-1]
        entry_signal = last_signal.get("entry", "WAIT")
        entry_strategy = last_signal.get("strategy", "Unknown")

    df = candles_to_dataframe(data)
    atr_direction = None
    stop_offset = max(15, int(20 * entry_level))
    atr_target_offset = max(25, int(40 * entry_level))

    if df is not None and len(df) >= 3:
        df = compute_indicators(df)
        atr_result = atr_volatility_strategy(df)
        if atr_result is not None:
            atr_direction, entry_px, stop_px, target_px = atr_result
            stop_offset = max(10, int(round(abs(stop_px - entry_px))))
            atr_target_offset = max(15, int(round(abs(target_px - entry_px))))

    if entry_signal == "WAIT" and atr_direction:
        entry_signal = atr_direction
        entry_strategy = "ATR Volatility Stop Strategy"
        entry_source = "atr"

    if entry_signal == "WAIT" and mtf_strategy:
        lower_name = mtf_strategy.lower()
        if "buy" in lower_name:
            entry_signal = "BUY"
        elif "sell" in lower_name:
            entry_signal = "SELL"
        entry_strategy = mtf_strategy
        entry_source = "multi-timeframe"

    if entry_signal == "WAIT" and structure_strategy:
        lower_name = structure_strategy.lower()
        if "buy" in lower_name:
            entry_signal = "BUY"
        elif "sell" in lower_name:
            entry_signal = "SELL"
        entry_strategy = structure_strategy
        entry_source = "structure"

    target_offset, target_model_used = _predict_target_offset(features, atr_target_offset)

    out["entry_signal"] = entry_signal
    out["strategy"] = entry_strategy
    out["entry_source"] = entry_source
    out["range_pattern"] = range_pattern
    out["stop_offset"] = stop_offset
    out["target_offset"] = target_offset
    out["target_model_used"] = target_model_used
    out["feature_std"] = round(feature_std, 6)
    out["abs_mean"] = round(abs_mean, 6)
    out["candle_count"] = len(candles)

    if structure_trend:
        out["structure_trend"] = structure_trend
    if structure_strategy:
        out["structure_strategy"] = structure_strategy
    if structure_probability is not None:
        try:
            out["structure_probability"] = round(float(structure_probability), 2)
        except (TypeError, ValueError):
            out["structure_probability"] = structure_probability
    if structure_ranked:
        out["structure_ranked"] = structure_ranked

    if mtf_bias:
        out["mtf_bias"] = mtf_bias
    if mtf_strategy:
        out["mtf_strategy"] = mtf_strategy
    if mtf_probability is not None:
        try:
            out["mtf_probability"] = round(float(mtf_probability), 2)
        except (TypeError, ValueError):
            out["mtf_probability"] = mtf_probability

    out["similarity"] = _clamp_similarity(similarity)
    out["entry_level"] = _clamp_entry_level(entry_level)

    return out


def draw_custom_analysis(image_path, output_path, result, context=None):
    img, edges = load_chart(image_path)
    candles = detect_candles(edges)
    h, w = img.shape[:2]

    chart_top = max(5, int(h * 0.12))
    chart_bottom = max(chart_top + 20, int(h * 0.97))
    chart_left = max(0, int(w * 0.01))
    chart_right = max(chart_left + 20, int(w * 0.95))

    min_candle_height = max(8, int(h * 0.012))
    max_candle_height = max(min_candle_height + 1, int(h * 0.35))

    filtered_candles = []
    for x, y, cw, ch in candles:
        if x < chart_left or x + cw > chart_right:
            continue
        if y < chart_top or y + ch > chart_bottom:
            continue
        if ch < min_candle_height or ch > max_candle_height:
            continue
        filtered_candles.append((x, y, cw, ch))

    filtered_candles.sort(key=lambda item: item[0])

    entry_signal = (result.get("entry_signal") or "WAIT").upper().strip()

    def _normalize_offset(value, fallback):
        try:
            numeric = int(round(float(value)))
        except (TypeError, ValueError):
            numeric = fallback
        return max(5, numeric)

    stop_offset = _normalize_offset(result.get("stop_offset"), max(15, int(h * 0.05)))
    target_offset = _normalize_offset(result.get("target_offset"), max(20, int(h * 0.08)))

    if entry_signal not in {"BUY", "SELL"}:
        return {
            "plotted": False,
            "no_setup": True,
            "reason": "No trading setup: entry signal is not BUY or SELL.",
            "entry_signal": entry_signal or "WAIT",
        }

    if len(filtered_candles) < 8:
        return {
            "plotted": False,
            "no_setup": True,
            "reason": "No trading setup: insufficient candle structure detected inside chart.",
            "entry_signal": entry_signal,
        }

    _, candle_y, _, candle_h = filtered_candles[-1]
    candle_high = int(candle_y)
    candle_low = int(candle_y + candle_h)

    if entry_signal == "BUY":
        entry_y = candle_high
        stop_y = min(entry_y + stop_offset, chart_bottom - 2)
        target_y = max(entry_y - target_offset, chart_top + 2)

        if stop_y <= entry_y:
            stop_y = min(chart_bottom - 2, entry_y + max(6, stop_offset))
        if target_y >= entry_y:
            target_y = max(chart_top + 2, entry_y - max(6, target_offset))
    else:
        entry_y = candle_low
        stop_y = max(entry_y - stop_offset, chart_top + 2)
        target_y = min(entry_y + target_offset, chart_bottom - 2)

        if stop_y >= entry_y:
            stop_y = max(chart_top + 2, entry_y - max(6, stop_offset))
        if target_y <= entry_y:
            target_y = min(chart_bottom - 2, entry_y + max(6, target_offset))

    entry_y = int(max(chart_top + 2, min(chart_bottom - 2, entry_y)))
    stop_y = int(max(chart_top + 2, min(chart_bottom - 2, stop_y)))
    target_y = int(max(chart_top + 2, min(chart_bottom - 2, target_y)))

    cv2.line(img, (chart_left, entry_y), (chart_right, entry_y), (0, 255, 0), 2)
    cv2.line(img, (chart_left, stop_y), (chart_right, stop_y), (0, 0, 255), 2)
    cv2.line(img, (chart_left, target_y), (chart_right, target_y), (255, 165, 0), 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, f"ENTRY {entry_signal}", (8, max(entry_y - 6, chart_top + 14)), font, 0.6, (0, 255, 0), 2)
    cv2.putText(img, "STOP LOSS", (8, max(stop_y - 6, chart_top + 14)), font, 0.6, (0, 0, 255), 2)
    cv2.putText(img, "TARGET", (8, max(target_y - 6, chart_top + 14)), font, 0.6, (255, 165, 0), 2)

    strategy = result.get("strategy", "")
    label = f"{strategy} | stop {stop_offset}px | target {target_offset}px"
    (tw, th), _ = cv2.getTextSize(label, font, 0.55, 2)
    title_top = max(chart_top + 4, 6)
    cv2.rectangle(img, (w - tw - 16, title_top), (w - 4, title_top + th + 8), (0, 0, 0), -1)
    cv2.putText(img, label, (w - tw - 10, title_top + th + 2), font, 0.55, (255, 255, 255), 2)

    cv2.imwrite(output_path, img)
    return {
        "plotted": True,
        "no_setup": False,
        "reason": "",
        "entry_signal": entry_signal,
        "plot_levels": {
            "entry": entry_y,
            "stop": stop_y,
            "target": target_y,
        },
        "chart_bounds": {
            "top": chart_top,
            "bottom": chart_bottom,
            "left": chart_left,
            "right": chart_right,
        },
    }

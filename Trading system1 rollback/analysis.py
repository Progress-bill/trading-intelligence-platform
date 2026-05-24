from pathlib import Path

import cv2
import numpy as np
import joblib

from image_preprocess import preprocess_chart, preprocess_chart_candles, plot_trade
from strategy_engine import analyze_structure, rank_strategies
from multi_timeframe import combine_timeframes

_cnn = None
_reg = None
_MODEL_DIR = Path(__file__).resolve().parent


def _strategy_signal(strategy, fallback_bias=None):
    if isinstance(strategy, dict):
        explicit = str(strategy.get("signal") or "").strip().upper()
        if explicit in {"BUY", "SELL"}:
            return explicit

        name = str(strategy.get("name") or "").lower()
        if "buy" in name:
            return "BUY"
        if "sell" in name:
            return "SELL"

    bias = str(fallback_bias or "").strip().lower()
    if bias == "bullish":
        return "BUY"
    if bias == "bearish":
        return "SELL"
    return None


def _to_row(value, height):
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None

    # Strategy levels are often in 0..255 space from grayscale-derived features.
    if height > 255 and 0.0 <= numeric <= 255.0:
        numeric = (numeric / 255.0) * (height - 1)

    return int(round(max(0.0, min(height - 1, numeric))))


def _clamp_row(value, height, fallback):
    if value is None:
        value = fallback
    return int(max(0, min(height - 1, int(round(value)))))


def _aligned_plot_rows(entry, stop, target, signal, height):
    entry_row = _clamp_row(entry, height, int(height * 0.50))

    min_risk = max(10, int(height * 0.06))
    min_reward = max(16, int(height * 0.10))

    stop_distance = abs((stop if stop is not None else entry_row + min_risk) - entry_row)
    target_distance = abs((target if target is not None else entry_row - min_reward) - entry_row)

    stop_distance = max(int(round(stop_distance)), min_risk)
    target_distance = max(int(round(target_distance)), min_reward)

    normalized_signal = str(signal or "").upper()

    if normalized_signal == "BUY":
        stop_row = entry_row + stop_distance
        target_row = entry_row - target_distance
    elif normalized_signal == "SELL":
        stop_row = entry_row - stop_distance
        target_row = entry_row + target_distance
    else:
        stop_row = _clamp_row(stop, height, entry_row + stop_distance)
        target_row = _clamp_row(target, height, entry_row - target_distance)

        # Keep a usable visual spread even when strategy levels collapse to one side.
        if stop_row <= entry_row and target_row <= entry_row:
            target_row = entry_row + target_distance
        elif stop_row >= entry_row and target_row >= entry_row:
            target_row = entry_row - target_distance

    stop_row = _clamp_row(stop_row, height, entry_row + stop_distance)
    target_row = _clamp_row(target_row, height, entry_row - target_distance)

    if stop_row == entry_row:
        if normalized_signal == "SELL":
            stop_row = _clamp_row(entry_row - 1, height, entry_row)
        else:
            stop_row = _clamp_row(entry_row + 1, height, entry_row)

    if target_row == entry_row:
        if normalized_signal == "SELL":
            target_row = _clamp_row(entry_row + 1, height, entry_row)
        else:
            target_row = _clamp_row(entry_row - 1, height, entry_row)

    return entry_row, stop_row, target_row


def _load_models():
    global _cnn, _reg
    from tensorflow.keras.models import load_model

    cnn_path = _MODEL_DIR / "pattern_model.h5"
    reg_path = _MODEL_DIR / "profit_model.pkl"

    if not cnn_path.exists():
        raise FileNotFoundError(
            f"CNN model not found at {cnn_path}. Please train the model first using the 'Train New Model' section."
        )
    if not reg_path.exists():
        raise FileNotFoundError(
            f"Regression model not found at {reg_path}. Please ensure 'profit_model.pkl' is present."
        )

    if _cnn is None:
        _cnn = load_model(cnn_path)

    if _reg is None:
        _reg = joblib.load(reg_path)

    return _cnn, _reg


def reset_models():
    global _cnn, _reg
    _cnn = None
    _reg = None


def analyze_chart(path, output_path=None):
    cnn, reg = _load_models()
    processed, original = preprocess_chart(path)
    pred = cnn.predict(np.array([processed]))
    probability = np.argmax(pred) + 1

    features = processed.flatten().reshape(1, -1)
    entry, sl, tp = reg.predict(features)[0]

    if output_path is None:
        output_path = "trade_setup.png"

    plot_trade(original, int(entry), int(sl), int(tp), probability, output_path=output_path)

    return probability


def analyze_structure_chart(image_path):
    candles, _ = preprocess_chart_candles(image_path)
    structure = analyze_structure(candles)
    ranked = rank_strategies(structure)
    return {
        "structure": structure,
        "ranking": ranked,
        "best_strategy": ranked[0] if ranked else None,
    }


def analyze_multi_timeframe(ltf_path, htf_path, output_path="trade_setup.png", plot=True):
    ltf = analyze_structure_chart(ltf_path)
    htf = analyze_structure_chart(htf_path)

    result = combine_timeframes(ltf, htf)
    if not isinstance(result, dict):
        return result

    best = result.get("best_strategy") if isinstance(result, dict) else None
    entry_signal = _strategy_signal(best, fallback_bias=result.get("HTF_bias"))
    if entry_signal:
        result["entry_signal"] = entry_signal

    if best:
        img = cv2.imread(str(ltf_path))
        if img is not None:
            h = img.shape[0]

            raw_entry = _to_row(best.get("entry"), h)
            raw_stop = _to_row(best.get("stop"), h)
            raw_target = _to_row(best.get("target"), h)

            entry, stop, target = _aligned_plot_rows(
                raw_entry,
                raw_stop,
                raw_target,
                entry_signal,
                h,
            )

            result["plot_levels"] = {
                "entry": entry,
                "stop": stop,
                "target": target,
            }

            label = best.get("name", "Strategy")
            if entry_signal:
                label = f"{label} [{entry_signal}]"
            if plot:
                plot_trade(img, entry, stop, target, label, output_path=output_path)

    return result


if __name__ == "__main__":
    result = analyze_chart("chart.png")
    print("Entry probability level:", result)

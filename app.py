import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
import uuid

from flask import Flask, jsonify, render_template, request, send_from_directory, url_for

from similarity import add_feature_to_db, find_most_similar
from training import (
    auto_train,
    draw_analysis,
    extract_features,
    predict_similarity,
    save_training_sample,
    determine_entry_level,
    reset_feedback_model,
    train_feedback_model,
    predict_win_rate_from_features,
)
from analysis import analyze_multi_timeframe

APP_ROOT = Path(__file__).resolve().parent
UPLOAD_DIR = APP_ROOT / "data" / "uploads"
TRAIN_DIR = APP_ROOT / "data" / "training" / "raw"
UNLABELED_DIR = APP_ROOT / "data" / "training" / "unlabeled"
OUTPUT_DIR = APP_ROOT / "static" / "outputs"
ANALYSIS_LOG_FILE = APP_ROOT / "analysis_log.json"
LOCAL_ANALYSIS_LOG_FILE = APP_ROOT / "analysis_log_local.json"
FEATURE_DB_FILE = APP_ROOT / "feature_database.json"
TRAINING_MODEL_FILES = (
    APP_ROOT / "feedback_model.pkl",
    APP_ROOT / "pattern_model.h5",
    APP_ROOT / "profit_model.pkl",
)

ALLOWED_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
RATING_VALUE_TO_WIN_RATE = {
    1.0: 100.0,
    0.5: 50.0,
    0.0: 0.0,
}
ALLOWED_RATINGS = tuple(RATING_VALUE_TO_WIN_RATE.keys())
RATED_FOLDER_CONFIG = (
    {"key": "rank_1", "rating": "1", "title": "Strong"},
    {"key": "rank_0_5", "rating": "0.5", "title": "Medium"},
    {"key": "rank_0", "rating": "0", "title": "Weak"},
)
RATED_FOLDER_KEYS = {item["key"] for item in RATED_FOLDER_CONFIG}
UNLABELED_SOURCE_CONFIG = (
    {"key": "uploads", "title": "Uploads Folder", "path": UPLOAD_DIR},
    {"key": "training_unlabeled", "title": "Training Unlabeled Folder", "path": UNLABELED_DIR},
)
UNLABELED_SOURCE_MAP = {item["key"]: item["path"] for item in UNLABELED_SOURCE_CONFIG}


def ensure_dirs():
    for directory in [UPLOAD_DIR, TRAIN_DIR, UNLABELED_DIR, OUTPUT_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    for log_file in [ANALYSIS_LOG_FILE, LOCAL_ANALYSIS_LOG_FILE]:
        if not log_file.exists():
            log_file.write_text("[]", encoding="utf-8")


def safe_filename(original_name):
    suffix = Path(original_name).suffix.lower()
    if suffix not in ALLOWED_EXTS:
        suffix = ".png"
    return f"{uuid.uuid4().hex}{suffix}"


def _read_log_file(file_path):
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            logs = json.load(f)
            if not isinstance(logs, list):
                return []
            return logs
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return []


def _write_log_file(file_path, logs):
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(logs, f, indent=4)


def load_logs(file_path=ANALYSIS_LOG_FILE):
    return _read_log_file(file_path)


def save_logs(logs, file_path=ANALYSIS_LOG_FILE):
    _write_log_file(file_path, logs)


def _safe_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_bool(value, default=False):
    if isinstance(value, bool):
        return value
    if value is None:
        return default

    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default


def _normalize_rating(value):
    if value in (None, ""):
        return None

    try:
        numeric = float(str(value).strip())
    except (TypeError, ValueError):
        return None

    for allowed in ALLOWED_RATINGS:
        if abs(numeric - allowed) < 1e-9:
            return allowed
    return None


def _rating_from_win_rate(value):
    numeric = _safe_float(value, None)
    if numeric is None:
        return None
    if numeric >= 75.0:
        return 1.0
    if numeric >= 25.0:
        return 0.5
    return 0.0


def _rating_to_text(value):
    rating = _normalize_rating(value)
    if rating is None:
        return ""
    if rating == 1.0:
        return "1"
    if rating == 0.5:
        return "0.5"
    return "0"


def _rating_to_training_label(value):
    rating = _normalize_rating(value)
    if rating == 1.0:
        return "rank_1"
    if rating == 0.5:
        return "rank_0_5"
    if rating == 0.0:
        return "rank_0"
    return "rank_unrated"


def _parse_timestamp(timestamp_value):
    if not timestamp_value:
        return datetime.min

    text = str(timestamp_value).strip()
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"

    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return datetime.min

    if parsed.tzinfo is not None:
        return parsed.astimezone(timezone.utc).replace(tzinfo=None)

    return parsed


def _format_timestamp(timestamp_value):
    parsed = _parse_timestamp(timestamp_value)
    if parsed == datetime.min:
        return "N/A"

    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)

    return f"{parsed.strftime('%Y-%m-%d %H:%M:%S')} UTC"


def _extract_rule_data(entry):
    rule_data = entry.get("rule_data")
    if isinstance(rule_data, dict):
        return rule_data

    extra = entry.get("extra")
    if not isinstance(extra, dict):
        return {}

    normalized = {}
    entry_signal = extra.get("entry_signal") or extra.get("signal")
    strategy = extra.get("strategy")

    if entry_signal:
        normalized["entry_signal"] = entry_signal
    if strategy:
        normalized["strategy"] = strategy

    return normalized


def _local_url_from_value(value, kind):
    if value is None:
        return ""

    raw_value = str(value).strip()
    if not raw_value:
        return ""

    if raw_value.startswith(("http://", "https://")):
        parsed = urlparse(raw_value)
        raw_value = parsed.path or raw_value

    normalized = raw_value.replace("\\", "/")
    if normalized.startswith("/uploads/") or normalized.startswith("/static/"):
        return normalized

    candidate = Path(raw_value)
    name = candidate.name
    if not name:
        return ""

    parts = {part.lower() for part in candidate.parts}
    if "uploads" in parts:
        return url_for("uploaded_file", filename=name)
    if "outputs" in parts:
        return url_for("static", filename=f"outputs/{name}")

    if kind == "annotated":
        return url_for("static", filename=f"outputs/{name}")

    return url_for("uploaded_file", filename=name)


def _normalize_log_entry(entry, source):
    if not isinstance(entry, dict):
        return None

    is_similarity_compare = str(entry.get("entry_level") or "").strip().lower() == "compare"

    original_value = (
        entry.get("original_image_url")
        or entry.get("original_image_path")
        or entry.get("image_path")
    )
    annotated_value = (
        entry.get("annotated_image_url")
        or entry.get("annotated_image_path")
        or entry.get("output_path")
    )

    similar_value = entry.get("similar_image_url") or entry.get("similar_image_path")
    compare_new_value = entry.get("compare_new_image_url") or entry.get("compare_new_image_path")

    # Backward compatibility for older comparison logs that stored the similar chart in annotated_image_* fields.
    if is_similarity_compare and not similar_value:
        similar_value = annotated_value

    if not compare_new_value:
        compare_new_value = annotated_value if not is_similarity_compare else original_value

    if is_similarity_compare and similar_value and compare_new_value:
        if str(compare_new_value).strip() == str(similar_value).strip():
            compare_new_value = original_value

    predicted_win_rate = entry.get("predicted_win_rate")
    if predicted_win_rate in (None, ""):
        predicted_win_rate = None
    else:
        predicted_win_rate = round(_safe_float(predicted_win_rate, 0.0), 2)

    approval_raw = entry.get("approval") if isinstance(entry.get("approval"), dict) else {}
    approval = dict(approval_raw)

    rating_value = _normalize_rating(approval.get("rating"))
    if rating_value is None:
        rating_value = _rating_from_win_rate(approval.get("win_rate"))

    if rating_value is not None:
        approval["rating"] = _rating_to_text(rating_value)
        approval.setdefault("win_rate", round(RATING_VALUE_TO_WIN_RATE[rating_value], 2))

    label_value = (approval.get("label") or approval.get("chart_name") or "").strip()
    if label_value:
        approval["label"] = label_value
        approval.setdefault("chart_name", label_value)

    approval["saved_to_training"] = _as_bool(approval.get("saved_to_training"), default=False)

    training_label = (approval.get("training_label") or "").strip()
    if not training_label and rating_value is not None and approval["saved_to_training"]:
        training_label = _rating_to_training_label(rating_value)

    if training_label:
        approval["training_label"] = training_label

    saved_name = (approval.get("saved_name") or "").strip()
    if saved_name:
        approval["saved_name"] = saved_name

    return {
        "id": entry.get("id") or "",
        "timestamp": entry.get("timestamp") or "",
        "display_timestamp": _format_timestamp(entry.get("timestamp")),
        "original_image_url": _local_url_from_value(original_value, kind="original"),
        "annotated_image_url": _local_url_from_value(annotated_value, kind="annotated"),
        "similar_image_url": _local_url_from_value(similar_value, kind="original") if similar_value else "",
        "compare_new_image_url": _local_url_from_value(compare_new_value, kind="annotated") if compare_new_value else "",
        "similarity": round(_safe_float(entry.get("similarity"), 0.0), 2),
        "entry_level": entry.get("entry_level") if entry.get("entry_level") is not None else "N/A",
        "notes": entry.get("notes") or "",
        "predicted_win_rate": predicted_win_rate,
        "rule_data": _extract_rule_data(entry),
        "approval": approval,
        "source": source,
    }


def load_backtrack_logs():
    combined_logs = []

    for source, file_path in (("web", ANALYSIS_LOG_FILE), ("local", LOCAL_ANALYSIS_LOG_FILE)):
        for entry in load_logs(file_path=file_path):
            normalized = _normalize_log_entry(entry, source)
            if normalized is not None:
                combined_logs.append(normalized)

    combined_logs.sort(
        key=lambda item: _parse_timestamp(item.get("timestamp")),
        reverse=True,
    )
    return combined_logs


def _find_log_entry(log_id):
    if not log_id:
        return None, None

    for log_file in (ANALYSIS_LOG_FILE, LOCAL_ANALYSIS_LOG_FILE):
        logs = load_logs(file_path=log_file)
        for entry in logs:
            if isinstance(entry, dict) and entry.get("id") == log_id:
                return entry, log_file

    return None, None


def _update_log_entry(log_id, updater):
    if not log_id or updater is None:
        return None, None

    for log_file in (ANALYSIS_LOG_FILE, LOCAL_ANALYSIS_LOG_FILE):
        logs = load_logs(file_path=log_file)
        if not isinstance(logs, list) or not logs:
            continue

        for entry in logs:
            if isinstance(entry, dict) and entry.get("id") == log_id:
                updater(entry)
                save_logs(logs, file_path=log_file)
                return entry, log_file

    return None, None


def _iter_image_files(folder_path):
    folder = Path(folder_path)
    if not folder.exists() or not folder.is_dir():
        return []

    files = [
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in ALLOWED_EXTS
    ]
    files.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return files


def _build_rated_folder_options():
    options = []
    for item in RATED_FOLDER_CONFIG:
        folder_path = TRAIN_DIR / item["key"]
        count = len(_iter_image_files(folder_path))
        options.append(
            {
                "key": item["key"],
                "rating": item["rating"],
                "title": item["title"],
                "count": count,
                "relative_path": str(folder_path.relative_to(APP_ROOT)).replace("\\", "/"),
            }
        )
    return options


def _build_unlabeled_folder_options():
    options = []
    for item in UNLABELED_SOURCE_CONFIG:
        folder_path = item["path"]
        options.append(
            {
                "key": item["key"],
                "title": item["title"],
                "count": len(_iter_image_files(folder_path)),
                "relative_path": str(folder_path.relative_to(APP_ROOT)).replace("\\", "/"),
            }
        )
    return options


def _resolve_unlabeled_source_folder(source_key):
    key = (source_key or "uploads").strip().lower()
    return UNLABELED_SOURCE_MAP.get(key)


def _copy_rated_training_subset(selected_labels):
    normalized_labels = [label for label in selected_labels if label in RATED_FOLDER_KEYS]
    if not normalized_labels:
        raise ValueError("Select at least one rated folder.")

    temp_root = Path(tempfile.mkdtemp(prefix="rated_train_", dir=str(APP_ROOT)))
    copied_counts = {}

    for label in normalized_labels:
        source_dir = TRAIN_DIR / label
        image_files = _iter_image_files(source_dir)
        if not image_files:
            continue

        target_dir = temp_root / label
        target_dir.mkdir(parents=True, exist_ok=True)

        copied = 0
        for source_file in image_files:
            destination = target_dir / source_file.name
            if destination.exists():
                destination = target_dir / f"{source_file.stem}_{uuid.uuid4().hex[:8]}{source_file.suffix}"
            shutil.copy2(source_file, destination)
            copied += 1

        copied_counts[label] = copied

    if not copied_counts:
        shutil.rmtree(temp_root, ignore_errors=True)
        raise ValueError(
            "No rated screenshots found in selected folders. Rate charts in Backtrack first."
        )

    return temp_root, copied_counts


def _url_for_unlabeled_image(path, source_folder):
    try:
        resolved_source = source_folder.resolve()
    except OSError:
        return ""

    if resolved_source == UPLOAD_DIR.resolve():
        return url_for("uploaded_file", filename=path.name)
    if resolved_source == UNLABELED_DIR.resolve():
        return url_for("unlabeled_file", filename=path.name)
    return ""


def _run_unlabeled_predictions(source_folder, limit=24):
    folder = Path(source_folder)
    files = _iter_image_files(folder)
    predictions = []

    try:
        max_items = int(limit)
    except (TypeError, ValueError):
        max_items = 24

    max_items = max(1, min(max_items, 60))

    for image_path in files[:max_items]:
        result = {
            "name": image_path.name,
            "original_url": _url_for_unlabeled_image(image_path, folder),
            "output_url": "",
            "similarity": None,
            "entry_level": None,
            "entry_signal": "WAIT",
            "strategy": "Prediction unavailable",
            "confluence_summary": "",
        }

        try:
            features = extract_features(str(image_path))
            similarity = round(_safe_float(predict_similarity(str(image_path)), 0.0), 2)
            entry_level = determine_entry_level(similarity)

            raw_rule_data = run_rule_analysis(features, str(image_path), similarity, entry_level)
            rule_data = _ensure_rule_confluence(raw_rule_data, str(image_path))

            entry_signal = (rule_data.get("entry_signal") or "WAIT").upper()
            strategy = rule_data.get("strategy") or "Rule Confluence Pending"

            output_name = f"unlabeled_setup_{uuid.uuid4().hex}.png"
            output_path = OUTPUT_DIR / output_name
            draw_analysis(
                str(image_path),
                similarity,
                entry_level,
                str(output_path),
                entry_signal=entry_signal,
                stop_offset=rule_data.get("stop_offset"),
                target_offset=rule_data.get("target_offset"),
            )

            result.update(
                {
                    "output_url": url_for("static", filename=f"outputs/{output_name}"),
                    "similarity": similarity,
                    "entry_level": entry_level,
                    "entry_signal": entry_signal,
                    "strategy": strategy,
                    "confluence_summary": _build_confluence_summary(rule_data),
                }
            )
        except Exception as exc:
            result["confluence_summary"] = f"Prediction error: {exc}"

        predictions.append(result)

    return predictions


def _resolve_log_image_path(entry, kind="annotated"):
    if not isinstance(entry, dict):
        return None

    direct_keys = {
        "annotated": ("annotated_image_path", "output_path"),
        "original": ("original_image_path", "image_path"),
    }
    url_keys = {
        "annotated": "annotated_image_url",
        "original": "original_image_url",
    }
    root_dirs = {
        "annotated": OUTPUT_DIR,
        "original": UPLOAD_DIR,
    }

    for key in direct_keys.get(kind, ()): 
        value = entry.get(key)
        if not value:
            continue
        path = Path(value)
        if path.exists():
            return path

    url_value = entry.get(url_keys.get(kind, "")) or ""
    parsed = urlparse(url_value)
    name = Path(parsed.path).name
    if not name:
        return None

    candidate = root_dirs.get(kind, APP_ROOT) / name
    if candidate.exists():
        return candidate
    return None


def _delete_output_file_for_entry(entry):
    image_path = _resolve_log_image_path(entry, kind="annotated")
    if image_path is None:
        return False

    try:
        resolved_path = image_path.resolve()
        output_root = OUTPUT_DIR.resolve()
    except OSError:
        return False

    # Only delete generated analysis images inside static/outputs.
    if resolved_path == output_root or output_root not in resolved_path.parents:
        return False

    if not resolved_path.exists() or not resolved_path.is_file():
        return False

    try:
        resolved_path.unlink()
        return True
    except OSError:
        return False


def _delete_backtrack_entries(log_ids):
    valid_ids = {
        str(log_id).strip()
        for log_id in (log_ids or [])
        if str(log_id).strip()
    }
    if not valid_ids:
        return {
            "deleted_entries": 0,
            "deleted_output_files": 0,
            "missing_ids": [],
        }

    found_ids = set()
    deleted_entries = 0
    deleted_output_files = 0

    for log_file in (ANALYSIS_LOG_FILE, LOCAL_ANALYSIS_LOG_FILE):
        logs = load_logs(file_path=log_file)
        if not isinstance(logs, list) or not logs:
            continue

        kept_logs = []
        changed = False

        for entry in logs:
            entry_id = str(entry.get("id") or "").strip() if isinstance(entry, dict) else ""
            if entry_id and entry_id in valid_ids:
                found_ids.add(entry_id)
                deleted_entries += 1
                changed = True
                if _delete_output_file_for_entry(entry):
                    deleted_output_files += 1
                continue

            kept_logs.append(entry)

        if changed:
            save_logs(kept_logs, file_path=log_file)

    missing_ids = sorted(valid_ids - found_ids)
    return {
        "deleted_entries": deleted_entries,
        "deleted_output_files": deleted_output_files,
        "missing_ids": missing_ids,
    }


def _build_confluence_items(rule_data):
    if not isinstance(rule_data, dict) or not rule_data:
        return []

    items = []

    strategy = rule_data.get("strategy")
    if strategy:
        items.append({"label": "Strategy", "value": str(strategy)})

    signal = rule_data.get("entry_signal")
    if signal:
        items.append({"label": "Signal", "value": str(signal)})

    entry_source = rule_data.get("entry_source")
    if entry_source:
        source_label = {
            "atr": "ATR volatility confirmation",
            "strategy": "Candle structure strategy",
            "structure": "Market structure strategy",
            "multi-timeframe": "Multi-timeframe alignment",
        }.get(str(entry_source).lower(), str(entry_source))
        items.append({"label": "Trade basis", "value": source_label})

    range_pattern = rule_data.get("range_pattern")
    if range_pattern:
        items.append({"label": "Pattern", "value": str(range_pattern)})

    structure_trend = rule_data.get("structure_trend")
    if structure_trend:
        items.append({"label": "Structure trend", "value": str(structure_trend)})

    structure_strategy = rule_data.get("structure_strategy")
    if structure_strategy:
        items.append({"label": "Structure idea", "value": str(structure_strategy)})

    structure_probability = rule_data.get("structure_probability")
    if structure_probability not in (None, ""):
        try:
            percent = f"{round(float(structure_probability) * 100)}%"
        except (TypeError, ValueError):
            percent = str(structure_probability)
        items.append({"label": "Structure confidence", "value": percent})

    mtf_bias = rule_data.get("mtf_bias")
    if mtf_bias:
        items.append({"label": "HTF bias", "value": str(mtf_bias)})

    mtf_strategy = rule_data.get("mtf_strategy")
    if mtf_strategy:
        items.append({"label": "MTF idea", "value": str(mtf_strategy)})

    mtf_probability = rule_data.get("mtf_probability")
    if mtf_probability not in (None, ""):
        try:
            percent = f"{round(float(mtf_probability) * 100)}%"
        except (TypeError, ValueError):
            percent = str(mtf_probability)
        items.append({"label": "MTF confidence", "value": percent})

    candle_count = rule_data.get("candle_count")
    if candle_count not in (None, ""):
        items.append({"label": "Candles read", "value": str(candle_count)})

    stop_offset = rule_data.get("stop_offset")
    if stop_offset not in (None, ""):
        items.append({"label": "Stop offset", "value": f"{stop_offset}px"})

    target_offset = rule_data.get("target_offset")
    if target_offset not in (None, ""):
        items.append({
            "label": "Target offset",
            "value": f"{target_offset}px",
        })

    if rule_data.get("target_model_used") is not None:
        items.append({
            "label": "Target source",
            "value": "Profit model" if rule_data.get("target_model_used") else "ATR fallback",
        })

    no_setup_reason = rule_data.get("no_setup_reason")
    if no_setup_reason:
        items.append({
            "label": "No setup reason",
            "value": str(no_setup_reason),
        })

    return items


def _build_confluence_summary(items):
    if not items:
        return ""

    return " | ".join(f"{item['label']}: {item['value']}" for item in items)


def _suggest_training_label(rule_data):
    if not isinstance(rule_data, dict):
        return "analyzed-chart"

    strategy = (rule_data.get("strategy") or "").strip()
    if strategy and strategy.lower() != "none":
        return strategy

    signal = (rule_data.get("entry_signal") or "").strip()
    if signal:
        return signal.lower()

    return "analyzed-chart"


def _extract_signal_from_strategy_name(strategy_name):
    lower_name = str(strategy_name or "").strip().lower()
    if "buy" in lower_name:
        return "BUY"
    if "sell" in lower_name:
        return "SELL"
    return ""


def _derive_rule_confluence_from_structure(image_path):
    try:
        from image_preprocess import preprocess_chart_candles
        from strategy_engine import analyze_structure, rank_strategies

        candles, _ = preprocess_chart_candles(image_path)
        if not candles:
            return {}

        structure = analyze_structure(candles)
        ranked = rank_strategies(structure)
        best = ranked[0] if ranked else {}

        strategy_name = best.get("name")
        signal = str(best.get("signal") or "").strip().upper()
        if signal not in {"BUY", "SELL"}:
            signal = _extract_signal_from_strategy_name(strategy_name)

        def _to_float(value):
            try:
                return float(value)
            except (TypeError, ValueError):
                return None

        entry_value = _to_float(best.get("entry"))
        stop_value = _to_float(best.get("stop"))
        target_value = _to_float(best.get("target"))

        stop_offset = None
        target_offset = None
        if entry_value is not None and stop_value is not None:
            stop_offset = max(5, int(round(abs(stop_value - entry_value))))
        if entry_value is not None and target_value is not None:
            target_offset = max(5, int(round(abs(target_value - entry_value))))

        derived = {
            "entry_source": "structure",
            "candle_count": len(candles),
        }

        if signal:
            derived["entry_signal"] = signal
        if strategy_name:
            derived["strategy"] = strategy_name
            derived["structure_strategy"] = strategy_name

        trend = structure.get("trend")
        if trend:
            derived["structure_trend"] = trend

        probability = best.get("probability")
        if probability not in (None, ""):
            try:
                derived["structure_probability"] = round(float(probability), 2)
            except (TypeError, ValueError):
                pass

        if stop_offset is not None:
            derived["stop_offset"] = stop_offset
        if target_offset is not None:
            derived["target_offset"] = target_offset

        return derived
    except Exception:
        return {}


def _ensure_rule_confluence(rule_data, image_path):
    resolved = dict(rule_data) if isinstance(rule_data, dict) else {}

    signal = str(resolved.get("entry_signal") or "").strip().upper()
    strategy = str(resolved.get("strategy") or "").strip()

    has_signal = signal in {"BUY", "SELL"}
    has_strategy = bool(strategy and strategy.lower() not in {"none", "n/a", "na", "compare", "similarity match review"})

    if has_signal and has_strategy:
        return resolved

    fallback = _derive_rule_confluence_from_structure(image_path)
    if not fallback:
        if not has_signal:
            resolved["entry_signal"] = "WAIT"
        if not has_strategy:
            resolved["strategy"] = "Rule Confluence Pending"
        if not resolved.get("entry_source"):
            resolved["entry_source"] = "strategy"
        return resolved

    if not has_signal and fallback.get("entry_signal"):
        resolved["entry_signal"] = fallback.get("entry_signal")
    if not has_strategy and fallback.get("strategy"):
        resolved["strategy"] = fallback.get("strategy")

    for key in (
        "entry_source",
        "range_pattern",
        "structure_trend",
        "structure_strategy",
        "structure_probability",
        "candle_count",
        "stop_offset",
        "target_offset",
        "mtf_bias",
        "mtf_strategy",
        "mtf_probability",
    ):
        if resolved.get(key) in (None, "") and fallback.get(key) not in (None, ""):
            resolved[key] = fallback.get(key)

    return resolved


def _to_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _reset_training_directory(dry_run=False):
    removed_files = 0
    removed_dirs = 0
    errors = []

    if not TRAIN_DIR.exists():
        return removed_files, removed_dirs, errors

    training_files = [path for path in TRAIN_DIR.rglob("*") if path.is_file()]
    for path in training_files:
        removed_files += 1
        if dry_run:
            continue
        try:
            path.unlink()
        except OSError as exc:
            errors.append(f"Failed to delete file {path.name}: {exc}")

    training_dirs = sorted(
        [path for path in TRAIN_DIR.rglob("*") if path.is_dir()],
        key=lambda item: len(item.parts),
        reverse=True,
    )

    for path in training_dirs:
        try:
            is_empty = not any(path.iterdir())
        except OSError:
            continue

        if not is_empty:
            continue

        removed_dirs += 1
        if dry_run:
            continue

        try:
            path.rmdir()
        except OSError as exc:
            errors.append(f"Failed to delete folder {path.name}: {exc}")

    return removed_files, removed_dirs, errors


def _reset_analysis_outputs(dry_run=False):
    removed_files = 0
    removed_dirs = 0
    errors = []

    if not OUTPUT_DIR.exists():
        return removed_files, removed_dirs, errors

    output_files = [path for path in OUTPUT_DIR.rglob("*") if path.is_file()]
    for path in output_files:
        removed_files += 1
        if dry_run:
            continue
        try:
            path.unlink()
        except OSError as exc:
            errors.append(f"Failed to delete output {path.name}: {exc}")

    output_dirs = sorted(
        [path for path in OUTPUT_DIR.rglob("*") if path.is_dir()],
        key=lambda item: len(item.parts),
        reverse=True,
    )

    for path in output_dirs:
        try:
            is_empty = not any(path.iterdir())
        except OSError:
            continue

        if not is_empty:
            continue

        removed_dirs += 1
        if dry_run:
            continue

        try:
            path.rmdir()
        except OSError as exc:
            errors.append(f"Failed to delete output folder {path.name}: {exc}")

    return removed_files, removed_dirs, errors


def _reset_upload_directory(dry_run=False):
    removed_files = 0
    removed_dirs = 0
    errors = []

    if not UPLOAD_DIR.exists():
        return removed_files, removed_dirs, errors

    upload_files = [path for path in UPLOAD_DIR.rglob("*") if path.is_file()]
    for path in upload_files:
        removed_files += 1
        if dry_run:
            continue
        try:
            path.unlink()
        except OSError as exc:
            errors.append(f"Failed to delete upload {path.name}: {exc}")

    upload_dirs = sorted(
        [path for path in UPLOAD_DIR.rglob("*") if path.is_dir()],
        key=lambda item: len(item.parts),
        reverse=True,
    )

    for path in upload_dirs:
        try:
            is_empty = not any(path.iterdir())
        except OSError:
            continue

        if not is_empty:
            continue

        removed_dirs += 1
        if dry_run:
            continue

        try:
            path.rmdir()
        except OSError as exc:
            errors.append(f"Failed to delete upload folder {path.name}: {exc}")

    return removed_files, removed_dirs, errors


def _reset_backtrack_logs(dry_run=False):
    cleared_entries = 0
    reset_logs = []
    errors = []

    for log_file in (ANALYSIS_LOG_FILE, LOCAL_ANALYSIS_LOG_FILE):
        logs = load_logs(file_path=log_file)
        if isinstance(logs, list):
            cleared_entries += len(logs)

        reset_logs.append(log_file.name)
        if dry_run:
            continue

        try:
            save_logs([], file_path=log_file)
        except OSError as exc:
            errors.append(f"Failed to reset {log_file.name}: {exc}")

    return cleared_entries, reset_logs, errors


def _reset_feature_database(dry_run=False):
    if not FEATURE_DB_FILE.exists():
        return False, None

    if dry_run:
        return True, None

    try:
        FEATURE_DB_FILE.write_text("[]", encoding="utf-8")
        return True, None
    except OSError as exc:
        return True, f"Failed to reset {FEATURE_DB_FILE.name}: {exc}"


def reset_training_data_state(dry_run=False):
    removed_files, removed_dirs, dir_errors = _reset_training_directory(dry_run=dry_run)
    removed_output_files, removed_output_dirs, output_errors = _reset_analysis_outputs(dry_run=dry_run)
    removed_upload_files, removed_upload_dirs, upload_errors = _reset_upload_directory(dry_run=dry_run)
    cleared_backtrack_entries, reset_logs, log_errors = _reset_backtrack_logs(dry_run=dry_run)

    deleted_models = []
    model_errors = []
    for model_path in TRAINING_MODEL_FILES:
        if not model_path.exists():
            continue

        deleted_models.append(model_path.name)
        if dry_run:
            continue

        try:
            model_path.unlink()
        except OSError as exc:
            model_errors.append(f"Failed to delete {model_path.name}: {exc}")

    feature_db_present, feature_db_error = _reset_feature_database(dry_run=dry_run)

    if not dry_run:
        reset_feedback_model()

    errors = dir_errors + output_errors + upload_errors + log_errors + model_errors
    if feature_db_error:
        errors.append(feature_db_error)

    return {
        "dry_run": dry_run,
        "removed_training_files": removed_files,
        "removed_training_folders": removed_dirs,
        "removed_analysis_output_files": removed_output_files,
        "removed_analysis_output_folders": removed_output_dirs,
        "removed_upload_files": removed_upload_files,
        "removed_upload_folders": removed_upload_dirs,
        "cleared_backtrack_entries": cleared_backtrack_entries,
        "reset_backtrack_logs": reset_logs,
        "deleted_models": deleted_models,
        "feature_db_reset": feature_db_present,
        "errors": errors,
    }


def log_analysis(original_path, annotated_path, similarity, entry_level, notes, predicted_win_rate=None, rule_data=None):
    try:
        logs = load_logs()

        log_id = uuid.uuid4().hex
        log_entry = {
            "id": log_id,
            "timestamp": datetime.utcnow().isoformat(),
            "original_image_url": url_for('uploaded_file', filename=Path(original_path).name),
            "original_image_path": str(original_path),
            "annotated_image_url": url_for("static", filename=f"outputs/{Path(annotated_path).name}"),
            "annotated_image_path": str(annotated_path),
            "similarity": similarity,
            "entry_level": entry_level,
            "notes": notes,
        }

        if predicted_win_rate is not None:
            log_entry["predicted_win_rate"] = predicted_win_rate

        if rule_data:
            log_entry["rule_data"] = rule_data

        logs.insert(0, log_entry)
        save_logs(logs)
        return log_id
    except Exception as e:
        print(f"Error logging analysis: {e}")
        return None


def log_unplotted_analysis(original_path, similarity, entry_level, notes, predicted_win_rate=None, rule_data=None):
    try:
        logs = load_logs()

        log_id = uuid.uuid4().hex
        original_name = Path(original_path).name
        log_entry = {
            "id": log_id,
            "timestamp": datetime.utcnow().isoformat(),
            "original_image_url": url_for('uploaded_file', filename=original_name),
            "original_image_path": str(original_path),
            "annotated_image_url": url_for('uploaded_file', filename=original_name),
            "annotated_image_path": str(original_path),
            "similarity": similarity,
            "entry_level": entry_level,
            "notes": notes,
        }

        if predicted_win_rate is not None:
            log_entry["predicted_win_rate"] = predicted_win_rate

        if rule_data:
            log_entry["rule_data"] = rule_data

        logs.insert(0, log_entry)
        save_logs(logs)
        return log_id
    except Exception as e:
        print(f"Error logging unplotted analysis: {e}")
        return None


def log_similarity_comparison(original_path, similar_path, similarity_score, notes, analyzed_path=None, rule_data=None):
    try:
        logs = load_logs()

        log_id = uuid.uuid4().hex
        original_name = Path(original_path).name
        similar_name = Path(similar_path).name if similar_path else original_name
        similar_abs_path = str(similar_path) if similar_path else str(original_path)

        analyzed_file = Path(analyzed_path) if analyzed_path else None
        analyzed_exists = bool(analyzed_file and analyzed_file.exists())

        if analyzed_exists:
            analyzed_name = analyzed_file.name
            analyzed_abs_path = str(analyzed_file)
            analyzed_url = url_for("static", filename=f"outputs/{analyzed_name}")
        else:
            analyzed_abs_path = str(original_path)
            analyzed_url = url_for("uploaded_file", filename=original_name)

        normalized_rule_data = rule_data if isinstance(rule_data, dict) and rule_data else {
            "entry_signal": "WAIT",
            "strategy": "Rule Confluence Pending",
            "entry_source": "strategy",
        }

        log_entry = {
            "id": log_id,
            "timestamp": datetime.utcnow().isoformat(),
            "original_image_url": url_for("uploaded_file", filename=original_name),
            "original_image_path": str(original_path),
            "annotated_image_url": analyzed_url,
            "annotated_image_path": analyzed_abs_path,
            "compare_new_image_url": analyzed_url,
            "compare_new_image_path": analyzed_abs_path,
            "similar_image_url": url_for("uploaded_file", filename=similar_name),
            "similar_image_path": similar_abs_path,
            "similarity": round(_safe_float(similarity_score, 0.0), 2),
            "entry_level": "compare",
            "notes": notes or "Similarity match detected. Compare before trade entry.",
            "rule_data": normalized_rule_data,
        }

        logs.insert(0, log_entry)
        save_logs(logs)
        return log_id
    except Exception as e:
        print(f"Error logging similarity comparison: {e}")
        return None


def run_rule_analysis(features, image_path, similarity, entry_level):
    try:
        from user_algorithm import customize_analysis

        context = {
            "image_path": image_path,
            "image_name": Path(image_path).name,
            "base_similarity": similarity,
            "base_entry_level": entry_level,
            "feature_count": int(len(features)),
        }
        result = customize_analysis(
            {"similarity": similarity, "entry_level": entry_level},
            features,
            image_path,
            context,
        )
        if isinstance(result, dict):
            result.pop("similarity", None)
            result.pop("entry_level", None)
            return result
    except Exception as exc:
        return {"rule_error": str(exc)}

    return {}


def get_recent_outputs(limit=6):
    if not OUTPUT_DIR.exists():
        return []

    files = sorted(
        OUTPUT_DIR.glob("*.png"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )[:limit]

    return [
        {
            "name": path.name,
            "url": url_for("static", filename=f"outputs/{path.name}"),
        }
        for path in files
    ]


def get_recent_training(limit=6):
    if not TRAIN_DIR.exists():
        return []

    files = [
        path
        for path in TRAIN_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in ALLOWED_EXTS
    ]
    files.sort(key=lambda path: path.stat().st_mtime, reverse=True)

    items = []
    for path in files[:limit]:
        rel = path.relative_to(TRAIN_DIR)
        label = rel.parts[0] if len(rel.parts) > 1 else "unlabeled"
        items.append(
            {
                "name": path.name,
                "label": label,
                "url": url_for("training_file", relative_path=str(rel).replace("\\", "/")),
            }
        )

    return items


def render_home(**kwargs):
    return render_template(
        "index.html",
        recent_outputs=get_recent_outputs(),
        recent_training=get_recent_training(),
        **kwargs,
    )


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


@app.route("/")
def index():
    return render_home()


@app.route("/training/<path:relative_path>")
def training_file(relative_path):
    return send_from_directory(TRAIN_DIR, relative_path)


@app.route("/analyze", methods=["POST"])
def analyze():
    ensure_dirs()
    file = request.files.get("screenshot")
    notes = request.form.get("notes", "") # Get notes from the form
    force_analyze = _to_bool(request.form.get("force_analyze", False))

    if file is None or file.filename == "":
        return jsonify({"error": "Please upload a screenshot."}), 400

    upload_name = safe_filename(file.filename)
    upload_path = UPLOAD_DIR / upload_name
    file.save(upload_path)

    # New similarity check logic
    try:
        features = extract_features(str(upload_path))
        similar_path, similarity_score = find_most_similar(features)

        if similar_path and similarity_score > 50 and not force_analyze:
            add_feature_to_db(str(upload_path), features)
            output_url = ""
            output_path = None
            plot_rule_data = {}
            rule_data_for_confluence = {}
            analysis_similarity = 0.0
            analysis_entry_level = 1
            predicted_win_rate = None
            try:
                analysis_similarity = predict_similarity(str(upload_path))
                analysis_entry_level = determine_entry_level(analysis_similarity)
                plot_rule_data = run_rule_analysis(
                    features,
                    str(upload_path),
                    analysis_similarity,
                    analysis_entry_level,
                )
                if not isinstance(plot_rule_data, dict):
                    plot_rule_data = {}

                rule_data_for_confluence = _ensure_rule_confluence(plot_rule_data, str(upload_path))
                predicted_win_rate = predict_win_rate_from_features(features)
                output_name = f"analysis_{uuid.uuid4().hex}.png"
                output_path = OUTPUT_DIR / output_name
                draw_analysis(
                    str(upload_path),
                    analysis_similarity,
                    analysis_entry_level,
                    str(output_path),
                    entry_signal=rule_data_for_confluence.get("entry_signal") if rule_data_for_confluence else None,
                    stop_offset=rule_data_for_confluence.get("stop_offset") if rule_data_for_confluence else None,
                    target_offset=rule_data_for_confluence.get("target_offset") if rule_data_for_confluence else None,
                )
                output_url = url_for("static", filename=f"outputs/{output_name}")
            except Exception as exc:
                print(f"Failed to generate setup overlay: {exc}")

            if not rule_data_for_confluence:
                rule_data_for_confluence = _ensure_rule_confluence(plot_rule_data, str(upload_path))

            confluence_items = [{
                "label": "Similarity Match",
                "value": f"{round(similarity_score, 2)}%",
            }]
            confluence_items.extend(_build_confluence_items(rule_data_for_confluence))
            confluence_summary = _build_confluence_summary(confluence_items)

            log_id = log_similarity_comparison(
                str(upload_path),
                str(similar_path),
                similarity_score,
                notes,
                analyzed_path=str(output_path) if output_path and output_path.exists() else None,
                rule_data=rule_data_for_confluence,
            )

            compare_new_image_url = output_url or url_for('uploaded_file', filename=upload_name)

            return jsonify({
                "prompt_comparison": True,
                "similarity": round(similarity_score, 2),
                "new_image_url": url_for('uploaded_file', filename=upload_name),
                "similar_image_url": url_for('uploaded_file', filename=Path(similar_path).name),
                "compare_new_image_url": compare_new_image_url,
                "output_url": output_url,
                "entry_level": analysis_entry_level,
                "predicted_win_rate": predicted_win_rate,
                "strategy": rule_data_for_confluence.get("strategy") if rule_data_for_confluence else None,
                "entry_signal": rule_data_for_confluence.get("entry_signal") if rule_data_for_confluence else None,
                "entry_source": rule_data_for_confluence.get("entry_source") if rule_data_for_confluence else None,
                "range_pattern": rule_data_for_confluence.get("range_pattern") if rule_data_for_confluence else None,
                "stop_offset": rule_data_for_confluence.get("stop_offset") if rule_data_for_confluence else None,
                "target_offset": rule_data_for_confluence.get("target_offset") if rule_data_for_confluence else None,
                "target_model_used": rule_data_for_confluence.get("target_model_used") if rule_data_for_confluence else None,
                "candle_count": rule_data_for_confluence.get("candle_count") if rule_data_for_confluence else None,
                "log_id": log_id,
                "confluence_items": confluence_items,
                "confluence_summary": confluence_summary,
                "training_label_suggestion": "similarity-review",
                "training_source_kind": "original",
            })

        # If no similar image, proceed with standard analysis
        similarity = predict_similarity(str(upload_path))
        entry_level = determine_entry_level(similarity)
        rule_data = run_rule_analysis(features, str(upload_path), similarity, entry_level)
        predicted_win_rate = predict_win_rate_from_features(features)

        output_name = f"analysis_{uuid.uuid4().hex}.png"
        output_path = OUTPUT_DIR / output_name
        draw_analysis(
            str(upload_path),
            similarity,
            entry_level,
            str(output_path),
            entry_signal=rule_data.get("entry_signal") if rule_data else None,
            stop_offset=rule_data.get("stop_offset") if rule_data else None,
            target_offset=rule_data.get("target_offset") if rule_data else None,
        )
        
        # Add the new analysis to our feature database
        add_feature_to_db(str(upload_path), features)
        
        # Log the analysis
        log_id = log_analysis(
            str(upload_path),
            str(output_path),
            similarity,
            entry_level,
            notes,
            predicted_win_rate=predicted_win_rate,
            rule_data=rule_data,
        )

        confluence_items = _build_confluence_items(rule_data)
        confluence_summary = _build_confluence_summary(confluence_items)

        return jsonify({
            "output_url": url_for("static", filename=f"outputs/{output_name}"),
            "similarity": similarity,
            "entry_level": entry_level,
            "predicted_win_rate": predicted_win_rate,
            "strategy": rule_data.get("strategy") if rule_data else None,
            "entry_signal": rule_data.get("entry_signal") if rule_data else None,
            "entry_source": rule_data.get("entry_source") if rule_data else None,
            "range_pattern": rule_data.get("range_pattern") if rule_data else None,
            "stop_offset": rule_data.get("stop_offset") if rule_data else None,
            "target_offset": rule_data.get("target_offset") if rule_data else None,
            "target_model_used": rule_data.get("target_model_used") if rule_data else None,
            "candle_count": rule_data.get("candle_count") if rule_data else None,
            "confluence_items": confluence_items,
            "confluence_summary": confluence_summary,
            "training_label_suggestion": _suggest_training_label(rule_data),
            "training_source_kind": "annotated",
            "log_id": log_id,
        })

    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/analyze-mtf", methods=["POST"])
def analyze_mtf():
    ensure_dirs()
    ltf_file = request.files.get("ltf_screenshot")
    htf_file = request.files.get("htf_screenshot")

    if ltf_file is None or ltf_file.filename == "" or htf_file is None or htf_file.filename == "":
        return jsonify({"error": "Please upload both LTF and HTF screenshots."}), 400

    ltf_name = safe_filename(ltf_file.filename)
    htf_name = safe_filename(htf_file.filename)
    ltf_path = UPLOAD_DIR / ltf_name
    htf_path = UPLOAD_DIR / htf_name
    ltf_file.save(ltf_path)
    htf_file.save(htf_path)

    output_name = f"analysis_mtf_{uuid.uuid4().hex}.png"
    output_path = OUTPUT_DIR / output_name

    analysis_similarity = 0.0
    analysis_entry_level = 1
    rule_data = {}
    try:
        features = extract_features(str(ltf_path))
        analysis_similarity = predict_similarity(str(ltf_path))
        analysis_entry_level = determine_entry_level(analysis_similarity)
        rule_data = run_rule_analysis(features, str(ltf_path), analysis_similarity, analysis_entry_level)
        if not isinstance(rule_data, dict):
            rule_data = {}
    except Exception as exc:
        rule_data = {"rule_error": str(exc)}

    try:
        result = analyze_multi_timeframe(
            str(ltf_path),
            str(htf_path),
            output_path=str(output_path),
            plot=False,
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    if not isinstance(result, dict):
        return jsonify({"error": "Multi-timeframe analysis failed."}), 500

    best_strategy = result.get("best_strategy") or {}
    mtf_strategy = best_strategy.get("name")
    mtf_probability_raw = best_strategy.get("probability")
    try:
        mtf_probability = float(mtf_probability_raw)
    except (TypeError, ValueError):
        mtf_probability = None
    mtf_bias = result.get("HTF_bias")

    rule_data = _ensure_rule_confluence(rule_data, str(ltf_path))

    if mtf_bias and not rule_data.get("mtf_bias"):
        rule_data["mtf_bias"] = mtf_bias
    if mtf_strategy and not rule_data.get("mtf_strategy"):
        rule_data["mtf_strategy"] = mtf_strategy
    if mtf_probability is not None and rule_data.get("mtf_probability") is None:
        rule_data["mtf_probability"] = mtf_probability

    entry_signal = (rule_data.get("entry_signal") or "").strip().upper()
    if entry_signal not in {"BUY", "SELL"}:
        entry_signal = str(result.get("entry_signal") or "").strip().upper()
    if entry_signal:
        rule_data["entry_signal"] = entry_signal

    if not rule_data.get("entry_source"):
        rule_data["entry_source"] = "multi-timeframe"

    if not rule_data.get("strategy") and mtf_strategy:
        rule_data["strategy"] = mtf_strategy

    plot_result = {
        "plotted": False,
        "no_setup": False,
        "reason": "",
    }
    try:
        from user_algorithm import draw_custom_analysis

        raw_plot_result = draw_custom_analysis(str(ltf_path), str(output_path), rule_data)
        if isinstance(raw_plot_result, dict):
            plot_result = {
                **plot_result,
                **raw_plot_result,
            }
        else:
            plotted = bool(raw_plot_result)
            plot_result["plotted"] = plotted
            plot_result["no_setup"] = not plotted
            if not plotted:
                plot_result["reason"] = "No trading setup found inside chart area."
    except Exception as exc:
        print(f"Failed to draw MTF plot from rules: {exc}")
        plot_result = {
            "plotted": False,
            "no_setup": True,
            "reason": "No trading setup found inside chart area.",
        }

    no_setup = bool(plot_result.get("no_setup"))
    plotted = bool(plot_result.get("plotted"))

    if no_setup:
        no_setup_reason = str(plot_result.get("reason") or "No valid trade entry found inside chart.").strip()
        rule_data["entry_signal"] = "NO_SETUP"
        rule_data["strategy"] = "No trading setup"
        rule_data["entry_source"] = "multi-timeframe"
        rule_data["no_setup_reason"] = no_setup_reason

        confluence_items = _build_confluence_items(rule_data)
        confluence_summary = _build_confluence_summary(confluence_items)

        return jsonify({
            "output_url": url_for("uploaded_file", filename=ltf_name),
            "mtf_bias": mtf_bias,
            "mtf_strategy": mtf_strategy,
            "mtf_probability": mtf_probability,
            "entry_signal": rule_data.get("entry_signal"),
            "strategy": rule_data.get("strategy"),
            "entry_source": rule_data.get("entry_source"),
            "confluence_items": confluence_items,
            "confluence_summary": confluence_summary,
            "log_id": None,
            "no_setup": True,
            "no_setup_reason": no_setup_reason,
            "save_prompt": True,
            "ltf_filename": ltf_name,
            "htf_filename": htf_name,
            "rule_data": rule_data,
            "training_label_suggestion": "no-trading-setup",
            "training_source_kind": "original",
        })

    if not plotted:
        draw_analysis(
            str(ltf_path),
            analysis_similarity,
            analysis_entry_level,
            str(output_path),
            entry_signal=rule_data.get("entry_signal"),
            stop_offset=rule_data.get("stop_offset"),
            target_offset=rule_data.get("target_offset"),
        )

    log_id = log_analysis(
        str(ltf_path),
        str(output_path),
        0.0,
        "MTF",
        "",
        rule_data=rule_data,
    )

    confluence_items = _build_confluence_items(rule_data)
    confluence_summary = _build_confluence_summary(confluence_items)
    output_url = ""
    if output_path.exists():
        output_url = url_for("static", filename=f"outputs/{output_name}")

    return jsonify({
        "output_url": output_url,
        "mtf_bias": mtf_bias,
        "mtf_strategy": mtf_strategy,
        "mtf_probability": mtf_probability,
        "entry_signal": rule_data.get("entry_signal"),
        "strategy": rule_data.get("strategy"),
        "entry_source": rule_data.get("entry_source"),
        "confluence_items": confluence_items,
        "confluence_summary": confluence_summary,
        "log_id": log_id,
        "no_setup": False,
        "training_label_suggestion": mtf_strategy or "mtf-analysis",
        "training_source_kind": "annotated",
    })


@app.route("/save-mtf-no-setup", methods=["POST"])
def save_mtf_no_setup():
    ensure_dirs()
    payload = request.get_json(silent=True) or request.form or {}

    ltf_filename = Path(str(payload.get("ltf_filename") or "").strip()).name
    if not ltf_filename:
        return jsonify({"error": "Missing LTF filename for save."}), 400

    ltf_path = UPLOAD_DIR / ltf_filename
    if not ltf_path.exists():
        return jsonify({"error": "Unplotted chart file not found."}), 404

    notes = str(payload.get("notes") or "").strip()
    if not notes:
        notes = "No trading setup identified from multi-timeframe analysis."

    incoming_rule_data = payload.get("rule_data")
    rule_data = incoming_rule_data if isinstance(incoming_rule_data, dict) else {}
    rule_data["entry_signal"] = "NO_SETUP"
    rule_data["strategy"] = "No trading setup"
    if not rule_data.get("entry_source"):
        rule_data["entry_source"] = "multi-timeframe"
    if not rule_data.get("no_setup_reason"):
        rule_data["no_setup_reason"] = "No valid trade entry found inside chart."

    log_id = log_unplotted_analysis(
        str(ltf_path),
        0.0,
        "MTF-NO-SETUP",
        notes,
        rule_data=rule_data,
    )
    if not log_id:
        return jsonify({"error": "Failed to save unplotted chart."}), 500

    return jsonify({
        "ok": True,
        "log_id": log_id,
        "message": "Saved unplotted chart to backtrack data.",
        "output_url": url_for("uploaded_file", filename=ltf_filename),
    })


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(UPLOAD_DIR, filename)


@app.route('/unlabeled/<filename>')
def unlabeled_file(filename):
    return send_from_directory(UNLABELED_DIR, filename)


@app.route('/compare')
def compare():
    new_image = request.args.get('new_image')
    similar_image = request.args.get('similar_image')
    return render_template('compare.html', new_image=new_image, similar_image=similar_image)


@app.route('/backtrack')
def backtrack():
    logs = load_backtrack_logs()
    return render_template('backtrack.html', logs=logs)


@app.route('/delete-backtrack', methods=['POST'])
def delete_backtrack():
    ensure_dirs()
    payload = request.get_json(silent=True) or request.form or {}

    raw_ids = payload.get("log_ids")
    if isinstance(raw_ids, str):
        log_ids = [raw_ids]
    elif isinstance(raw_ids, list):
        log_ids = raw_ids
    else:
        log_ids = []

    normalized_ids = [str(item).strip() for item in log_ids if str(item).strip()]
    if not normalized_ids:
        return jsonify({"error": "Select at least one analyzed chart to delete."}), 400

    result = _delete_backtrack_entries(normalized_ids)
    if result["deleted_entries"] == 0:
        return jsonify({"error": "Selected charts were not found in backtrack data."}), 404

    return jsonify({
        "ok": True,
        **result,
    })


@app.route("/save-analysis-training", methods=["POST"])
def save_analysis_training():
    ensure_dirs()
    payload = request.get_json(silent=True) or request.form or {}

    log_id = (payload.get("log_id") or "").strip()
    label = (payload.get("label") or "").strip()
    source_kind = (payload.get("source_kind") or "annotated").strip().lower()

    if not log_id:
        return jsonify({"error": "Missing log id."}), 400

    if source_kind not in {"annotated", "original"}:
        return jsonify({"error": "Invalid source kind."}), 400

    entry, _ = _find_log_entry(log_id)
    if entry is None:
        return jsonify({"error": "Analysis log entry not found."}), 404

    source_path = _resolve_log_image_path(entry, kind=source_kind)
    if source_path is None:
        return jsonify({"error": "Analyzed chart image could not be found."}), 404

    existing_approval = entry.get("approval") if isinstance(entry.get("approval"), dict) else {}
    rating_value = _normalize_rating(payload.get("rating"))
    if rating_value is None:
        rating_value = _normalize_rating(existing_approval.get("rating"))
    if rating_value is None:
        rating_value = _rating_from_win_rate(existing_approval.get("win_rate"))
    if rating_value is None:
        return jsonify({"error": "Rate this chart first in Backtrack (1, 0.5, or 0)."}), 400

    # Only rated charts are stored in ranked training folders.
    label_value = _rating_to_training_label(rating_value)

    try:
        saved_path = save_training_sample(source_path, label=label_value, data_dir=str(TRAIN_DIR))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    now_iso = datetime.utcnow().isoformat()

    def _apply_approval(target_entry):
        existing = target_entry.get("approval") if isinstance(target_entry.get("approval"), dict) else {}
        approval = dict(existing)

        # Persist upload metadata so backtrack widgets keep state across restarts.
        approval_label = (label or approval.get("label") or approval.get("chart_name") or "").strip()
        if approval_label:
            approval["label"] = approval_label
            approval["chart_name"] = approval_label

        approval["saved_to_training"] = True
        approval["saved_at"] = now_iso
        approval["saved_name"] = saved_path.name
        approval["training_label"] = label_value
        approval["approved_at"] = approval.get("approved_at") or now_iso

        approval["rating"] = _rating_to_text(rating_value)
        approval["win_rate"] = round(RATING_VALUE_TO_WIN_RATE[rating_value], 2)

        target_entry["approval"] = approval

    updated_entry, _ = _update_log_entry(log_id, _apply_approval)
    if updated_entry is None:
        return jsonify({"error": "Analysis log entry not found."}), 404

    updated_approval = updated_entry.get("approval") if isinstance(updated_entry.get("approval"), dict) else {}

    return jsonify({
        "message": f"Saved analyzed chart to training data as {saved_path.name}.",
        "saved_name": saved_path.name,
        "label": label_value,
        "source_kind": source_kind,
        "saved_to_training": True,
        "approval": updated_approval,
    })


@app.route("/approve", methods=["POST"])
def approve():
    ensure_dirs()
    payload = request.get_json(silent=True) or request.form or {}

    log_id = (payload.get("log_id") or "").strip()
    label = (payload.get("label") or payload.get("chart_name") or "").strip()
    source_kind = (payload.get("source_kind") or "annotated").strip().lower()
    save_to_training = _as_bool(payload.get("save_to_training"), default=True)

    rating_value = _normalize_rating(payload.get("rating"))
    if rating_value is None:
        rating_value = _rating_from_win_rate(payload.get("win_rate"))

    if not log_id:
        return jsonify({"error": "Missing log id."}), 400
    if not label:
        return jsonify({"error": "Label is required."}), 400
    if source_kind not in {"annotated", "original"}:
        return jsonify({"error": "Invalid source kind."}), 400
    if rating_value is None:
        return jsonify({"error": "Rating must be one of 1, 0.5, or 0."}), 400

    entry, _ = _find_log_entry(log_id)
    if entry is None:
        return jsonify({"error": "Log entry not found."}), 404

    training_label = _rating_to_training_label(rating_value)
    now_iso = datetime.utcnow().isoformat()

    existing_approval = entry.get("approval") if isinstance(entry.get("approval"), dict) else {}
    saved_path = None

    if save_to_training:
        existing_training_label = (existing_approval.get("training_label") or "").strip()
        existing_saved_name = (existing_approval.get("saved_name") or "").strip()
        existing_saved_path = None

        if _as_bool(existing_approval.get("saved_to_training"), default=False) and existing_saved_name and existing_training_label:
            candidate = TRAIN_DIR / existing_training_label / existing_saved_name
            if candidate.exists() and candidate.is_file() and existing_training_label == training_label:
                existing_saved_path = candidate

        if existing_saved_path is not None:
            saved_path = existing_saved_path
        else:
            source_path = _resolve_log_image_path(entry, kind=source_kind)
            if source_path is None:
                return jsonify({"error": "Analyzed chart image could not be found."}), 404

            try:
                saved_path = save_training_sample(source_path, label=training_label, data_dir=str(TRAIN_DIR))
            except Exception as exc:
                return jsonify({"error": str(exc)}), 500

    approval = {
        "label": label,
        "chart_name": label,
        "rating": _rating_to_text(rating_value),
        "win_rate": round(RATING_VALUE_TO_WIN_RATE[rating_value], 2),
        "approved_at": now_iso,
        "source_kind": source_kind,
    }

    if save_to_training and saved_path is not None:
        approval.update({
            "saved_to_training": True,
            "saved_at": now_iso,
            "saved_name": saved_path.name,
            "training_label": training_label,
        })
    else:
        approval.update({
            "saved_to_training": _as_bool(existing_approval.get("saved_to_training"), default=False),
            "saved_at": existing_approval.get("saved_at") or "",
            "saved_name": (existing_approval.get("saved_name") or "").strip(),
            "training_label": (existing_approval.get("training_label") or "").strip(),
        })

    def _apply_approval(target_entry):
        existing = target_entry.get("approval") if isinstance(target_entry.get("approval"), dict) else {}
        merged = dict(existing)
        merged.update(approval)
        target_entry["approval"] = merged

    updated_entry, _ = _update_log_entry(log_id, _apply_approval)
    if updated_entry is None:
        return jsonify({"error": "Log entry not found."}), 404

    updated_approval = updated_entry.get("approval") if isinstance(updated_entry.get("approval"), dict) else approval

    message = "Rating saved."
    if save_to_training:
        message = "Rating saved and chart uploaded to training data."
        if saved_path is not None:
            message = f"Rating saved and chart uploaded as {saved_path.name}."

    return jsonify({
        "ok": True,
        "message": message,
        "approval": updated_approval,
    })


@app.route("/train-feedback", methods=["POST"])
def train_feedback():
    ensure_dirs()
    try:
        message = train_feedback_model()
        return jsonify({"message": message})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/training-workflow-options", methods=["GET"])
def training_workflow_options():
    ensure_dirs()
    rated_options = _build_rated_folder_options()
    unlabeled_options = _build_unlabeled_folder_options()
    default_rated = [item["key"] for item in rated_options if item["count"] > 0]

    return jsonify(
        {
            "rated_folders": rated_options,
            "unlabeled_folders": unlabeled_options,
            "default_rated_selection": default_rated,
            "default_unlabeled_source": "uploads",
        }
    )


@app.route("/train-rated-workflow", methods=["POST"])
def train_rated_workflow():
    ensure_dirs()
    payload = request.get_json(silent=True) or request.form or {}

    raw_selected = payload.get("rated_labels")
    if isinstance(raw_selected, str):
        selected_labels = [raw_selected]
    elif isinstance(raw_selected, list):
        selected_labels = [str(item).strip() for item in raw_selected if str(item).strip()]
    else:
        selected_labels = []

    selected_labels = [label for label in selected_labels if label in RATED_FOLDER_KEYS]
    if not selected_labels:
        return jsonify({"error": "Select at least one rated folder."}), 400

    unlabeled_source_key = (payload.get("unlabeled_source") or "uploads").strip().lower()
    unlabeled_source_folder = _resolve_unlabeled_source_folder(unlabeled_source_key)
    if unlabeled_source_folder is None:
        return jsonify({"error": "Invalid unlabeled folder selection."}), 400

    run_predictions = _as_bool(payload.get("run_predictions"), default=True)
    try:
        prediction_limit = int(payload.get("prediction_limit", 24))
    except (TypeError, ValueError):
        prediction_limit = 24

    try:
        epochs = int(payload.get("epochs", 3))
    except (TypeError, ValueError):
        epochs = 3
    epochs = max(1, min(epochs, 20))

    temp_dataset = None
    copied_counts = {}
    try:
        temp_dataset, copied_counts = _copy_rated_training_subset(selected_labels)
        train_message = auto_train(data_dir=str(temp_dataset), model_path="pattern_model.h5", epochs=epochs)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Training failed: {exc}"}), 500
    finally:
        if temp_dataset is not None:
            shutil.rmtree(temp_dataset, ignore_errors=True)

    predictions = []
    prediction_message = ""
    if run_predictions:
        predictions = _run_unlabeled_predictions(unlabeled_source_folder, limit=prediction_limit)
        source_rel = str(unlabeled_source_folder.relative_to(APP_ROOT)).replace("\\", "/")
        prediction_message = (
            f"Generated {len(predictions)} setup prediction(s) from "
            f"{source_rel}"
        )

    return jsonify(
        {
            "ok": True,
            "train_message": train_message,
            "prediction_message": prediction_message,
            "copied_counts": copied_counts,
            "predictions": predictions,
        }
    )


@app.route("/reset-training-data", methods=["POST"])
def reset_training_data():
    ensure_dirs()
    payload = request.get_json(silent=True) or request.form or {}
    dry_run = _to_bool(payload.get("dry_run", False))

    result = reset_training_data_state(dry_run=dry_run)
    status_code = 200 if not result["errors"] else 500

    if dry_run:
        action_text = "Dry run complete"
    else:
        action_text = "Training data reset complete"

    message = (
        f"{action_text}. Removed {result['removed_training_files']} training files, "
        f"removed {result['removed_training_folders']} training folders, "
        f"removed {result['removed_analysis_output_files']} analysis images, "
        f"removed {result['removed_analysis_output_folders']} analysis folders, "
        f"removed {result['removed_upload_files']} uploaded screenshots, "
        f"cleared {result['cleared_backtrack_entries']} backtrack entries."
    )

    response = {
        "message": message,
        **result,
    }

    if result["errors"]:
        response["error"] = "Some files could not be reset."

    return jsonify(response), status_code


@app.route("/train", methods=["POST"])
def train():
    ensure_dirs()
    file = request.files.get("training_image")

    if file is None or file.filename == "":
        return render_home(error="Please upload a training image.")

    save_name = safe_filename(file.filename)
    save_path = UNLABELED_DIR / save_name
    file.save(save_path)

    train_message = f"Saved training image to unlabeled data as {save_path.name}."

    return render_home(train_message=train_message)


if __name__ == "__main__":
    ensure_dirs()
    app.run(host="127.0.0.1", port=5000, debug=False)

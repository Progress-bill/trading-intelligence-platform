import argparse
import importlib.util
import inspect
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from training import determine_entry_level, draw_analysis, extract_features, predict_similarity

APP_ROOT = Path(__file__).resolve().parent
DEFAULT_PLUGIN_PATH = APP_ROOT / "user_algorithm.py"
DEFAULT_OUTPUT_DIR = APP_ROOT / "static" / "outputs"
LOCAL_LOG_PATH = APP_ROOT / "analysis_log_local.json"
SIMILARITY_MODEL_PATH = APP_ROOT / "chart_similarity_model.pkl"


def _resolve_path(value):
    path = Path(value)
    if path.is_absolute():
        return path
    return (Path.cwd() / path).resolve()


def _load_plugin(plugin_path):
    if not plugin_path.exists():
        return None, None

    spec = importlib.util.spec_from_file_location("user_algorithm", plugin_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load plugin module from: {plugin_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    plugin_fn = getattr(module, "customize_analysis", None)
    if plugin_fn is not None and not callable(plugin_fn):
        raise TypeError("customize_analysis in plugin exists but is not callable")

    return module, plugin_fn


def _append_local_log(entry):
    if not LOCAL_LOG_PATH.exists():
        LOCAL_LOG_PATH.write_text("[]", encoding="utf-8")

    try:
        logs = json.loads(LOCAL_LOG_PATH.read_text(encoding="utf-8"))
        if not isinstance(logs, list):
            logs = []
    except (json.JSONDecodeError, OSError):
        logs = []

    logs.insert(0, entry)
    LOCAL_LOG_PATH.write_text(json.dumps(logs, indent=2), encoding="utf-8")


def _clamp_entry_level(value):
    try:
        numeric = int(round(float(value)))
    except (TypeError, ValueError):
        return 1
    return max(1, min(3, numeric))


def _clamp_similarity(value):
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(100.0, round(numeric, 2)))


def run_local_analysis(image_path, output_dir, plugin_path=None):
    if not SIMILARITY_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing trained model: {SIMILARITY_MODEL_PATH}. Run regression.py first."
        )

    if not image_path.exists() or not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    features = extract_features(str(image_path))
    base_similarity = predict_similarity(str(image_path))
    base_entry_level = determine_entry_level(base_similarity)

    result = {
        "similarity": base_similarity,
        "entry_level": base_entry_level,
    }

    context = {
        "image_path": str(image_path),
        "image_name": image_path.name,
        "base_similarity": base_similarity,
        "base_entry_level": base_entry_level,
        "feature_count": int(len(features)),
    }

    plugin_module = None
    plugin_fn = None
    plugin_error = None
    if plugin_path is not None:
        plugin_module, plugin_fn = _load_plugin(plugin_path)

    if plugin_fn is not None:
        try:
            param_count = len(inspect.signature(plugin_fn).parameters)
            if param_count >= 4:
                plugin_result = plugin_fn(dict(result), features, str(image_path), context)
            else:
                plugin_result = plugin_fn(dict(result), features, str(image_path))

            if isinstance(plugin_result, dict):
                result.update(plugin_result)
            elif plugin_result is not None:
                plugin_error = "customize_analysis must return dict or None"
        except Exception as exc:
            plugin_error = str(exc)

    if plugin_error:
        result.setdefault("plugin_error", plugin_error)

    similarity = _clamp_similarity(result.get("similarity", base_similarity))
    entry_level = _clamp_entry_level(result.get("entry_level", base_entry_level))

    output_name = f"analysis_local_{uuid.uuid4().hex}.png"
    output_path = output_dir / output_name
    draw_method = "default"
    if plugin_module is not None:
        draw_fn = getattr(plugin_module, "draw_custom_analysis", None)
        if callable(draw_fn):
            try:
                draw_result = draw_fn(str(image_path), str(output_path), dict(result), context)
                if draw_result is not False:
                    draw_method = "plugin"
            except Exception as exc:
                plugin_error = f"draw_custom_analysis error: {exc}"

    if draw_method == "default":
        draw_analysis(str(image_path), similarity, entry_level, str(output_path))

    log_entry = {
        "id": uuid.uuid4().hex,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "image_path": str(image_path),
        "output_path": str(output_path),
        "similarity": similarity,
        "entry_level": entry_level,
        "plugin_path": str(plugin_path) if plugin_fn is not None else None,
        "draw_method": draw_method,
        "extra": {
            key: value
            for key, value in result.items()
            if key not in {"similarity", "entry_level"}
        },
    }
    _append_local_log(log_entry)

    return {
        "similarity": similarity,
        "entry_level": entry_level,
        "output_path": str(output_path),
        "plugin_used": plugin_fn is not None,
        "plugin_error": plugin_error,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Analyze a screenshot locally (no web server) using trained model data."
    )
    parser.add_argument("image", nargs="?", help="Path to screenshot image")
    parser.add_argument(
        "--plugin",
        default=str(DEFAULT_PLUGIN_PATH),
        help="Path to algorithm plugin file containing customize_analysis(...)",
    )
    parser.add_argument(
        "--no-plugin",
        action="store_true",
        help="Disable plugin and use base model logic only",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for annotated output image",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print result as JSON",
    )
    args = parser.parse_args()

    image_value = args.image
    if not image_value:
        image_value = input("Enter screenshot path: ").strip()

    image_path = _resolve_path(image_value)
    output_dir = _resolve_path(args.output_dir)
    plugin_path = None if args.no_plugin else _resolve_path(args.plugin)

    result = run_local_analysis(image_path=image_path, output_dir=output_dir, plugin_path=plugin_path)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print("Local analysis complete")
        print(f"Similarity: {result['similarity']}%")
        print(f"Entry Level: {result['entry_level']}")
        print(f"Output: {result['output_path']}")
        print(f"Plugin used: {result['plugin_used']}")


if __name__ == "__main__":
    main()

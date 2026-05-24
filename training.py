from pathlib import Path
import json
import shutil
import time
from urllib.parse import urlparse

import cv2
import numpy as np
import pandas as pd
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor

APP_ROOT = Path(__file__).resolve().parent
UPLOAD_DIR = APP_ROOT / "data" / "uploads"
FEEDBACK_MODEL_PATH = APP_ROOT / "feedback_model.pkl"


def save_training_sample(source_path, label=None, data_dir="data/training/raw"):
    root = Path(data_dir)
    label_name = label.strip() if label else "unlabeled"
    target_dir = root / label_name
    target_dir.mkdir(parents=True, exist_ok=True)

    source = Path(source_path)
    target = target_dir / source.name
    if target.exists():
        target = target_dir / f"{source.stem}_{int(time.time())}{source.suffix}"

    shutil.copy2(source, target)
    return target


def _resolve_path(path_value):
    path = Path(path_value)
    if path.is_absolute():
        return path
    return Path(__file__).resolve().parent / path


def auto_train(data_dir="data/training/raw", model_path="pattern_model.h5", epochs=3, batch_size=16):
    import tensorflow as tf
    from image_preprocess import IMG_SIZE
    from model import build_cnn

    data_root = _resolve_path(data_dir)
    model_target = _resolve_path(model_path)

    if not data_root.exists():
        return "Training data folder not found."

    class_dirs = [folder for folder in data_root.iterdir() if folder.is_dir()]
    labeled_dirs = [folder for folder in class_dirs if any(folder.iterdir())]
    if len(labeled_dirs) < 2:
        return "Add at least two labeled folders with images before training."

    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_root,
        label_mode="categorical",
        color_mode="grayscale",
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        validation_split=0.2,
        subset="training",
        seed=42,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_root,
        label_mode="categorical",
        color_mode="grayscale",
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        validation_split=0.2,
        subset="validation",
        seed=42,
    )

    def _normalize(images, labels):
        return images / 255.0, labels

    train_ds = train_ds.map(_normalize)
    val_ds = val_ds.map(_normalize)

    num_classes = len(train_ds.class_names)
    model = build_cnn(num_classes=num_classes)
    model.fit(train_ds, validation_data=val_ds, epochs=epochs)
    model.save(model_target)

    return f"Trained CNN on {num_classes} classes and saved to {model_target.name}."


def extract_features(image_path):
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    image = cv2.resize(image, (128, 128))
    
    # Using HOG features
    hog = cv2.HOGDescriptor()
    features = hog.compute(image)
    
    return features.flatten()


def train_logistic_model(csv_path, image_folder):
    data = pd.read_csv(csv_path)

    X=[]
    y=[]

    for i,row in data.iterrows():

        path = image_folder + "/" + row["image"]

        features = extract_features(path)

        X.append(features)

        y.append(row["label"])

    X=np.array(X)
    y=np.array(y)

    X_train,X_test,y_train,y_test = train_test_split(
        X,y,test_size=0.2,random_state=42
    )

    model = LogisticRegression(max_iter=1000)

    model.fit(X_train,y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test,predictions)

    print("Model Accuracy:",accuracy)

    joblib.dump(model,"chart_similarity_model.pkl")

    print("Model saved as chart_similarity_model.pkl")


# Load the trained model lazily
_similarity_model = None
_feedback_model = None

def get_similarity_model():
    """Loads the similarity model, caching it for subsequent calls."""
    global _similarity_model
    if _similarity_model is None:
        try:
            model_path = _resolve_path("chart_similarity_model.pkl")
            if not model_path.exists():
                raise FileNotFoundError("Similarity model (chart_similarity_model.pkl) not found. Please train the logistic regression model.")
            _similarity_model = joblib.load(model_path)
            print("Similarity model loaded successfully.")
        except FileNotFoundError as e:
            print(f"Error: {e}")
            # Return None or re-raise to be handled by the caller
            return None
    return _similarity_model


def reset_feedback_model():
    global _feedback_model
    _feedback_model = None


def get_feedback_model(model_path="feedback_model.pkl"):
    global _feedback_model
    if _feedback_model is None:
        model_path = _resolve_path(model_path)
        if model_path.exists():
            _feedback_model = joblib.load(model_path)
    return _feedback_model


def _clamp_win_rate(value):
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, min(100.0, numeric))


def _resolve_log_image(entry):
    direct_path = entry.get("original_image_path")
    if direct_path:
        path = Path(direct_path)
        if path.exists():
            return path

    url_value = entry.get("original_image_url") or ""
    parsed = urlparse(url_value)
    name = Path(parsed.path).name
    if name:
        candidate = UPLOAD_DIR / name
        if candidate.exists():
            return candidate

    return None


def predict_similarity(image_path):
    """Predicts the similarity percentage of a chart image."""
    model = get_similarity_model()
    if model is None:
        # Return a default/error value if the model couldn't be loaded
        return 0.0 
        
    features = extract_features(image_path)
    # Ensure features are in the correct shape (2D array)
    if features.ndim == 1:
        features = features.reshape(1, -1)
        
    probability = model.predict_proba(features)[0][1]
    percentage = round(probability * 100, 2)
    return percentage


def predict_win_rate_from_features(features, model_path="feedback_model.pkl"):
    model = get_feedback_model(model_path)
    if model is None:
        return None

    try:
        pred = model.predict(np.array(features).reshape(1, -1))[0]
    except Exception:
        return None

    clamped = _clamp_win_rate(pred)
    if clamped is None:
        return None
    return round(clamped, 2)


def train_feedback_model(log_path="analysis_log.json", model_path=str(FEEDBACK_MODEL_PATH), min_samples=5):
    log_file = _resolve_path(log_path)
    model_target = _resolve_path(model_path)

    if not log_file.exists():
        return "Analysis log not found. Run some analyses first."

    try:
        logs = json.loads(log_file.read_text(encoding="utf-8"))
        if not isinstance(logs, list):
            logs = []
    except (json.JSONDecodeError, OSError):
        logs = []

    samples = []
    for entry in logs:
        approval = entry.get("approval") or {}
        win_rate = _clamp_win_rate(approval.get("win_rate"))
        if win_rate is None:
            continue

        image_path = _resolve_log_image(entry)
        if image_path is None:
            continue

        features = extract_features(str(image_path))
        samples.append((features, win_rate))

    if len(samples) < min_samples:
        return f"Need at least {min_samples} approved samples to train. Currently: {len(samples)}."

    X = np.array([item[0] for item in samples])
    y = np.array([item[1] for item in samples], dtype=float)

    model = RandomForestRegressor(n_estimators=160, random_state=42)
    if len(samples) >= 8:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        message = f"Trained feedback model on {len(samples)} samples. MAE: {mae:.2f}."
    else:
        model.fit(X, y)
        message = f"Trained feedback model on {len(samples)} samples. Add more approvals for validation."

    joblib.dump(model, model_target)
    reset_feedback_model()
    return message


def determine_entry_level(similarity_percent):
    """Determines the entry level based on similarity percentage."""
    if similarity_percent > 80:
        return 3
    elif similarity_percent > 60:
        return 2
    else:
        return 1


def draw_analysis(
    chart_path,
    similarity,
    entry_level,
    output_path,
    entry_signal=None,
    stop_offset=None,
    target_offset=None,
):
    """Draws a trading setup (Entry, Stop Loss, Take Profit) on the chart image."""
    from image_preprocess import detect_levels

    img = cv2.imread(chart_path)
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    signal = (entry_signal or "BUY").upper()

    def _normalize_offset(value, fallback):
        try:
            numeric = int(round(float(value)))
        except (TypeError, ValueError):
            return fallback
        return max(5, numeric)

    # Detect key horizontal price levels from the chart
    levels = detect_levels(img)

    if levels and len(levels) >= 2:
        levels = sorted(set(levels))
        mid = len(levels) // 2
        entry_y = levels[mid]
    else:
        # Fallback to proportional positions when no levels are detected
        entry_y = int(h * 0.55)

    base_risk = max(int(h * 0.04 * entry_level), 15)
    base_reward = max(int(h * 0.08 * entry_level), 30)
    risk_offset = _normalize_offset(stop_offset, base_risk)
    reward_offset = _normalize_offset(target_offset, base_reward)

    if signal == "SELL":
        sl_y = max(entry_y - risk_offset, 5)
        tp_y = min(entry_y + reward_offset, h - 5)
    else:
        sl_y = min(entry_y + risk_offset, h - 5)
        tp_y = max(entry_y - reward_offset, 5)

    # Draw entry, SL, and TP horizontal lines
    cv2.line(img, (0, entry_y), (w, entry_y), (0, 255, 0), 2)    # Green  = Entry
    cv2.line(img, (0, sl_y),    (w, sl_y),    (0, 0, 255), 2)    # Red    = Stop Loss
    cv2.line(img, (0, tp_y),    (w, tp_y),    (0, 165, 255), 2)  # Orange = Take Profit

    entry_label = "ENTRY"
    if signal not in {"", "WAIT"}:
        entry_label = f"ENTRY {signal}"

    # Labels on the lines
    cv2.putText(img, f"{entry_label}  (conf: {similarity}%)", (8, max(entry_y - 6, 12)), font, 0.55, (0, 255, 0), 2)
    cv2.putText(img, "STOP LOSS",   (8, max(sl_y - 6, 12)),    font, 0.55, (0, 0, 255), 2)
    cv2.putText(img, "TAKE PROFIT", (8, max(tp_y - 6, 12)),    font, 0.55, (0, 165, 255), 2)

    # Summary overlay in the top-right corner
    label = f"Level {entry_level}  |  {similarity}% conf"
    (tw, th), _ = cv2.getTextSize(label, font, 0.65, 2)
    cv2.rectangle(img, (w - tw - 16, 6), (w - 4, th + 14), (0, 0, 0), -1)
    cv2.putText(img, label, (w - tw - 10, th + 8), font, 0.65, (255, 255, 255), 2)

    cv2.imwrite(output_path, img)
    print(f"Annotated chart saved as {output_path}")


def analyze_chart(chart_path):
    """Analyzes a chart and returns similarity and entry level."""
    similarity = predict_similarity(chart_path)
    entry_level = determine_entry_level(similarity)
    print("Chart Similarity:", similarity, "%")
    print("Entry Level:", entry_level)
    return similarity, entry_level



if __name__ == "__main__":
    # Example usage:
    # This part of the script will only run when you execute the script directly
    # e.g., by running `python training.py` in your terminal.
    
    # To train the new logistic regression model (uncomment if needed):
    # train_logistic_model("dataset/labels.csv", "dataset")

    # To analyze a new chart:
    analyze_chart("new_chart.png")

    # To train the original CNN model (uncomment if needed):
    # print(auto_train())

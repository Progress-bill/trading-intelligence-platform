from pathlib import Path

import cv2
import numpy as np

IMG_SIZE = 224


def _ensure_bgr_image(source):
    if isinstance(source, (str, Path)):
        img = cv2.imread(str(source))
        if img is None:
            raise ValueError(f"Image not found: {source}")
        return img
    return source


def preprocess_chart(source):
    img = _ensure_bgr_image(source)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    norm = gray / 255.0
    return norm.reshape(IMG_SIZE, IMG_SIZE, 1), img


def preprocess_chart_candles(source):
    img = _ensure_bgr_image(source)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    candles = []
    step = max(5, w // 80)

    for x in range(0, w, step):
        column = gray[:, x]
        high = float(np.max(column))
        low = float(np.min(column))
        open_p = float(column[0])
        close = float(column[-1])
        candles.append((open_p, high, low, close))

    return candles, gray


def detect_levels(image):
    edges = cv2.Canny(image, 50, 150)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        100,
        minLineLength=50,
        maxLineGap=10,
    )

    levels = []

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]

            if abs(y1 - y2) < 5:
                levels.append(y1)

    return levels


def plot_trade(img, entry, sl, tp, prob, output_path="trade_setup.png"):
    color_entry = (0, 255, 0)
    color_sl = (0, 0, 255)
    color_tp = (255, 0, 0)

    _, w, _ = img.shape

    cv2.line(img, (0, entry), (w, entry), color_entry, 2)
    cv2.line(img, (0, sl), (w, sl), color_sl, 2)
    cv2.line(img, (0, tp), (w, tp), color_tp, 2)

    label = prob
    if not isinstance(prob, str):
        label = f"Entry Confidence: {prob}"

    cv2.putText(
        img,
        str(label),
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2,
    )

    cv2.imwrite(output_path, img)


def plot_trade_relative(img, label, output_path):
    h, w, _ = img.shape

    y_entry = int(h * 0.5)
    y_sl = int(h * 0.65)
    y_tp = int(h * 0.35)

    cv2.line(img, (0, y_entry), (w, y_entry), (0, 255, 0), 2)
    cv2.line(img, (0, y_sl), (w, y_sl), (0, 0, 255), 2)
    cv2.line(img, (0, y_tp), (w, y_tp), (255, 0, 0), 2)

    cv2.putText(img, str(label), (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.imwrite(output_path, img)

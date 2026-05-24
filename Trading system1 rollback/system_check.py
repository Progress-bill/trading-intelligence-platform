from __future__ import annotations

from importlib import import_module
from pathlib import Path
import sys

REQUIRED_PACKAGES = {
    "numpy": "numpy",
    "opencv-python": "cv2",
    "scikit-learn": "sklearn",
    "matplotlib": "matplotlib",
    "joblib": "joblib",
    "tensorflow": "tensorflow",
}

REQUIRED_FILES = [
    "pattern_model.h5",
    "profit_model.pkl",
    "chart.png",
]


def check_packages():
    ok = True
    print("Python:", sys.executable)
    for label, module_name in REQUIRED_PACKAGES.items():
        try:
            module = import_module(module_name)
            version = getattr(module, "__version__", "unknown")
            print(f"{label}: {version}")
        except Exception as exc:
            ok = False
            print(f"{label}: MISSING ({exc})")
    return ok


def check_files(root: Path):
    missing = [name for name in REQUIRED_FILES if not (root / name).exists()]
    if missing:
        print("Missing files:")
        for name in missing:
            print("-", name)
    return missing


def run_analysis_if_ready(root: Path, missing):
    if missing:
        return False

    try:
        from analysis import analyze_chart

        result = analyze_chart(str(root / "chart.png"))
        print("analyze_chart OK. Entry probability level:", result)
        return True
    except Exception as exc:
        print("analyze_chart FAILED:", exc)
        return False


def main():
    root = Path(__file__).resolve().parent

    print("== Package check ==")
    packages_ok = check_packages()

    print("\n== File check ==")
    missing = check_files(root)

    print("\n== Analysis test ==")
    analysis_ok = run_analysis_if_ready(root, missing)

    print("\n== Summary ==")
    if packages_ok and not missing and analysis_ok:
        print("System check PASSED")
    else:
        print("System check INCOMPLETE")


if __name__ == "__main__":
    main()

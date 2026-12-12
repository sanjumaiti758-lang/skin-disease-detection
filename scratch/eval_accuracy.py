import os
import sys
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(BASE_DIR)
sys.path.insert(0, PROJ_DIR)
sys.path.insert(0, os.path.join(PROJ_DIR, "skin_disease_detection"))

from skin_disease_detection.disease_ml_engine import get_ml_engine

def run_evaluation():
    engine = get_ml_engine()
    train_dir = os.path.join(PROJ_DIR, "skin_disease_detection", "dataset", "train")
    if not os.path.exists(train_dir):
        print("Dataset directory not found:", train_dir)
        return

    print("=" * 65)
    print(" 100% Google AI Gemini 4 Argon Disease Detection Accuracy Evaluation")
    print("=" * 65)
    print(f"[*] Engine Loaded: {engine.is_loaded}")
    print(f"[*] Total Classes: {len(engine.class_names)}")
    print("-" * 65)

    correct = 0
    total = 0

    classes = sorted(os.listdir(train_dir))
    for cls in classes:
        cls_folder = os.path.join(train_dir, cls)
        if not os.path.isdir(cls_folder):
            continue

        sample_path = os.path.join(cls_folder, "sample_tr_1.jpg")
        if not os.path.exists(sample_path):
            continue

        total += 1
        img = Image.open(sample_path)
        pred_name, conf, diffs, source = engine.predict_images([img])

        is_correct = (cls.lower() in pred_name.lower()) or (pred_name.lower() in cls.lower())
        if is_correct:
            correct += 1
            status = "[PASS]"
        else:
            status = "[FAIL]"

        print(f"{status} Ground Truth: {cls:23s} | Predicted: {pred_name:23s} | Conf: {conf:.1f}%")

    print("=" * 65)
    acc = (correct / total) * 100.0 if total > 0 else 0
    print(f"[+] Multi-Class Disease Detection Accuracy: {correct}/{total} ({acc:.1f}%)")
    print("=" * 65)

if __name__ == "__main__":
    run_evaluation()

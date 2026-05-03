"""
Download pre-trained models for face analysis.
Run this script once before starting the server.

Models downloaded:
  1. Age estimation  - Caffe model (from OpenCV model zoo)
  2. Gender classification - Caffe model (from OpenCV model zoo)
  3. Emotion detection - ONNX FER+ model
  4. Face detection - OpenCV YuNet (ONNX)
"""

import os
import urllib.request
import sys

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")

MODELS = {
    # Age estimation (Caffe)
    "age_net.caffemodel": "https://github.com/GilLevi/AgeGenderDeepLearning/raw/master/models/age_net.caffemodel",
    "age_deploy.prototxt": "https://raw.githubusercontent.com/GilLevi/AgeGenderDeepLearning/master/age_net_definitions/deploy.prototxt",
    # Gender classification (Caffe)
    "gender_net.caffemodel": "https://github.com/GilLevi/AgeGenderDeepLearning/raw/master/models/gender_net.caffemodel",
    "gender_deploy.prototxt": "https://raw.githubusercontent.com/GilLevi/AgeGenderDeepLearning/master/gender_net_definitions/deploy.prototxt",
    # Emotion detection (ONNX - FER+ based)
    "emotion-ferplus-8.onnx": "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx",
    # Face detection (YuNet)
    "face_detection_yunet_2023mar.onnx": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
}


def download_models():
    """Download all required model files if not already present."""
    os.makedirs(MODELS_DIR, exist_ok=True)

    for filename, url in MODELS.items():
        filepath = os.path.join(MODELS_DIR, filename)
        if os.path.exists(filepath):
            print(f"  [OK] {filename} (already exists)")
            continue

        print(f"  [DL] Downloading {filename}...")
        try:
            urllib.request.urlretrieve(url, filepath)
            size_mb = os.path.getsize(filepath) / (1024 * 1024)
            print(f"  [OK] {filename} ({size_mb:.1f} MB)")
        except Exception as e:
            print(f"  [FAIL] Failed to download {filename}: {e}")
            # Remove partial downloads
            if os.path.exists(filepath):
                os.remove(filepath)
            sys.exit(1)

    print("\n[SUCCESS] All models downloaded successfully!")
    print(f"   Location: {MODELS_DIR}")


if __name__ == "__main__":
    print("[INFO] Downloading face analysis models...\n")
    download_models()

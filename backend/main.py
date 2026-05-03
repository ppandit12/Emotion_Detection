"""
Face Analysis API — FastAPI Backend
====================================
Analyzes face images for age, gender, and emotion using:
  - OpenCV DNN (Caffe models for age/gender)
  - ONNX Runtime (FER+ model for emotion)
  - OpenCV Haar Cascade (face detection)

Run: uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

import base64
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ─── Configuration ───────────────────────────────────────────────────────────

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")

# Age buckets used by the Caffe age model
AGE_BUCKETS = [
    "(0-2)", "(4-6)", "(8-12)", "(15-20)",
    "(25-32)", "(38-43)", "(48-53)", "(60-100)"
]
# Midpoints for returning a single integer age
AGE_MIDPOINTS = [1, 5, 10, 17, 28, 40, 50, 75]

GENDER_LIST = ["Man", "Woman"]

EMOTION_LABELS = [
    "neutral", "happy", "surprise", "sad",
    "angry", "disgust", "fear", "contempt"
]

# ─── Model Loading ───────────────────────────────────────────────────────────

def load_models():
    """Load all ML models into memory at startup."""
    logger.info("Loading face analysis models...")
    start = time.time()

    models = {}

    # Face detection — YuNet (Much more robust than Haar)
    yunet_path = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
    models["face_detector"] = cv2.FaceDetectorYN.create(
        model=yunet_path,
        config="",
        input_size=(320, 320),
        score_threshold=0.6,
        nms_threshold=0.3,
        top_k=5000
    )
    logger.info("  [OK] Face detector (YuNet)")

    # Age estimation — Caffe DNN
    age_proto = os.path.join(MODELS_DIR, "age_deploy.prototxt")
    age_model = os.path.join(MODELS_DIR, "age_net.caffemodel")
    models["age_net"] = cv2.dnn.readNetFromCaffe(age_proto, age_model)
    logger.info("  ✓ Age estimation model (Caffe)")

    # Gender classification — Caffe DNN
    gender_proto = os.path.join(MODELS_DIR, "gender_deploy.prototxt")
    gender_model = os.path.join(MODELS_DIR, "gender_net.caffemodel")
    models["gender_net"] = cv2.dnn.readNetFromCaffe(gender_proto, gender_model)
    logger.info("  ✓ Gender classification model (Caffe)")

    # Emotion detection — ONNX Runtime
    emotion_model_path = os.path.join(MODELS_DIR, "emotion-ferplus-8.onnx")
    models["emotion_session"] = ort.InferenceSession(
        emotion_model_path,
        providers=["CPUExecutionProvider"]
    )
    logger.info("  ✓ Emotion detection model (ONNX FER+)")

    elapsed = time.time() - start
    logger.info(f"All models loaded in {elapsed:.2f}s")
    return models


# Check models exist before loading
def check_models_exist():
    """Verify all model files are present."""
    required = [
        "age_deploy.prototxt", "age_net.caffemodel",
        "gender_deploy.prototxt", "gender_net.caffemodel",
        "emotion-ferplus-8.onnx", "face_detection_yunet_2023mar.onnx"
    ]
    missing = [f for f in required if not os.path.exists(os.path.join(MODELS_DIR, f))]
    if missing:
        logger.error(f"Missing model files: {missing}")
        logger.error("Run: python download_models.py")
        raise FileNotFoundError(
            f"Missing models: {missing}. Run 'python download_models.py' first."
        )


check_models_exist()
models = load_models()
executor = ThreadPoolExecutor(max_workers=3)

# ─── FastAPI App ─────────────────────────────────────────────────────────────

app = FastAPI(
    title="Face Analysis API",
    description="Real-time face analysis: age, gender, emotion",
    version="1.0.0"
)

# Allow all origins for mobile development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    image: str  # base64 encoded image


class AnalyzeResponse(BaseModel):
    age: int
    gender: str
    emotion: str


# ─── Image Processing ────────────────────────────────────────────────────────

def decode_base64_image(base64_str: str) -> np.ndarray:
    """Decode a base64 string to an OpenCV image (BGR numpy array)."""
    # Remove data URI prefix if present
    if "," in base64_str:
        base64_str = base64_str.split(",", 1)[1]

    img_bytes = base64.b64decode(base64_str)
    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError("Failed to decode image")
    return img


def detect_face(img: np.ndarray) -> tuple:
    """Detect the largest face in the image using YuNet."""
    h, w = img.shape[:2]
    models["face_detector"].setInputSize((w, h))
    _, faces = models["face_detector"].detect(img)

    if faces is None:
        return None, None

    # Get the highest score face
    # faces format: [x, y, w, h, x_re, y_re, x_le, y_le, x_nt, y_nt, x_rm, y_rm, x_lm, y_lm, score]
    face = faces[0]
    x, y, fw, fh = map(int, face[:4])

    # Crop with padding
    pad = int(0.15 * max(fw, fh))
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(w, x + fw + pad)
    y2 = min(h, y + fh + pad)

    face_crop = img[y1:y2, x1:x2]
    return face_crop, (x, y, fw, fh)


def predict_age(face_crop: np.ndarray) -> int:
    """Predict age from a cropped face image."""
    blob = cv2.dnn.blobFromImage(
        face_crop, 1.0, (227, 227),
        (78.4263377603, 87.7689143744, 114.895847746),
        swapRB=False
    )
    models["age_net"].setInput(blob)
    preds = models["age_net"].forward()
    idx = preds[0].argmax()
    return AGE_MIDPOINTS[idx]


def predict_gender(face_crop: np.ndarray) -> str:
    """Predict gender from a cropped face image."""
    blob = cv2.dnn.blobFromImage(
        face_crop, 1.0, (227, 227),
        (78.4263377603, 87.7689143744, 114.895847746),
        swapRB=False
    )
    models["gender_net"].setInput(blob)
    preds = models["gender_net"].forward()
    idx = preds[0].argmax()
    return GENDER_LIST[idx]


def predict_emotion(face_crop: np.ndarray) -> str:
    """Predict emotion with CLAHE preprocessing and sensitivity boost."""
    # Convert to grayscale
    gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
    
    # 1. Advanced Contrast Enhancement (CLAHE)
    # This pulls details out of shadows (essential for backlit faces)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    
    resized = cv2.resize(gray, (64, 64))
    input_data = resized.astype(np.float32) / 255.0
    input_data = input_data.reshape(1, 1, 1, 64, 64) # FER+ onnx sometimes needs (1,1,64,64) or (1,1,1,64,64)

    session = models["emotion_session"]
    input_name = session.get_inputs()[0].name
    
    # Ensure input shape matches the model's expectation
    expected_shape = session.get_inputs()[0].shape
    if len(expected_shape) == 4:
        input_data = input_data.reshape(1, 1, 64, 64)
    
    result = session.run(None, {input_name: input_data})
    scores = result[0][0]
    
    # 2. Sensitivity Boost: Reduce "Neutral" bias
    # If laughing/smiling, index 1 (happy) should trigger more easily.
    # We apply a small penalty to 'neutral' (index 0) if other emotions are present.
    scores[0] -= 1.5  # Reduce neutral confidence
    scores[1] += 1.0  # Boost happy confidence
    scores[2] += 0.5  # Boost surprise
    
    idx = scores.argmax()
    return EMOTION_LABELS[idx]


# ─── API Routes ──────────────────────────────────────────────────────────────

@app.get("/")
async def health_check():
    """Health check endpoint."""
    return {"status": "online", "model": "OpenCV DNN + ONNX", "version": "1.0.0"}


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze_face(request: AnalyzeRequest):
    """
    Analyze a face image for age, gender, and emotion.
    
    Accepts a base64-encoded image and returns predictions.
    """
    start = time.time()

    try:
        # 1. Decode the image
        img = decode_base64_image(request.image)
        logger.info(f"Image decoded: {img.shape}")

        # 2. Detect face
        face_crop, bbox = detect_face(img)
        if face_crop is None:
            raise HTTPException(status_code=422, detail="No face detected in the image")

        logger.info(f"Face detected at {bbox}")

        # 3. Run all three models in parallel using thread pool
        age_future = executor.submit(predict_age, face_crop)
        gender_future = executor.submit(predict_gender, face_crop)
        emotion_future = executor.submit(predict_emotion, face_crop)

        age = age_future.result(timeout=5)
        gender = gender_future.result(timeout=5)
        emotion = emotion_future.result(timeout=5)

        elapsed = time.time() - start
        logger.info(f"Analysis complete in {elapsed:.3f}s — Age: {age}, Gender: {gender}, Emotion: {emotion}")

        return AnalyzeResponse(age=age, gender=gender, emotion=emotion)

    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Analysis error: {e}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


# ─── Run Server ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")

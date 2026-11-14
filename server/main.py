import base64
import binascii
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field
from ultralytics import YOLO

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = os.getenv("MODEL_PATH", str(BASE_DIR.parent / "models" / "best.pt"))
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", 0.5))
IMG_SIZE = int(os.getenv("IMG_SIZE", 640))
MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_BYTES", 10 * 1024 * 1024))  # 10 MB


state: dict = {}  # holds the model, loaded once at startup

def decode_base64(b64: str) -> bytes:
    """Decode base64, with or without a 'data:image/jpeg;base64,' prefix."""
    if "," in b64 and b64.lstrip().startswith("data:"):
        b64 = b64.split(",", 1)[1]
    try:
        #validate=True, un caractère interdit provoque une erreur, au lieu d’être ignoré en silence.
        return base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=400, detail="Invalid base64")


def decode_image(data: bytes) -> np.ndarray:
    """Turn JPEG/PNG bytes into an OpenCV (BGR) image."""
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image too large")
    #(np.frombuffer(data, dtype=np.uint8): Transforme les octets en tableau NumPy à une dimension, un octet par case (uint8 = entier de 0 à 255).
    #cv2.imdecode(..., cv2.IMREAD_COLOR) : Décompresse le JPEG ou PNG en image couleur : un tableau hauteur × largeur × 3.
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Unreadable image")
    return img


class ImageRequest(BaseModel):
    #Un champ texte. Les trois points ... signifient obligatoire
    image: str = Field(..., description="Base64-encoded image (JPEG/PNG)")
    #ge=0 (greater or equal) et le=1 (less or equal)
    conf: float | None = Field(None, ge=0, le=1, description="Confidence threshold (optional)")


class DetectedObject(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    bbox: list[float] = Field(..., description="[x1, y1, x2, y2] in pixels")

#La réponse complète
class DetectionResponse(BaseModel):
    objects: list[DetectedObject]
    count: int
    image_size: list[int] = Field(..., description="[width, height]")
    processing_time: float = Field(..., description="Inference time in seconds")



def run_detection(img: np.ndarray, conf: float | None) -> DetectionResponse:   # ← AJOUTE ICI
    """Run YOLO on an image and format the result."""
    model = state["model"]
    start = time.perf_counter()
    result = model.predict(
        img,
        conf=conf if conf is not None else CONF_THRESHOLD,
        imgsz=IMG_SIZE,
        verbose=False,
    )[0] #predict renvoie une liste de résultats (un par image). On n’a envoyé qu’une image, donc on prend le premier.
    elapsed = time.perf_counter() - start

    objects = []
    for box in result.boxes:
        cls_id = int(box.cls[0])
        objects.append(
            DetectedObject(
                class_id=cls_id,
                class_name=model.names[cls_id],
                confidence=round(float(box.conf[0]), 3),
                bbox=[round(v, 1) for v in box.xyxy[0].tolist()],
            )
        )

    height, width = img.shape[:2]
    return DetectionResponse(
        objects=objects,
        count=len(objects),
        image_size=[width, height],
        processing_time=round(elapsed, 4),
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    #Teste que le fichier du modèle existe.
    if not Path(MODEL_PATH).exists():
        raise RuntimeError(f"Model not found: {MODEL_PATH}")
    state["model"] = YOLO(MODEL_PATH)
    print(f"[API] Model loaded: {MODEL_PATH}")
    print(f"[API] Classes: {state['model'].names}")
    yield
    state.clear()


app = FastAPI(
    title="Speed Sign Detection API",
    description="Speed sign detection with YOLO26.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/")
def read_root():
    return {"message": "Speed Sign Detection API - see /docs"}


@app.get("/health")
def health():
    model = state.get("model")
    return {
        "status": "ok" if model else "model not loaded",
        "model_path": MODEL_PATH,
        "classes": list(model.names.values()) if model else [],
        "conf_threshold": CONF_THRESHOLD,
    }


@app.post("/detect", response_model=DetectionResponse)
def detect_objects(request: ImageRequest):
    img = decode_image(decode_base64(request.image))
    return run_detection(img, request.conf)


@app.post("/upload", response_model=DetectionResponse)
def detect_upload(file: UploadFile = File(...), conf: float | None = None):
    img = decode_image(file.file.read())
    return run_detection(img, conf)
import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from ultralytics import YOLO

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = os.getenv("MODEL_PATH", str(BASE_DIR.parent / "models" / "best.pt"))
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", 0.5))
IMG_SIZE = int(os.getenv("IMG_SIZE", 640))

state: dict = {}  # holds the model, loaded once at startup


@asynccontextmanager
async def lifespan(app: FastAPI):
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
import time

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from ultralytics import YOLO



MODEL_PATH = "../models/best.pt"
CONF_THRESHOLD = 0.5

model = YOLO(MODEL_PATH)  # chargé une seule fois, au démarrage du serveur
app = FastAPI(title="Speed Sign Detection API")



@app.get("/")
def read_root():
    return {"message": "Speed Sign Detection API - see /docs"}


@app.get("/health")
def health():
    return {
        "status": "ok" if model else "model not loaded",
        "model_path": MODEL_PATH,
        "classes": list(model.names.values()) if model else [],
        "conf_threshold": CONF_THRESHOLD,
    }




@app.post("/upload")
#Reçoit un fichier image obligatoire (UploadFile)
def detect(file: UploadFile = File(...), conf: float = CONF_THRESHOLD):
    # 1) octets du fichier -> image OpenCV
    ## Lit les octets du fichier en mémoire (buffer) et les convertit en vecteur d'entiers (0-255)
    data = np.frombuffer(file.file.read(), dtype=np.uint8)
    # imedecode : convertit le fichier compressé (JPEG/PNG) en une matrice NumPy 3D de pixels au format BGR
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Unreadable image")

    # 2) détection avec YOLO
    start = time.perf_counter()
    #verbose=False : Désactive l'affichage console d'Ultralytics
    result = model.predict(img, conf=conf, imgsz=640, verbose=False)[0]
    elapsed = time.perf_counter() - start

    # 3) construction de la réponse
    objects = []
    for box in result.boxes:
        class_id = int(box.cls[0])
        objects.append({
            "class_id": class_id,
            "class_name": model.names[class_id],
            "confidence": round(float(box.conf[0]), 3),
            "bbox": [round(v, 1) for v in box.xyxy[0].tolist()], # convertir de 2D à 1D
        })

    return {
        "objects": objects,
        "count": len(objects),
        "image_size": [img.shape[1], img.shape[0]],  # [largeur, hauteur]
        "processing_time": round(elapsed, 4),
    }
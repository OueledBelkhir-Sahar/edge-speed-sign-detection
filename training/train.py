"""Entraînement de YOLO26n pour la détection de panneaux de limitation de vitesse."""
from pathlib import Path

from ultralytics import YOLO

TRAINING = Path(__file__).resolve().parent


def main():
    model = YOLO(TRAINING / "base" / "yolo26n.pt")  # modèle de départ

    model.train(
        data=str(TRAINING / "dataset" / "data.yaml"),
        epochs=50,
        imgsz=640,
        batch=8,
        device=0,
        workers=2,
        patience=15,   # arrêt anticipé si pas d'amélioration
        fliplr=0.0,    # pas de flip : les chiffres seraient inversés
        project=str(TRAINING / "runs" / "detect"),
        name="train",
    )


if __name__ == "__main__":
    main()  # nécessaire sous Windows (workers > 0)